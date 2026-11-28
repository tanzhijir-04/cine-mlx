from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mlx_engine.models import find_local_weights


def _catmull_rom_weights(t: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Cubic Catmull-Rom interpolation weights (sharp, low ringing)."""
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t3 + t2 - 0.5 * t
    w1 = 1.5 * t3 - 2.5 * t2 + 1.0
    w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
    w3 = 0.5 * t3 - 0.5 * t2
    return w0, w1, w2, w3


def bicubic_resize_mlx(img: mx.array, target_h: int, target_w: int) -> mx.array:
    """Separable Catmull-Rom bicubic resize in pure MLX (NHWC or HWC)."""
    squeeze = False
    if img.ndim == 3:
        img = img[None, ...]
        squeeze = True

    _, h, w, _ = img.shape
    if h == target_h and w == target_w:
        return img[0] if squeeze else img

    x = img.astype(mx.float32)

    # Horizontal pass
    xs = (mx.arange(target_w, dtype=mx.float32) + 0.5) * (w / target_w) - 0.5
    x_floor = mx.floor(xs).astype(mx.int32)
    tx = xs - x_floor.astype(mx.float32)
    wx0, wx1, wx2, wx3 = _catmull_rom_weights(tx)

    ix0 = mx.clip(x_floor - 1, 0, w - 1)
    ix1 = mx.clip(x_floor, 0, w - 1)
    ix2 = mx.clip(x_floor + 1, 0, w - 1)
    ix3 = mx.clip(x_floor + 2, 0, w - 1)

    tmp = (
        x[:, :, ix0, :] * wx0[None, None, :, None]
        + x[:, :, ix1, :] * wx1[None, None, :, None]
        + x[:, :, ix2, :] * wx2[None, None, :, None]
        + x[:, :, ix3, :] * wx3[None, None, :, None]
    )

    # Vertical pass
    ys = (mx.arange(target_h, dtype=mx.float32) + 0.5) * (h / target_h) - 0.5
    y_floor = mx.floor(ys).astype(mx.int32)
    ty = ys - y_floor.astype(mx.float32)
    wy0, wy1, wy2, wy3 = _catmull_rom_weights(ty)

    iy0 = mx.clip(y_floor - 1, 0, h - 1)
    iy1 = mx.clip(y_floor, 0, h - 1)
    iy2 = mx.clip(y_floor + 1, 0, h - 1)
    iy3 = mx.clip(y_floor + 2, 0, h - 1)

    out = (
        tmp[:, iy0, :, :] * wy0[None, :, None, None]
        + tmp[:, iy1, :, :] * wy1[None, :, None, None]
        + tmp[:, iy2, :, :] * wy2[None, :, None, None]
        + tmp[:, iy3, :, :] * wy3[None, :, None, None]
    )
    out = mx.clip(out, 0.0, 1.0).astype(img.dtype)
    return out[0] if squeeze else out


def _gaussian_blur_hwc(img: mx.array, sigma: float = 1.0) -> mx.array:
    """Separable 5-tap Gaussian blur on [H, W, 3]."""
    coords = mx.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=mx.float32)
    k = mx.exp(-0.5 * (coords / sigma) ** 2)
    k = k / mx.sum(k)
    # Depthwise conv via per-channel loop or grouped conv (C=3)
    x = img.astype(mx.float32)[None, ...]  # [1, H, W, 3]
    kh = mx.zeros((3, 1, 5, 3), dtype=mx.float32)
    kv = mx.zeros((3, 5, 1, 3), dtype=mx.float32)
    for c in range(3):
        kh[c, 0, :, c] = k
        kv[c, :, 0, c] = k
    out = mx.conv2d(x, kh, padding=(0, 2))
    out = mx.conv2d(out, kv, padding=(2, 0))
    return out[0].astype(img.dtype)


class SRVGGNetCompact(nn.Module):
    """Exact Real-ESRGAN-general-x4v3 architecture in MLX (NHWC)."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_conv: int = 32,
        upscale: int = 4,
    ):
        super().__init__()
        self.upscale = upscale
        self.num_out_ch = num_out_ch
        self.convs: list[nn.Conv2d] = []
        self.prelus: list[mx.array] = []

        self.convs.append(nn.Conv2d(num_in_ch, num_feat, kernel_size=3, stride=1, padding=1))
        self.prelus.append(mx.full((num_feat,), 0.25))

        for _ in range(num_conv):
            self.convs.append(nn.Conv2d(num_feat, num_feat, kernel_size=3, stride=1, padding=1))
            self.prelus.append(mx.full((num_feat,), 0.25))

        self.convs.append(
            nn.Conv2d(
                num_feat,
                num_out_ch * (upscale * upscale),
                kernel_size=3,
                stride=1,
                padding=1,
            )
        )

    def _pixel_shuffle(self, x: mx.array) -> mx.array:
        # x: [B, H, W, C * r * r] -> [B, H*r, W*r, C]
        b, h, w, c_rr = x.shape
        r = self.upscale
        c = c_rr // (r * r)
        # PyTorch pixel_shuffle orders channels as (C, r, r)
        x = x.reshape(b, h, w, c, r, r)
        x = x.transpose(0, 1, 4, 2, 5, 3)
        return x.reshape(b, h * r, w * r, c)

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, H, W, 3]
        out = x
        for conv, alpha in zip(self.convs[:-1], self.prelus):
            out = conv(out)
            out = mx.maximum(out, 0.0) + alpha * mx.minimum(out, 0.0)
        out = self.convs[-1](out)
        out = self._pixel_shuffle(out)
        base = bicubic_resize_mlx(x, out.shape[1], out.shape[2])
        return mx.clip(out + base, 0.0, 1.0)


def _load_realesrgan_compact(weights_path: Path) -> SRVGGNetCompact | None:
    """Attempt to load Real-ESRGAN-general-x4v3 safetensors into SRVGGNetCompact."""
    try:
        raw = mx.load(str(weights_path))
        if not isinstance(raw, dict):
            return None

        # Detect number of conv layers from keys like body.0.weight / convs.0.weight
        conv_indices = set()
        prefix = None
        for k in raw.keys():
            for cand in ("body.", "convs."):
                if k.startswith(cand) and k.endswith(".weight"):
                    parts = k.split(".")
                    if len(parts) >= 3 and parts[1].isdigit():
                        idx = int(parts[1])
                        if raw[k].ndim == 4:
                            conv_indices.add(idx)
                            prefix = cand
        if not conv_indices or prefix is None:
            return None

        sorted_conv_idx = sorted(conv_indices)
        first_w = raw[f"{prefix}{sorted_conv_idx[0]}.weight"]
        last_w = raw[f"{prefix}{sorted_conv_idx[-1]}.weight"]

        # Handle both OIHW (PyTorch) and OHWI (MLX) conv weight layouts
        if first_w.shape[1] == 3 and first_w.shape[2] == 3 and first_w.shape[3] == 3:
            # Ambiguous 3x3x3: check second conv
            sec_w = raw[f"{prefix}{sorted_conv_idx[1]}.weight"]
            is_oihw = sec_w.shape[2] == 3 and sec_w.shape[3] == 3 and sec_w.shape[1] > 3
        else:
            is_oihw = first_w.shape[1] == 3 and first_w.shape[3] != 3

        num_feat = first_w.shape[0]
        num_conv = len(sorted_conv_idx) - 2
        upscale = int(round(math.sqrt(last_w.shape[0] / 3)))
        if num_conv < 1 or upscale not in (2, 4):
            return None

        net = SRVGGNetCompact(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=num_feat,
            num_conv=num_conv,
            upscale=upscale,
        )

        # Load conv weights + PReLU weights
        for layer_i, body_i in enumerate(sorted_conv_idx):
            w = raw[f"{prefix}{body_i}.weight"]
            if is_oihw:
                w = w.transpose(0, 2, 3, 1)
            net.convs[layer_i].weight = w.astype(mx.float16)
            b_key = f"{prefix}{body_i}.bias"
            if b_key in raw:
                net.convs[layer_i].bias = raw[b_key].astype(mx.float16)

            if layer_i < len(net.prelus):
                p_key = f"{prefix}{body_i + 1}.weight"
                if p_key in raw:
                    net.prelus[layer_i] = raw[p_key].astype(mx.float16)

        mx.eval(net.parameters())
        return net
    except Exception:
        return None


class MlxSuperResolver:
    """Tiled Video Super-Resolution engine in MLX.

    Uses Real-ESRGAN-general-x4v3 weights when installed; otherwise uses a fast
    edge-aware Catmull-Rom + adaptive micro-detail enhancer natively in MLX.
    """

    def __init__(self, backend: str = "auto", tile_size: int = 384, tile_overlap: int = 24):
        self.tile_size = max(128, int(tile_size))
        self.tile_overlap = max(8, int(tile_overlap))
        self.net: SRVGGNetCompact | None = None
        self._compiled_forward = None
        self.name = "mlx-fast"

        if backend in ("auto", "realesrgan"):
            p = find_local_weights("realesrgan")
            if p is not None:
                net = _load_realesrgan_compact(p)
                if net is not None:
                    self.net = net
                    self._compiled_forward = mx.compile(net.__call__)
                    self.name = f"realesrgan-x{net.upscale}-mlx"

    def _run_net_tiled(self, frame: mx.array) -> mx.array:
        assert self.net is not None
        forward = self._compiled_forward or self.net
        h, w, c = frame.shape
        scale = self.net.upscale
        out_h, out_w = h * scale, w * scale

        if h <= self.tile_size and w <= self.tile_size:
            x = frame.astype(mx.float16)[None, ...]
            return forward(x)[0].astype(mx.float32)

        acc = mx.zeros((out_h, out_w, c), dtype=mx.float32)
        weight_acc = mx.zeros((out_h, out_w, 1), dtype=mx.float32)
        step = max(32, self.tile_size - self.tile_overlap * 2)

        y_starts = list(range(0, max(1, h - self.tile_size + 1), step))
        if y_starts[-1] + self.tile_size < h:
            y_starts.append(max(0, h - self.tile_size))
        x_starts = list(range(0, max(1, w - self.tile_size + 1), step))
        if x_starts[-1] + self.tile_size < w:
            x_starts.append(max(0, w - self.tile_size))

        for y0 in y_starts:
            y1 = min(h, y0 + self.tile_size)
            for x0 in x_starts:
                x1 = min(w, x0 + self.tile_size)
                tile = frame[y0:y1, x0:x1, :].astype(mx.float16)[None, ...]
                pred = forward(tile)[0].astype(mx.float32)
                mx.eval(pred)

                th, tw = pred.shape[:2]
                # Linear feather mask on overlapped borders
                fy = mx.ones((th,), dtype=mx.float32)
                fx = mx.ones((tw,), dtype=mx.float32)
                ov = self.tile_overlap * scale
                if y0 > 0 and th > ov:
                    fy = mx.concatenate([mx.linspace(0.05, 1.0, ov), fy[ov:]])
                if y1 < h and th > ov:
                    fy = mx.concatenate([fy[:-ov], mx.linspace(1.0, 0.05, ov)])
                if x0 > 0 and tw > ov:
                    fx = mx.concatenate([mx.linspace(0.05, 1.0, ov), fx[ov:]])
                if x1 < w and tw > ov:
                    fx = mx.concatenate([fx[:-ov], mx.linspace(1.0, 0.05, ov)])

                mask = (fy[:, None] * fx[None, :])[..., None]
                oy0, oy1 = y0 * scale, y1 * scale
                ox0, ox1 = x0 * scale, x1 * scale
                acc[oy0:oy1, ox0:ox1, :] = acc[oy0:oy1, ox0:ox1, :] + pred * mask
                weight_acc[oy0:oy1, ox0:ox1, :] = weight_acc[oy0:oy1, ox0:ox1, :] + mask

        return mx.clip(acc / mx.maximum(weight_acc, 1e-6), 0.0, 1.0)

    def _fast_upscale(self, frame: mx.array, target_h: int, target_w: int) -> mx.array:
        """Pure-MLX Catmull-Rom upscale + edge-aware adaptive micro-contrast."""
        up = bicubic_resize_mlx(frame.astype(mx.float32), target_h, target_w)
        # Edge-aware unsharp masking: boost mid-frequency detail while suppressing flat noise/halos
        blur = _gaussian_blur_hwc(up, sigma=1.15)
        detail = up - blur
        # Soft-clamp extreme ringing impulses
        detail = mx.tanh(detail * 4.0) * 0.25
        # Scale sharpening smoothly with upscaling ratio
        ratio = max(target_h / max(frame.shape[0], 1), 1.0)
        amount = min(0.55, 0.22 * math.log2(ratio + 1.0))
        return mx.clip(up + detail * amount, 0.0, 1.0)

    def upscale(self, frame: mx.array, target_h: int, target_w: int) -> mx.array:
        h, w = frame.shape[:2]
        if h == target_h and w == target_w:
            return frame.astype(mx.float32)

        if self.net is not None and (target_h > h or target_w > w):
            sr = self._run_net_tiled(frame)
            if sr.shape[0] != target_h or sr.shape[1] != target_w:
                sr = bicubic_resize_mlx(sr, target_h, target_w)
            return sr

        return self._fast_upscale(frame, target_h, target_w)
