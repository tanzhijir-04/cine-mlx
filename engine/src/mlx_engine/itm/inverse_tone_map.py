from __future__ import annotations

import mlx.core as mx


def _separable_blur_2d(x: mx.array, radius: int = 5) -> mx.array:
    """Fast separable Gaussian-like blur on [H, W] float32 array in MLX."""
    k = 2 * radius + 1
    coords = mx.arange(-radius, radius + 1, dtype=mx.float32)
    sigma = max(1.0, radius / 2.0)
    w = mx.exp(-0.5 * (coords / sigma) ** 2)
    w = w / mx.sum(w)
    x4 = x[None, :, :, None]
    kh = w.reshape(1, 1, k, 1)
    kv = w.reshape(1, k, 1, 1)
    out = mx.conv2d(x4, kh, padding=(0, radius))
    out = mx.conv2d(out, kv, padding=(radius, 0))
    return out[0, :, :, 0]


def _rec709_to_linear(rgb: mx.array) -> mx.array:
    """Inverse BT.709 / BT.1886 display-referred EOTF -> Scene Linear FP32."""
    x = mx.clip(rgb.astype(mx.float32), 0.0, 1.0)
    # BT.1886 / Rec.709 inverse transfer (~2.4 effective gamma with smooth toe)
    low = x / 4.5
    high = mx.power(mx.maximum((x + 0.099) / 1.099, 0.0), 1.0 / 0.45)
    return mx.where(x < 0.081, low, high)


class InverseToneMapper:
    """Rec.709 8-bit SDR -> Scene Linear HDR (FP32) with temporal stability.

    Combines:
      1. Smooth-region 8-bit de-banding prior to dynamic range expansion
      2. Exact Rec.709 EOTF into FP32 scene linear light
      3. Multi-scale Gain-Map Inverse Tone Mapping (reconstructs highlight roll-off
         headroom above 1.0 linear while anchoring 18% middle gray)
      4. Temporal EMA smoothing on frame gain statistics (resets on hard scene cuts)
         to prevent video exposure flicker.
    """

    def __init__(self, strength: float = 0.75, ema_alpha: float = 0.15):
        self.strength = float(max(0.0, min(1.0, strength)))
        self.ema_alpha = ema_alpha
        self._ema_p98: float | None = None

    def reset_temporal(self) -> None:
        self._ema_p98 = None

    def _deband_sdr(self, rgb: mx.array) -> mx.array:
        """Eliminate 8-bit quantization steps in low-gradient regions."""
        x = rgb.astype(mx.float32)
        luma = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
        smooth = _separable_blur_2d(luma, radius=3)
        grad = mx.abs(luma - smooth)
        # Only blend very flat areas where 8-bit banding (1/255 ≈ 0.0039) appears
        flat_mask = mx.clip(1.0 - grad / 0.012, 0.0, 1.0)[..., None]
        # Subtle multi-channel smoothing only in flat regions
        c0 = _separable_blur_2d(x[..., 0], radius=2)
        c1 = _separable_blur_2d(x[..., 1], radius=2)
        c2 = _separable_blur_2d(x[..., 2], radius=2)
        blurred = mx.stack([c0, c1, c2], axis=-1)
        return x * (1.0 - 0.55 * flat_mask) + blurred * (0.55 * flat_mask)

    def apply(self, sdr_rgb: mx.array, scene_cut: bool = False) -> mx.array:
        """Convert [H, W, 3] Rec.709 SDR in [0, 1] -> [H, W, 3] Scene Linear HDR FP32."""
        if scene_cut:
            self.reset_temporal()

        debanded = self._deband_sdr(sdr_rgb)
        lin = _rec709_to_linear(debanded)

        if self.strength <= 1e-4:
            return lin

        # Compute scene luminance (Rec.709 coefficients)
        y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
        y_safe = mx.maximum(y, 1e-6)

        # Temporally stabilized scene highlight anchor (mean of top highlights)
        hi_mask = (y > 0.70).astype(mx.float32)
        hi_sum = mx.sum(y * hi_mask)
        hi_cnt = mx.maximum(mx.sum(hi_mask), 1.0)
        cur_hi = float((hi_sum / hi_cnt).item()) if float(hi_cnt.item()) > 10.0 else 0.85

        if self._ema_p98 is None:
            self._ema_p98 = cur_hi
        else:
            self._ema_p98 = (
                (1.0 - self.ema_alpha) * self._ema_p98 + self.ema_alpha * cur_hi
            )

        # Multi-scale local highlight halo estimation (Gain Map prior)
        # Downsample for fast wide-radius illumination field
        h, w = y.shape
        y_ds = y[::2, ::2] if (h >= 64 and w >= 64) else y
        y_low_ds = _separable_blur_2d(y_ds, radius=8)
        # Upsample back cleanly via nearest+blur
        if h >= 64 and w >= 64:
            y_low = mx.repeat(mx.repeat(y_low_ds, 2, axis=0), 2, axis=1)[:h, :w]
            y_low = _separable_blur_2d(y_low, radius=2)
        else:
            y_low = y_low_ds

        # Inverse Reinhard-like highlight shoulder expansion:
        # Keeps 0.18 middle gray anchored, smoothly un-compresses SDR [0.65..1.0] -> HDR [0.65..4.5]
        knee = 0.58
        excess = mx.maximum(y - knee, 0.0) / (1.0 - knee)  # [0, 1]
        # Local illumination weighting: bright regions surrounded by bright areas
        # (sky, specular light sources) get richer HDR headroom than small noise pixels
        local_boost = 0.65 + 0.35 * mx.clip((y_low - 0.35) / 0.65, 0.0, 1.0)
        max_headroom = 1.0 + 3.2 * self.strength  # up to ~4.2x linear (~2+ stops recovered)
        # Smooth cubic shoulder expansion (C1 continuous at knee)
        expanded_y = y + (max_headroom - 1.0) * local_boost * (excess ** 2.15) * (
            0.55 + 0.45 * self._ema_p98
        )

        # Gentle shadow toe lift (prevents crushed 8-bit blacks before Log encoding)
        shadow_lift = 0.0025 * self.strength * mx.exp(-y * 12.0)
        expanded_y = expanded_y + shadow_lift

        # Preserve chromaticity ratios while slightly desaturating extreme specular highlights
        # (physically plausible highlight roll-off, avoids neon clipping when grading)
        gain = (expanded_y / y_safe)[..., None]
        hdr = lin * gain

        spec_desat = mx.clip((expanded_y - 1.2) / 3.0, 0.0, 0.35)[..., None]
        hdr = hdr * (1.0 - spec_desat) + expanded_y[..., None] * spec_desat

        return mx.maximum(hdr, 0.0)
