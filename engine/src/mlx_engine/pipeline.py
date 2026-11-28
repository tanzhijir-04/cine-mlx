from __future__ import annotations

import subprocess
import time
from typing import Callable

import mlx.core as mx
import numpy as np

from mlx_engine.color.log_encode import encode_color_space, ffmpeg_color_flags
from mlx_engine.itm.inverse_tone_map import InverseToneMapper
from mlx_engine.vfi.rife_mlx import RifeMlxInterpolator, is_scene_change
from mlx_engine.vsr.realesrgan_mlx import MlxSuperResolver


def _build_encoder_args(codec: str, quality: int, color_space: str) -> list[str]:
    """Build compact 10-bit hardware/software FFmpeg encoder flags with exact NCLC tags."""
    c = codec.lower().strip()
    color_flags = ffmpeg_color_flags(color_space)
    is_wide = color_space.lower().strip() in ("apple-log", "davinci-wg", "acescct")
    # Convert rgb48le -> 10-bit YCbCr using the exact target matrix (bt2020nc for Log, bt709 for Rec.709)
    vf_matrix = "bt2020" if is_wide else "bt709"

    if c == "hevc-10bit":
        # Ultra-compact Apple Silicon hardware 10-bit HEVC (Main10, p010le)
        # Roughly 1/10th to 1/20th the size of ProRes 422 HQ while keeping 10-bit Log precision!
        bsf_args = (
            [
                "-bsf:v",
                "hevc_metadata=colour_primaries=9:transfer_characteristics=14:matrix_coefficients=9",
            ]
            if is_wide
            else [
                "-bsf:v",
                "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1",
            ]
        )
        return [
            "-vf",
            f"scale=out_color_matrix={vf_matrix}:out_range=tv,format=p010le",
            "-c:v",
            "hevc_videotoolbox",
            "-profile:v",
            "main10",
            "-pix_fmt",
            "p010le",
            "-q:v",
            str(quality),
            "-spatial_aq",
            "1",
            "-tag:v",
            "hvc1",
            *color_flags,
            *bsf_args,
        ]
    if c == "hevc-422-10bit":
        # Compact 10-bit 4:2:2 HEVC (higher chroma latitude for heavy Log grading, still small!)
        # Map quality 1..100 -> CRF 34..10 (quality 68 -> CRF ~18)
        crf = int(round(34 - (quality / 100.0) * 24))
        crf = max(10, min(32, crf))
        return [
            "-vf",
            f"scale=out_color_matrix={vf_matrix}:out_range=tv,format=yuv422p10le",
            "-c:v",
            "libx265",
            "-pix_fmt",
            "yuv422p10le",
            "-crf",
            str(crf),
            "-preset",
            "medium",
            "-tag:v",
            "hvc1",
            "-x265-params",
            "log-level=error:aq-mode=3",
            *color_flags,
        ]
    if c == "prores-lt":
        return [
            "-vf",
            f"scale=out_color_matrix={vf_matrix}:out_range=tv,format=p210le",
            "-c:v",
            "prores_videotoolbox",
            "-profile:v",
            "lt",
            "-pix_fmt",
            "p210le",
            *color_flags,
        ]
    if c == "prores-hq":
        return [
            "-vf",
            f"scale=out_color_matrix={vf_matrix}:out_range=tv,format=p210le",
            "-c:v",
            "prores_videotoolbox",
            "-profile:v",
            "hq",
            "-pix_fmt",
            "p210le",
            *color_flags,
        ]
    raise ValueError(
        f"Unsupported codec '{codec}'. Use hevc-10bit, hevc-422-10bit, prores-lt, or prores-hq"
    )


class ChunkPipeline:
    """Persistent MLX inference pipeline (caches loaded models across chunks)."""

    def __init__(self) -> None:
        self._vfi: RifeMlxInterpolator | None = None
        self._vfi_key: str | None = None
        self._vsr: MlxSuperResolver | None = None
        self._vsr_key: tuple[str, int] | None = None

    def _get_vfi(self, backend: str) -> RifeMlxInterpolator:
        if self._vfi is None or self._vfi_key != backend:
            self._vfi = RifeMlxInterpolator(backend=backend)
            self._vfi_key = backend
        return self._vfi

    def _get_vsr(self, backend: str, tile_size: int) -> MlxSuperResolver:
        key = (backend, tile_size)
        if self._vsr is None or self._vsr_key != key:
            self._vsr = MlxSuperResolver(backend=backend, tile_size=tile_size)
            self._vsr_key = key
        return self._vsr

    def process_chunk(
        self,
        params: dict,
        on_progress: Callable[[dict], None] | None = None,
    ) -> dict:
        t0 = time.perf_counter()

        input_path = params["input_path"]
        output_path = params["output_path"]
        start_sec = float(params["start_sec"])
        duration_sec = float(params["duration_sec"])
        src_w = int(params["src_width"])
        src_h = int(params["src_height"])
        src_fps = float(params["src_fps"])
        target_w = int(params["target_width"])
        target_h = int(params["target_height"])
        fps_mult = max(1, int(params["fps_mult"]))
        color_space = str(params["color_space"])
        itm_strength = float(params["itm_strength"])
        grain = float(params["grain"])
        codec = str(params["codec"])
        quality = int(params["quality"])
        vsr_backend = str(params["vsr_backend"])
        vfi_backend = str(params["vfi_backend"])
        tile_size = int(params["tile_size"])

        vfi = self._get_vfi(vfi_backend)
        vsr = self._get_vsr(vsr_backend, tile_size)
        itm = InverseToneMapper(strength=itm_strength)

        out_fps = src_fps * fps_mult
        expected_frames = max(1, int(round(duration_sec * out_fps)))

        # Decoder: hardware-decoded via VideoToolbox -> rgb24 raw stream
        dec_cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-hwaccel",
            "videotoolbox",
            "-ss",
            f"{start_sec:.6f}",
            "-t",
            f"{duration_sec:.6f}",
            "-i",
            input_path,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]

        # Encoder: 16-bit rgb48le raw stream -> 10-bit Log HEVC / ProRes
        enc_args = _build_encoder_args(codec, quality, color_space)
        enc_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb48le",
            "-s:v",
            f"{target_w}x{target_h}",
            "-r",
            f"{out_fps:.6f}",
            "-i",
            "-",
            *enc_args,
            output_path,
        ]

        dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
        enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

        frame_bytes = src_w * src_h * 3
        frames_written = 0
        prev_frame: mx.array | None = None
        last_report = time.perf_counter()

        def emit_frame(sdr_frame: mx.array, cut: bool, seed: int) -> None:
            nonlocal frames_written, last_report
            # 1. Super-Resolution (VSR) in MLX
            up = vsr.upscale(sdr_frame, target_h, target_w)
            # 2. Inverse Tone Mapping (Rec.709 -> Linear HDR FP32)
            hdr_lin = itm.apply(up, scene_cut=cut)
            # 3. Wide-Gamut Log Encoding + Subtle Grain + 10-bit TPDF Dithering
            log_f32 = encode_color_space(
                hdr_lin, color_space=color_space, grain=grain, frame_seed=seed
            )
            # Quantize cleanly to 16-bit unsigned integer (rgb48le) for 10-bit encoder
            u16 = mx.clip(mx.round(log_f32 * 65535.0), 0.0, 65535.0).astype(mx.uint16)
            mx.eval(u16)
            assert enc_proc.stdin is not None
            enc_proc.stdin.write(np.asarray(u16).tobytes())
            frames_written += 1

            now = time.perf_counter()
            if on_progress and (now - last_report >= 0.25 or frames_written == 1):
                elapsed = max(now - t0, 1e-4)
                mem_mb = mx.get_active_memory() / (1024 * 1024)
                on_progress(
                    {
                        "frames_out": frames_written,
                        "expected_frames": expected_frames,
                        "proc_fps": frames_written / elapsed,
                        "mlx_mem_mb": mem_mb,
                    }
                )
                last_report = now

        try:
            assert dec_proc.stdout is not None
            while True:
                raw = dec_proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(src_h, src_w, 3)
                cur_frame = mx.array(arr).astype(mx.float16) * (1.0 / 255.0)

                if prev_frame is None:
                    emit_frame(cur_frame, cut=True, seed=frames_written)
                else:
                    cut = is_scene_change(prev_frame, cur_frame)
                    if fps_mult > 1:
                        mids = vfi.interpolate_pair(prev_frame, cur_frame, fps_mult)
                        for idx_m, mid in enumerate(mids):
                            emit_frame(mid, cut=(cut and idx_m == 0), seed=frames_written)
                    emit_frame(cur_frame, cut=cut, seed=frames_written)

                prev_frame = cur_frame

            # Pad trailing (fps_mult - 1) frames on chunk tail to preserve exact duration
            if prev_frame is not None and fps_mult > 1:
                for _ in range(fps_mult - 1):
                    emit_frame(prev_frame, cut=False, seed=frames_written)
        finally:
            if dec_proc.stdout:
                dec_proc.stdout.close()
            if enc_proc.stdin:
                enc_proc.stdin.close()
            dec_rc = dec_proc.wait()
            enc_rc = enc_proc.wait()
            mx.clear_cache()

        if dec_rc != 0:
            raise RuntimeError(f"FFmpeg decoder failed with exit code {dec_rc}")
        if enc_rc != 0:
            raise RuntimeError(f"FFmpeg encoder failed with exit code {enc_rc}")

        elapsed = time.perf_counter() - t0
        return {
            "frames_written": frames_written,
            "elapsed_sec": elapsed,
            "vfi_used": vfi.name if fps_mult > 1 else "off",
            "vsr_used": vsr.name,
            "codec": codec,
            "color_space": color_space,
        }
