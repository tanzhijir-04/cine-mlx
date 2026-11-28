from __future__ import annotations

import math

import mlx.core as mx


# Exact 3x3 linear gamut conversion matrices (row-major, applied as rgb @ M.T)
# Rec.709 (D65) -> Rec.2020 (D65)  [used by Apple Log]
_M_709_TO_2020 = mx.array(
    [
        [0.6274039, 0.3292830, 0.0433131],
        [0.0690973, 0.9195404, 0.0113623],
        [0.0163914, 0.0880133, 0.8955953],
    ],
    dtype=mx.float32,
)

# Rec.709 (D65) -> DaVinci Wide Gamut (D65)
_M_709_TO_DWG = mx.array(
    [
        [0.4945036, 0.3407740, 0.1647224],
        [0.0677995, 0.8229771, 0.1092234],
        [0.0176071, 0.1066847, 0.8757082],
    ],
    dtype=mx.float32,
)

# Rec.709 (D65) -> ACEScg / AP1 (D60 Bradford adapted)
_M_709_TO_AP1 = mx.array(
    [
        [0.6130974, 0.3395231, 0.0473795],
        [0.0701937, 0.9163539, 0.0134524],
        [0.0206156, 0.1095698, 0.8698146],
    ],
    dtype=mx.float32,
)


def _apply_matrix(rgb: mx.array, mat: mx.array) -> mx.array:
    return mx.matmul(rgb.astype(mx.float32), mat.T)


def _encode_apple_log(linear_2020: mx.array) -> mx.array:
    """Official Apple Log encoding curve (Apple Log Profile White Paper).

    Maps scene linear Rec.2020 reflectance into [0, 1] Apple Log.
    """
    r0 = -0.05641088
    rt = 0.01
    c = 47.28711236
    beta = 0.00964052
    gamma = 0.08550479
    delta = 0.69336945

    r = linear_2020.astype(mx.float32)
    quad = c * mx.power(mx.maximum(r - r0, 0.0), 2.0)
    log_part = gamma * mx.log2(mx.maximum(r + beta, 1e-6)) + delta
    out = mx.where(r < r0, 0.0, mx.where(r < rt, quad, log_part))
    return mx.clip(out, 0.0, 1.0)


def _encode_davinci_intermediate(linear_dwg: mx.array) -> mx.array:
    """Official Blackmagic DaVinci Intermediate Log encoding curve."""
    a = 0.0075
    b = 7.0
    c = 0.07329248
    m = 10.44426855
    lin_cut = 0.00262409

    x = linear_dwg.astype(mx.float32)
    log_part = (mx.log2(mx.maximum(x + a, 1e-6)) + b) * c
    lin_part = x * m
    out = mx.where(x <= lin_cut, lin_part, log_part)
    return mx.clip(out, 0.0, 1.0)


def _encode_acescct(linear_ap1: mx.array) -> mx.array:
    """Official Academy ACEScct Log encoding curve."""
    cut = 0.0078125
    slope = 10.5402377416545
    offset = 0.0729055341958355

    x = linear_ap1.astype(mx.float32)
    lin_part = slope * x + offset
    log_part = (mx.log2(mx.maximum(x, 1e-6)) + 9.72) / 17.52
    out = mx.where(x <= cut, lin_part, log_part)
    return mx.clip(out, 0.0, 1.0)


def _encode_rec709(linear_709: mx.array) -> mx.array:
    x = mx.clip(linear_709.astype(mx.float32), 0.0, 1.0)
    low = 4.5 * x
    high = 1.099 * mx.power(mx.maximum(x, 1e-6), 0.45) - 0.099
    return mx.clip(mx.where(x < 0.018, low, high), 0.0, 1.0)


def encode_color_space(
    linear_709: mx.array,
    color_space: str = "apple-log",
    grain: float = 0.08,
    frame_seed: int = 0,
) -> mx.array:
    """Convert Scene Linear Rec.709 (FP32) to target Log/Display space + optional grain + 10-bit TPDF dither.

    Returns [H, W, 3] float32 in [0, 1].
    """
    cs = color_space.lower().strip()
    if cs == "apple-log":
        wide = _apply_matrix(linear_709, _M_709_TO_2020)
        encoded = _encode_apple_log(wide)
    elif cs == "davinci-wg":
        wide = _apply_matrix(linear_709, _M_709_TO_DWG)
        encoded = _encode_davinci_intermediate(wide)
    elif cs == "acescct":
        wide = _apply_matrix(linear_709, _M_709_TO_AP1)
        encoded = _encode_acescct(wide)
    elif cs == "rec709":
        encoded = _encode_rec709(linear_709)
    else:
        raise ValueError(f"Unsupported color_space: {color_space}")

    h, w, c = encoded.shape
    key = mx.random.key(frame_seed * 7919 + 17)

    # Subtle monochromatic + slight chroma film grain in Log space
    # Masks residual AI smoothness and breaks up 10-bit compression blocking
    if grain > 1e-4:
        k1, k2 = mx.random.split(key)
        luma_noise = mx.random.normal((h, w, 1), key=k1, dtype=mx.float32)
        chroma_noise = mx.random.normal((h, w, c), key=k2, dtype=mx.float32)
        # Weight grain strongest in midtones (like real silver halide film)
        mid_weight = 4.0 * encoded * (1.0 - encoded)
        sigma = 0.012 * float(grain)
        encoded = encoded + (0.8 * luma_noise + 0.2 * chroma_noise) * sigma * (
            0.35 + 0.65 * mid_weight
        )

    # 10-bit TPDF dithering (eliminates quantization banding cleanly)
    kd1, kd2 = mx.random.split(mx.random.key(frame_seed * 104729 + 31))
    u1 = mx.random.uniform(shape=(h, w, c), key=kd1, dtype=mx.float32)
    u2 = mx.random.uniform(shape=(h, w, c), key=kd2, dtype=mx.float32)
    tpdf = (u1 - u2) / 1023.0
    encoded = mx.clip(encoded + tpdf, 0.0, 1.0)
    return encoded


def ffmpeg_color_flags(color_space: str) -> list[str]:
    """Return FFmpeg NCLC metadata flags for proper recognition in DaVinci Resolve / FCPX / QuickTime."""
    cs = color_space.lower().strip()
    if cs == "apple-log":
        # Apple Log lives in Rec.2020 primaries + Rec.2020 NCL matrix.
        # Note: Apple's proprietary Apple Log transfer uses QuickTime metadata or bt2020-10/unknown;
        # marking primaries=bt2020 + colorspace=bt2020nc + color_trc=arib-std-b67? No: for Log grading
        # in DaVinci Resolve / FCPX, keeping color_trc unspecified or bt709/linear avoids unwanted
        # display tone-mapping, while primaries=bt2020 + colorspace=bt2020nc preserves exact 10-bit YCbCr matrix!
        return [
            "-color_primaries",
            "bt2020",
            "-colorspace",
            "bt2020nc",
            "-color_trc",
            "bt2020-10",
            "-color_range",
            "tv",
        ]
    if cs in ("davinci-wg", "acescct"):
        return [
            "-color_primaries",
            "bt2020",
            "-colorspace",
            "bt2020nc",
            "-color_trc",
            "bt2020-10",
            "-color_range",
            "tv",
        ]
    return [
        "-color_primaries",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
    ]
