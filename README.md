# Cine-Upscale (终极原生零拷贝: Rust + MLX C++ + VideoToolbox `IOSurface` + Metal)

基于 **Apple Silicon 统一内存零拷贝管线** 的本地视频超分、补帧与 Rec.709 → 紧凑 10-bit Log 增强工具：
- **彻底去掉 FFmpeg 管道（默认 `--engine native`）**：`AVAssetReader (VideoToolbox)` → `IOSurface` 零拷贝 `MTLTexture` → Metal 光流补帧 → `libmlx.dylib` C++ 批量编译超分 → **单 Pass 融合 Metal Shader**（Catmull-Rom 缩放 + 去色带 + 逆色调映射 + 宽色域 Log + 颗粒 + 10-bit 抖动 + 直写 `p010le`/`p210le` 平面）→ `AVAssetWriter (VideoToolbox 10-bit HEVC Main10 / ProRes)` + 原生音频零重编码直通。
- **紧凑体积 10-bit Log 导出**：默认 `hevc-10bit`（`1920×1080 @ 48fps` 实测仅 **~6–7.5 Mbps / 0.7–0.9 MB/s**），比 ProRes 422 HQ 小 30 倍以上，且保留完整 10-bit Log 调色空间与 Rec.2020 NCLC 元数据。
- **保留 `--engine python` 回退通道**：方便后续接入实验性 Python/MLX 扩散模型（如 `SeedVR2` / `FlashVSR`）或 `libx265` 10-bit 4:2:2 软编。

## 快速使用

```bash
cd /Users/zhijie.tan/.gemini/antigravity/scratch/cine-upscale

# 1. 系统与零拷贝 GPU 自检
./target/release/cine-upscale doctor

# 2. 原生零拷贝 + Real-ESRGAN-x4 (Batch=4, 1080p 48fps 紧凑 10-bit Apple Log)
./target/release/cine-upscale enhance input.mp4 -o out_esrgan_apple_log.mov \
  --scale 1080p --fps-mult 2 --color-space apple-log --codec hevc-10bit --quality 68 --batch-size 4

# 3. 原生零拷贝 + 纯 Metal 极速管线 (M1 Pro 实测 93 fps，超实时完成补帧 + 超分 + 转 Apple Log!)
./target/release/cine-upscale enhance input.mp4 -o out_fast_apple_log.mov \
  --vsr-backend mlx-fast --scale 1080p --fps-mult 2 --color-space apple-log --codec hevc-10bit --quality 68

# 4. 拉 4K DaVinci Wide Gamut (ProRes 422 LT 10-bit 4:2:2 零拷贝 p210le)
./target/release/cine-upscale enhance input.mp4 -o out_4k_dwg.mov \
  --scale 4k --fps-mult 2 --color-space davinci-wg --codec prores-lt
```

详见架构与实测基准：[docs/architecture.md](docs/architecture.md)
