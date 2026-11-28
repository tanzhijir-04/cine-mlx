# Cine-Upscale 终极原生零拷贝软件架构

默认模式已升级为 **单进程原生零拷贝管线（Rust CLI + Objective-C++20 + VideoToolbox `IOSurface` + Metal Compute Shaders + `libmlx.dylib` C++）**，彻底移除 FFmpeg 管道与 Python 运行时开销；同时保留 `--engine python` 作为实验性大模型回退通道。

---

## 1. 终极原生零拷贝架构图

```mermaid
flowchart TB
    subgraph RustBin["单进程原生二进制: cine-upscale (Rust + C ABI FFI)"]
        CLI["Rust CLI (crates/cine-cli)\n参数解析 / 进度条 / 媒体探测"]

        subgraph StageA["异步线程 A: 硬件解码 + Metal VFI (native/src/cine_native.mm)"]
            AVRead["AVAssetReader (VideoToolbox 硬解)\n输出 IOSurface BGRA8 CVPixelBuffer"]
            K1["Metal Kernel #1: bgra_tex_to_fp16_rgb\n零拷贝绑定 MTLTexture -> 统一内存 FP16"]
            VFI["Metal Kernel #2: vfi_lk_interpolate\n硬切检测 + GPU 2尺度光流插帧 (<0.2ms)"]
        end

        Ring["统一内存环形批队列\nMTLResourceStorageModeShared (Batch = 4 帧)"]

        subgraph StageB["主 GPU 线程 B: MLX C++ 批量超分 + 融合着色器"]
            MLX["libmlx.dylib C++ (mlx::core::compile)\nReal-ESRGAN-x4 (34层卷积, FP16 Micro-Batch)\n或跳过走纯 Metal 极速超分"]
            K3["Metal Kernel #3: fused_resize_itm_log_yuv10\n单次融合 Pass (零拷贝读取 MLX 统一内存):\n16-tap Catmull-Rom + 去色带 + 逆色调映射 ITM\n+ 宽色域矩阵 + Apple Log/DWG/ACEScct\n+ 胶片颗粒 + 10-bit TPDF 抖动\n+ 直写 10-bit P010/P210 Y/UV 平面"]
        end

        subgraph StageC["硬件零拷贝编码 + 原生音频直通"]
            Pool["AVAssetWriterInputPixelBufferAdaptor\n复用 IOSurface 10-bit CVPixelBufferPool"]
            AVWrite["AVAssetWriter (VideoToolbox 硬编)\n10-bit HEVC Main10 / ProRes LT/HQ\n+ Rec.2020 NCLC 色彩标签"]
            Audio["独立音频直通线程\n压缩音频零重编码直接回灌"]
        end
    end

    CLI -- "C FFI (cine_native_enhance)" --> AVRead
    AVRead -- "CVMetalTextureCache (0-copy)" --> K1
    K1 --> VFI --> Ring
    Ring -- "0-copy wrap MTLBuffer" --> MLX
    MLX -- "newBufferWithBytesNoCopy (0-copy)" --> K3
    K3 -- "直写 Y(r16Unorm) & UV(rg16Unorm)" --> Pool
    Pool --> AVWrite
    Audio --> AVWrite
```

---

## 2. M1 Pro (32GB) 同素材实测性能对比

测试素材：`854×480 @ 24fps` 8-bit Rec.709 含音轨 → **`1920×1080 @ 48fps` 紧凑 10-bit HEVC Apple Log**

| 方案 | 架构路径 | 实测速度 | 1 秒耗时 | 成片体积 | 相对提速 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v1 Python MVP** | Python/MLX + FFmpeg `rgb48le` 管道 (串行, Tile=384) | `0.76 fps` | ~63s | `1.00 MB` | 1.0x |
| **v2 Python 优化** | Python/MLX + `mx.compile` + FFmpeg 管道 (Tile=960) | `1.43 fps` | 34.08s | `0.99 MB` | 1.9x |
| **v3 原生零拷贝 + Real-ESRGAN-x4** | **Rust + MLX C++ (Batch=4, Compiled) + VideoToolbox `IOSurface` + Metal 融合着色器 (0 FFmpeg 管道)** | **`2.79 fps`** | **17.22s** | **`0.89 MB`** | **3.7x** |
| **v3 原生零拷贝 + Metal 极速超分** | **Rust + VideoToolbox `IOSurface` + 纯 Metal 光流/Catmull-Rom/ITM/Apple Log/P010** | **`93.00 fps`** | **0.52s** | **`0.73 MB`** | **122x** |
