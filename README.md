# Cine-MLX (Cine-Upscale)

<p align="center">
  <strong>Apple Silicon 原生零拷贝本地视频超分、任意帧率补帧与 SDR → HDR10 / Log 后期增强工作站</strong><br/>
  Rust + Tauri v2 + Objective-C++20 + VideoToolbox IOSurface + Metal Compute Shaders + MLX C++
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Platform-macOS%20Apple%20Silicon%20(M1%2FM2%2FM3%2FM4)-000000?logo=apple" alt="Apple Silicon" />
  <img src="https://img.shields.io/badge/Compute-MLX%20C%2B%2B%20%2B%20Metal-0a84ff" alt="MLX + Metal" />
  <img src="https://img.shields.io/badge/Pipeline-Zero--Copy%20VideoToolbox%20IOSurface-30d158" alt="Zero Copy" />
  <img src="https://img.shields.io/badge/Output-10--bit%20HDR10%20PQ%20%7C%20HLG%20%7C%20Apple%20Log-ff9f0a" alt="10-bit HDR/Log" />
</p>

---

## 软件界面预览

![Cine-Upscale macOS 桌面界面](docs/assets/cine-mlx-ui.jpg)

- **实时分屏对比**：拖动分割线即时对比原片 SDR 与 AI 超分 + HDR/Log 成片，支持 `Z` 键 **200% 细节放大** 与 `W` 键 **四角可抛掷亮度波形示波器**。
- **任意目标帧率**：内置 `30 / 50 / 60 / 90 / 120` 预设及 **自定义帧率（1–240 fps）**，输入多少输出多少。
- **多线程模型管理**：4 / 8 / 12 线程并发 HTTP Range 分片下载开源 MLX 权重，每个模型附带清晰的效果与适用场景说明。
- **性能资源管理器**：标题栏实时胶囊与完整监控面板（`M` 键），直观查看 Apple Silicon CPU 各核心负载、统一内存、MLX GPU 活跃/峰值显存并支持一键释放缓存。

---

## 核心创新点（Innovations）

1. **彻底移除 FFmpeg 管道的真零拷贝媒体管线（Zero-FFmpeg-Pipe）**
   - 传统开源视频 AI 工具普遍采用 `FFmpeg 解码 → OS Pipe 原始字节拷贝 → Python/NumPy → CPU swscale → FFmpeg 编码`，4K/6K 下管道带宽高达 3–7.5 GB/s。
   - 本项目通过 `AVAssetReader (VideoToolbox)` → `CVMetalTextureCache` 零拷贝绑定 `IOSurface` → 共享统一内存 `MTLBuffer` → `libmlx.dylib` C++ → 融合 Metal Shader 直写 `AVAssetWriter` 的 10-bit `IOSurface`（`p010le` / `p210le`）→ 硬件 VideoToolbox 编码 + 原生压缩音频直通，**纯框架与着色器后处理路径实测高达 93 fps（超实时近 2 倍）**。

2. **双 Pass 空间光照场 SDR → 真 HDR10 (PQ 1000 nit) / HLG / Apple Log**
   - 解决“简单色彩矩阵转换只是把画面变灰”的行业痛点。
   - **Pass 1 (`itm_build_illum_map`)**：在 GPU 计算低频 2D 空间光照场，区分真实光源、天空、反光高光与暗部阴影。
   - **Pass 2 (`fused_resize_itm_log_yuv10`)**：在单次融合着色器内依次完成 **Retinex 局部对比度去雾分离 → 8-bit 去色带 → Rec.709 EOTF 线性化 → 空间 Gain-Map 高光拓展（最高 1000 nit）→ Rec.2020 广色域映射 → 官方 SMPTE ST.2084 PQ / BT.2100 HLG / Apple Log / DaVinci Intermediate 编码 → 胶片颗粒 + 10-bit TPDF 抖动 → 10-bit Y/UV 平面直写**，并写入标准 macOS NCLC 元数据（在 MacBook Pro XDR 屏幕上直接触发真 HDR 亮度）。

3. **双架构原生 C++ MLX 超分引擎 + GPU 显存缓存秒刷实时预览**
   - 在 C++ `mlx::core` 中同时原生实现了 **`SRVGGNetCompact`**（`Real-ESRGAN-general-x4v3` & 夜景降噪 `WDN`）与 **`RRDBNet`**（23 层 `Real-ESRGAN-x4plus` & 6 层 `Real-ESRGAN-anime-6B`），支持 `mx::compile` 编译融合、Micro-Batch 批处理与 4K/6K 羽化分块防 OOM。
   - 实时预览将当前帧的神经网络超分 FP16 张量常驻统一内存，切换色彩空间或拖动 HDR 动态拓展 / 胶片颗粒滑块时仅重跑 Metal 着色器，实现 **< 10ms 实时交互反馈**。

4. **任意时间步 GPU 光流插帧 + 自动硬切转场保护**
   - 打破传统仅支持 `2× / 4×` 整数倍补帧的限制，通过 Metal 2 尺度 Lucas-Kanade 稠密光流 + 遮挡感知双向 Warp，支持 `30 / 50 / 60 / 90 / 120` 及任意自定义帧率（`1–240 fps`）；硬切镜头自动跳过插帧，避免转场果冻鬼影。

5. **极小体积的 10-bit HDR / Log 硬件编码**
   - 默认采用 Apple Silicon 硬件 `HEVC Main10 (p010le)` 质量模式，1080p 48fps 真 10-bit HDR10 PQ / Apple Log 成片码率仅约 **6–8 Mbps（~0.8–0.9 MB/s）**，仅为 ProRes 422 HQ 体积的 **1/30**，同时保留 10-bit 调色精度与剪辑软件硬件丝滑回放。

---

## 技术路线与性能演进（Technical Route）

### 三代架构实测演进（Apple M1 Pro 32GB）

测试基准：`854×480 @ 24fps` 8-bit Rec.709 含音轨 → `1920×1080 @ 48fps` 紧凑 10-bit HEVC HDR10 / Apple Log

| 演进阶段 | 核心技术路线 | 实测速度 | 1 秒耗时 | 导出体积 | 相对提速 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v1 Python 原型** | Rust 调度 + Python/MLX + FFmpeg `rgb48le` 管道（串行，Tile=384） | `0.76 fps` | ~63.0s | `1.00 MB` | 1.0× |
| **v2 Python 优化** | Python/MLX + `mx.compile` + 大分块 + NCLC 比特流注入 | `1.43 fps` | 34.08s | `0.99 MB` | 1.9× |
| **v3 原生零拷贝 (AI 超分)** | **Rust + `libmlx.dylib` C++ (Batch=4) + VideoToolbox `IOSurface` + 融合 Metal Shader（0 FFmpeg 管道）** | **`2.79 fps`** | **17.22s** | **`0.89 MB`** | **3.7×** |
| **v3 原生零拷贝 (极速档)** | **Rust + VideoToolbox `IOSurface` + 纯 Metal 光流/Catmull-Rom/2-Pass HDR/P010** | **`93.00 fps`** | **0.52s** | **`0.73 MB`** | **122×** |

### 技术栈选型与演进路线图

- **已落地（v0.2.0）**
  - **桌面壳与编排**：Rust + Tauri v2（原生 macOS Overlay 标题栏、零外部 CDN 离线前端、`tokio` 多线程分片下载器、`sysinfo` + MLX 实时资源管理器）。
  - **原生零拷贝计算核**：Objective-C++20 + `AVFoundation` / `VideoToolbox` / `CoreVideo` / `IOSurface` + 运行时编译 Metal Compute Shaders（无需 Xcode）+ `libmlx.dylib` C++（支持 `SRVGGNetCompact` 与 `RRDBNet`）。
  - **实验回退引擎**：保留 `engine/`（Python + `uv` + `mlx`）用于快速验证最新论文权重。
- **规划中（v0.3+）**
  - 接入一步视频扩散超分模型（`SeedVR2` / `FlashVSR+`）作为电影级“纹理脑补”档位；
  - 将 `RIFE 4.25` 深度光流网络原生移植至 C++ MLX；
  - 导出 Final Cut Pro (`FxPlug 4`) 与 DaVinci Resolve (`OFX`) 原生插件形态。

---

## 软件架构图（Architecture）

### 1. 单进程原生零拷贝总架构

```mermaid
flowchart TB
    subgraph App["Cine-Upscale.app (单进程原生二进制 · Rust + Tauri v2 + C ABI)"]
        UI["Tauri v2 WebView 前端 (100% 离线)\n分屏对比 / 200% 放大 / 波形示波器 / 任意帧率"]
        Mgr["多线程模型下载管理器 (models.rs)\ntokio 4~12 线程 HTTP Range 分片并发写入"]
        Mon["性能资源管理器 (monitor.rs)\nsysinfo CPU/统一内存 + MLX GPU 实时显存"]

        subgraph StageA["异步线程 A: 硬件解码 + Metal 光流补帧 (cine_native.mm)"]
            AVRead["AVAssetReader (VideoToolbox 硬解)\n输出 IOSurface BGRA8 CVPixelBuffer"]
            K1["Metal Kernel #1: bgra_tex_to_fp16_rgb\nCVMetalTextureCache 零拷贝 -> 统一内存 FP16"]
            VFI["Metal Kernel #2: vfi_lk_interpolate\n硬切转场检测 + 任意帧率 GPU 2 尺度光流"]
        end

        Ring["统一内存环形批队列\nMTLResourceStorageModeShared (Batch = 1~4)"]

        subgraph StageB["主 GPU 线程 B: MLX C++ 超分 + 2-Pass 空间 HDR 融合着色器"]
            MLX["libmlx.dylib C++ (UnifiedMlxVSR)\nSRVGGNetCompact / RRDBNet 23B & 6B"]
            K3A["Metal Kernel #3A: itm_build_illum_map\n2D 空间低频光照场 (1/8 分辨率)"]
            K3B["Metal Kernel #3B: fused_resize_itm_log_yuv10\nCatmull-Rom + 局部对比去雾 + 1000 nit Gain-Map\n+ PQ/HLG/Apple Log/DWG + 颗粒 + 10-bit 抖动\n+ 直写 10-bit P010/P210 Y/UV 平面"]
        end

        subgraph StageC["硬件零拷贝编码 + 音频直通"]
            Pool["AVAssetWriterInputPixelBufferAdaptor\n复用 IOSurface 10-bit CVPixelBufferPool"]
            AVWrite["AVAssetWriter (VideoToolbox 硬编)\n10-bit HEVC Main10 / ProRes LT & HQ\n+ SMPTE ST.2084 PQ / HLG / Rec.2020 NCLC"]
            Audio["独立音频直通线程\n压缩音轨零重编码回灌"]
        end
    end

    UI <--> Mgr
    UI <--> Mon
    UI -- "C FFI (实时预览 / 导出)" --> StageA
    AVRead -- "0-copy IOSurface" --> K1 --> VFI --> Ring
    Ring -- "0-copy wrap MTLBuffer" --> MLX
    MLX -- "0-copy Unified Memory" --> K3A --> K3B
    K3B -- "直写 r16Unorm / rg16Unorm" --> Pool --> AVWrite
    Audio --> AVWrite
```

### 2. 像素位深与色彩精度流水线

```mermaid
flowchart LR
    In["输入原片\n480P/720P 24fps\n8-bit Rec.709"]
    Dec["VideoToolbox 硬解\nIOSurface BGRA8\n-> FP16"]
    VFI["任意帧率 VFI\n30/50/60/90/120\n或 1~240 自定义"]
    VSR["MLX C++ 超分\nRRDB-23B / 6B\nSRVGG / Metal 极速"]
    Illum["空间光照场\nGPU 2D 高斯\n光源/暗部感知"]
    HDR["SDR -> HDR 重建 (FP32)\n局部去雾 + 高光 1000 nit\nRec.2020 广色域映射"]
    Enc["直写 10-bit P010/P210\nPQ / HLG / Apple Log\n+ 颗粒 + 10-bit 抖动"]
    Out["成品输出 (.mov)\n紧凑 10-bit HDR/Log\n+ 无损原音轨"]

    In --> Dec --> VFI --> VSR --> Illum --> HDR --> Enc --> Out
```

---

## 快速开始

### 方式一：直接下载 Release 安装包（推荐）
1. 前往本仓库 **Releases** 页面下载 `Cine-Upscale-v0.2.0-macos-arm64.dmg`；
2. 打开 DMG，将 `Cine-Upscale.app` 拖入「应用程序」文件夹（已内置 `libmlx.dylib`、`mlx.metallib` 与 Metal 着色器，无需安装 Python 或 Homebrew）；
3. 首次打开若 macOS 提示未签名，右键点击应用选择「打开」或执行 `xattr -cr /Applications/Cine-Upscale.app`；
4. 在应用内点击顶部 **「模型管理」**，多线程下载所需模型权重（如 `Real-ESRGAN 精细修复`、`通用超分`、`夜景降噪`、`动漫线条`）即可开始使用。

### 方式二：从源码编译与打包
**前置依赖（Apple Silicon macOS 14+）**：
```bash
brew install mlx rust ffmpeg
```

**编译并打包自包含 macOS `.app` 与 `.dmg`**：
```bash
git clone https://github.com/tanzhijir-04/cine-mlx.git
cd cine-mlx
./scripts/package_macos.sh 0.2.0
open Cine-Upscale.app
```

**命令行（CLI）模式示例**：
```bash
# 480P 24fps Rec.709 -> 1080P 48fps 真 10-bit HDR10 PQ（紧凑体积）
./target/release/cine-upscale enhance input.mp4 -o out_hdr10.mov \
  --scale 1080p --fps-mult 2 --color-space hdr10-pq --codec hevc-10bit --quality 68

# 极速超实时（~93 fps）-> 10-bit Apple Log
./target/release/cine-upscale enhance input.mp4 -o out_apple_log.mov \
  --vsr-backend mlx-fast --scale 1080p --fps-mult 2 --color-space apple-log --codec hevc-10bit
```

---

## 项目目录说明

```text
cine-mlx/
├── apps/desktop/                 # Tauri v2 桌面端 (离线前端 + Rust 后端/多线程下载/资源监控)
├── crates/cine-cli/              # 原生零拷贝 CLI 工具 (Rust)
├── native/                       # 核心零拷贝引擎 (Objective-C++20 + Metal Shaders + MLX C++)
│   ├── include/cine_native.h
│   ├── shaders/cine_kernels.metal
│   └── src/cine_native.mm
├── engine/                       # 可选 Python + MLX 实验性回退引擎
├── docs/                         # 架构文档与界面截图资源
└── scripts/package_macos.sh      # 一键打包自包含 .app / .dmg / CLI 归档脚本
```
