# Cine-MLX (Cine-Upscale)

一个跑在 Apple Silicon 本地算力上的视频超分、补帧与 SDR 转 HDR / Log 工具，基于 Rust、Tauri v2、Objective-C++20、Metal 与 MLX C++ 构建。

![Cine-Upscale 界面截图](docs/assets/cine-mlx-ui.jpg)

## 它能做什么

- **视频超分**：内置 `SRVGGNetCompact` 与 23 层 / 6 层 `RRDBNet` 原生 C++ MLX 推理，支持 1080p、2K、4K、6K 输出，也提供纯 Metal 的快速锐化放大档位。
- **任意目标帧率补帧**：提供 30、50、60、90、120 fps 预设，外加 1–240 fps 任意自定义帧率；遇到镜头硬切时自动跳过插帧，减少转场重影。
- **SDR 转 HDR10 / HLG / Log**：输出 10-bit Rec.2020 HDR10 (SMPTE ST.2084 PQ)、BT.2100 HLG、Apple Log 或 DaVinci Wide Gamut，默认用 Apple Silicon 硬件 HEVC Main10 编码控制文件体积。
- **实时 AI 分屏对比**：暂停或拖动进度条时直接调用本地 MLX 神经网络渲染当前帧，支持 `Z` 键 200% 细节放大与 `W` 键亮度波形图；超分张量会缓存到 GPU 统一内存，调 HDR 或色彩参数时在 10ms 内刷新。
- **多线程模型管理与资源监控**：模型下载支持 4 / 8 / 12 线程 HTTP Range 分片并发；顶部状态栏和性能面板（`M` 键）显示 CPU 各核负载、统一内存与 MLX 显存占用。关闭主窗口时会立即中止任务、清空 MLX/Metal 显存缓存并退出进程，不在后台占内存。

---

## 架构设计

![Cine-MLX 零拷贝架构图](docs/assets/architecture.svg)

整套渲染管线跑在单个原生进程内，没有外部 FFmpeg 管道，也没有 Python 推理子进程：

1. **硬件解码零拷贝**：`AVAssetReader`（VideoToolbox）解码出 `IOSurface` 支持的 `CVPixelBuffer`，通过 `CVMetalTextureCache` 直接绑定为 Metal 纹理，由着色器写入统一内存的 FP16 缓冲区。
2. **GPU 光流与 MLX 批量推理**：先在 Metal 里做 2 尺度 Lucas-Kanade 稠密光流插帧，再把 1–4 帧组成微批次交给 `libmlx.dylib` C++ 执行 `RRDBNet` 或 `SRVGGNetCompact` 超分；超分输出通过 `newBufferWithBytesNoCopy` 直接交回 Metal。
3. **两步空间光照场 + 10-bit 直写编码**：Metal 先算一张 1/8 分辨率的 2D 空间光照图，再在单次融合 Pass 里完成缩放、8-bit 去色带、局部对比分离、高光拓展（最高 1000 nit）、广色域矩阵、PQ / HLG / Log 曲线、胶片颗粒与 10-bit TPDF 抖动，直接写入 `AVAssetWriter` 复用的 10-bit `p010le` / `p210le` `IOSurface` 平面。
4. **音频直通**：原片压缩音轨在独立线程里零重编码写入同一个 `.mov` 容器。

---

## 实现上的几个取舍与亮点

- **去掉 FFmpeg 管道**：早期版本把 16-bit `rgb48le` 通过管道喂给 FFmpeg，再由 CPU `swscale` 转成 10-bit YUV，4K 60fps 下管道吞吐要到 3 GB/s。改用 `VideoToolbox IOSurface` 与 Metal 直写后，整套编解码加后处理开销压到了每帧 ~10ms（纯 Metal 管线实测 93 fps）。
- **让 SDR 转 HDR 不只是“变灰”**：仅靠 1D 曲线把 8-bit Rec.709 映射到 Log 或 PQ，画面往往发灰发闷。加入 2D 空间光照场后，着色器能区分光源、反光高光和阴影腔体，先做局部对比去雾再按空间权重拉伸高光，并写入标准 NCLC 元数据（`bt2020` / `smpte2084` / `bt2020nc`），在支持 HDR 的 Mac 屏幕上能触发真实的峰值亮度。
- **双架构 C++ MLX 超分**：同一个原生加载器自动识别 `SRVGGNetCompact`（`Real-ESRGAN-general-x4v3`、夜景降噪 `WDN`）和 `RRDBNet`（23 层 `x4plus`、6 层 `anime-6B`），不用拆成两套运行时。
- **紧凑 10-bit 体积**：ProRes 422 HQ 在 1080p48 下码率约 300 Mbps，本地存放压力很大。默认采用硬件 HEVC Main10 (`p010le`) 质量模式后，1080p48 真 10-bit HDR10 / Apple Log 实测在 6–8 Mbps（约 0.8–0.9 MB/s），体积缩到约 1/30，剪辑软件里回放也比较轻快；需要 4:2:2 帧内母版时仍可切到 ProRes LT / HQ。
- **关闭即释放资源**：在 Tauri 窗口关闭事件里显式中止进行中的导出和下载线程，释放 C++ 侧持有的 Metal 预览缓冲与 MLX 权重张量，清理 `/tmp` 临时帧并退出主进程。

---

## 技术路线与实测数据

### 三轮迭代对比（Apple M1 Pro 32GB）

测试素材为同一段 `854×480 @ 24fps` 8-bit Rec.709 含音轨视频，目标输出 `1920×1080 @ 48fps` 10-bit HEVC HDR10 / Apple Log：

| 阶段 | 路线 | 平均速度 | 1 秒耗时 | 成片大小 |
| :--- | :--- | :---: | :---: | :---: |
| v1 | Rust 调度 + Python/MLX + FFmpeg `rgb48le` 管道（串行，Tile 384） | 0.76 fps | ~63.0s | 1.00 MB |
| v2 | Python/MLX + `mx.compile` + 大分块 + NCLC 注入 | 1.43 fps | 34.08s | 0.99 MB |
| v3（AI 超分） | Rust + MLX C++ (Batch 4) + VideoToolbox `IOSurface` + 融合 Metal Shader | **2.79 fps** | **17.22s** | **0.89 MB** |
| v3（纯 Metal） | Rust + VideoToolbox `IOSurface` + Metal 光流 / Catmull-Rom / 2-Pass HDR | **93.00 fps** | **0.52s** | **0.73 MB** |

### 后续计划

- 接入一步视频扩散超分模型（`SeedVR2` / `FlashVSR+`），补齐 480p 拉 4K/6K 时生成纹理的能力；
- 将 `RIFE 4.25` 深度光流网络移植到 C++ MLX，替代当前 2 尺度传统光流；
- 封装为 DaVinci Resolve (`OFX`) 或 Final Cut Pro (`FxPlug 4`) 插件。

---

## 安装与使用

### 直接下载安装包（Apple Silicon macOS 14+）

1. 在 [Releases](https://github.com/tanzhijir-04/cine-mlx/releases) 下载 `Cine-Upscale-v0.2.0-macos-arm64.dmg`。
2. 打开镜像，把 `Cine-Upscale.app` 拖进「应用程序」。安装包里已经打入了 `libmlx.dylib`、`mlx.metallib` 和 Metal 着色器，不需要先装 Python 或 Homebrew。
3. 首次打开如果系统拦截未公证应用，右键点「打开」或运行：
   ```bash
   xattr -cr /Applications/Cine-Upscale.app
   ```
4. 打开软件后点击右上角「模型管理」，按需要下载超分权重即可开始处理。

### 从源码编译

需要 Apple Silicon Mac（macOS 14+），先安装依赖：

```bash
brew install mlx rust ffmpeg
```

拉取代码并打包自包含 `.app` 和 `.dmg`：

```bash
git clone https://github.com/tanzhijir-04/cine-mlx.git
cd cine-mlx
./scripts/package_macos.sh 0.2.0
open Cine-Upscale.app
```

也可以直接用命令行工具（CLI）：

```bash
# 480P 24fps Rec.709 -> 1080P 48fps 10-bit HDR10 PQ
./target/release/cine-upscale enhance input.mp4 -o out_hdr10.mov \
  --scale 1080p --fps-mult 2 --color-space hdr10-pq --codec hevc-10bit --quality 68

# 纯 Metal 极速档 -> 10-bit Apple Log
./target/release/cine-upscale enhance input.mp4 -o out_apple_log.mov \
  --vsr-backend mlx-fast --scale 1080p --fps-mult 2 --color-space apple-log --codec hevc-10bit
```

---

## 目录结构

```text
cine-mlx/
├── apps/desktop/                 # Tauri v2 桌面端（离线前端、多线程模型下载、资源监控）
├── crates/cine-cli/              # 原生零拷贝命令行工具
├── native/                       # 核心零拷贝引擎（Objective-C++20 + Metal + MLX C++）
│   ├── include/cine_native.h
│   ├── shaders/cine_kernels.metal
│   └── src/cine_native.mm
├── engine/                       # Python + MLX 实验性回退管线
├── docs/assets/                  # 架构图 SVG 与软件界面截图
└── scripts/package_macos.sh      # 打包自包含 .app / .dmg / CLI 脚本
```
