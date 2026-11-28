# Cine-MLX (Cine-Upscale)

<p align="center">
  <img src="apps/desktop/dist/icon.png" width="88" height="88" alt="Cine-Upscale 图标" />
</p>

一个跑在 Apple Silicon 本地算力上的 **Rec.709 转 Log / HDR**、视频超分与流畅补帧工具，基于 Rust、Tauri v2、Objective-C++20、Metal 与 Apple MLX C++ 构建。

核心解决一个剪辑老痛点：手机直出、老微单或网下素材都是 8-bit Rec.709，混进达芬奇 / FCPX 的 Log 时间线里一压高光就变死灰、拉一点就出断层。`Cine-MLX` 直接在本地 GPU 里用开源神经网络重建物理高光宽容度，输出带标准 NCLC 标签的 **10-bit Apple Log / DaVinci Wide Gamut / 真 HDR10**，同时把体积控制在 ProRes 的 1/30 左右。

![Cine-Upscale 界面截图](docs/assets/cine-mlx-ui.jpg)

---

## 核心功能

- **AI 神经逆色调映射（Rec.709 → Log / HDR）**：原生 C++ MLX (`bfloat16`) 接入开源 **GMNet (ICLR 2025)**，内置「真实实拍 1015 nit」与「电影母版 800 nit」双权重。AI 先在画面里语义识别出真正的光源与高光反光，输出物理 HDR Gain Map，再经 Metal 边缘感知双边上采样、时域 EMA 防频闪与官方曲线转出 **Apple Log / DWG / HDR10 PQ / HLG**，不动暗部噪点也不毁肤色；同时保留纯 Metal 物理算法档供极速批量导出。
- **三大功能独立开关**：**转 Log / HDR**、**画质超分**、**流畅补帧** 各自独立开关，按需组合。只想纯粹把 709 转为 10-bit Log 时，关掉超分和补帧即可保持原分辨率与原帧率高速直出。
- **双架构 C++ MLX 超分**：原生加载器自动识别 `SRVGGNetCompact`（`Real-ESRGAN-general-x4v3`、夜景降噪 `WDN`）和 `RRDBNet`（23 层 `x4plus`、6 层 `anime-6B`），支持 1080p / 2K / 4K / 6K 输出，并附带纯 Metal 快速锐化档。
- **4 层金字塔双向光流补帧**：支持 30 / 50 / 60 / 90 / 120 fps 预设及 1–240 fps 任意帧率，通过 4 层图像金字塔追踪高速运动，配合前后向遮挡检测与镜头硬切跳过减少拖影。
- **达芬奇风格交付面板**：内置 5 套一键预设（`达芬奇精调` / `FCPX ProRes` / `紧凑 10-bit` / `HDR10 直出` / `SDR 通用`），支持封装格式（`.mov` / `.mp4`）、视频编码（`HEVC 10-bit` / `ProRes 422 / LT / HQ` / `H.264 8-bit`）、色度采样（`4:2:0` / `4:2:2`）、智能画质或限速码率（`8–150 Mbps`）、关键帧间隔及音频直通 / AAC / 静音。
- **实时 AI 分屏预览 + 资源可控**：暂停或拖时间线时直接用本地 MLX + Metal 渲染当前帧，支持 `Z` 键 200% 放大、`W` 键亮度示波器、`Log 灰片 / 模拟还原` 秒切（GPU 缓存 `< 10ms` 刷新）。顶部状态栏和性能面板（`M` 键）实时显示 CPU、统一内存与 MLX 显存；**关闭主窗口即刻中止任务、清空显存并退出进程**。
- **静默版本检测与原地热更新**：启动 2.5 秒后在后台静默检测 GitHub Release，发现新版本时给出更新日志与安装包体积，支持一键下载挂载替换并自动重启，也可随时选择「稍后再说」或「跳过此版本」。

---

## 架构设计

![Cine-MLX 零拷贝架构图](docs/assets/architecture.svg)

整套渲染管线跑在单个原生进程内，没有外部 FFmpeg 管道，也没有 Python 推理子进程：

1. **硬件解码零拷贝**：`AVAssetReader`（VideoToolbox）解码出 `IOSurface` 支持的 `CVPixelBuffer`，通过 `CVMetalTextureCache` 直接绑定为 Metal 纹理，由着色器写入统一内存的 FP16 缓冲区。
2. **Metal 4 层金字塔光流 + MLX 超分**：开启补帧时先在 Metal 里做 4 层双向 Lucas-Kanade 光流插帧；开启超分时按微批次交给 `libmlx.dylib` C++ 执行 `SRVGGNetCompact` 或 `RRDBNet`，输出经 `newBufferWithBytesNoCopy` 零拷贝交回 Metal。
3. **GMNet (BF16) 神经高光重建 + 10-bit 直写编码**：开启转 Log / HDR 时，MLX `bfloat16` 运行双分支 `GMNet` 预测物理 HDR Gain Map（视频导出时叠加时域 EMA 并在硬切时自动重置，消除帧间频闪），随后在单次融合 Metal Pass 中完成边缘感知双边上采样、8-bit 去色带、`Linear HDR → Apple Log / DWG / PQ / HLG` 官方曲线编码、胶片颗粒与 10-bit TPDF 抖动，直接写入 `AVAssetWriter` 复用的 `p010le` / `p210le` / `nv12` `IOSurface` 平面。
4. **独立音轨线程**：原片音轨支持无损直通、重编码 AAC 320kbps 或静音，与视频编码并行写入同一封装容器。

---

## 几个工程取舍与实测细节

- **为什么 GMNet 用 `bfloat16` 而不是 `float16`**：`GMNet` 的深层无 BN 残差块在 `float16` 下会超过 65504 溢出成 `NaN`。切到 Apple Silicon MLX 原生 `bfloat16`（保留 FP32 指数范围）后，与 FP32 的 Gain Map 平均绝对误差仅 `0.00026`，同时显存直接减半。
- **为什么预测 Gain Map 比直接像素生成更适合剪辑**：Gain Map 与输出分辨率解耦，既保留了原片 100% 锐度、不会把人脸和细节糊成塑料感，又能通过 $\text{HDR}_{\text{linear}} = \text{SDR}_{\text{linear}} \times 2^{\text{GainMap}}$ 还原出干净的物理线性光，一套权重同时精确转出 Apple Log、DWG、HDR10 PQ 和 HLG。
- **硬件编码防踩坑**：M1 / M2 / M3 芯片的 VideoToolbox 硬件 HEVC 编码器仅支持 10-bit 4:2:0（M4 起支持 4:2:2）。当用户在 M1–M3 上选择 HEVC 4:2:2 时，引擎通过 `canApplyOutputSettings` 提前探测并平滑回退到 Main10 4:2:0；需要真正 10-bit 4:2:2 帧内母版时，直接在交付面板切 ProRes 422 / HQ 即可。
- **体积与速度实测（Apple M1 Pro 32GB）**：
  - **GMNet BF16 推理基准（单帧 `mx.compile`）**：
    - `AI 极速 (1/4 尺度)`：480p `61.3 fps`（72 MB）· 1080p `18.1 fps`（258 MB）· 4K `4.9 fps`（948 MB）
    - `AI 精修 (1/2 尺度)`：480p `22.3 fps`（209 MB）· 1080p `4.9 fps`（948 MB）· 4K `1.2 fps`（1.7 GB）
  - **完整端到端管线（`854×480@24fps → 1080p` 10-bit HEVC）**：
    - 纯 Metal + 4 层双向光流 48fps：`53.55 fps`，成片 `0.80 MB`（6.7 Mbps）
    - GMNet BF16 (1/4) + Apple Log 10-bit：峰值 MLX 仅 `74 MB`，稳态推理 `> 20 fps`，成片 `0.68 MB`
    - Real-ESRGAN-x4 (Batch 4) + 10-bit Log：`2.79 fps`，成片 `0.89 MB`

---

## 安装与使用

### 直接下载安装包（Apple Silicon macOS 14+）

1. 在 [Releases](https://github.com/tanzhijir-04/cine-mlx/releases) 下载最新版 `Cine-Upscale-v0.3.0-macos-arm64.dmg`。
2. 打开镜像，把 `Cine-Upscale.app` 拖进「应用程序」。安装包里已内置 `libmlx.dylib`、`mlx.metallib`、Metal 着色器以及两套 **GMNet (BF16)** 权重，不需要 Python 或 Homebrew，装完就能离线把 709 转成 Apple Log。
3. 首次打开若 macOS 提示“已损坏，无法打开”（因个人开源免费项目暂未购置 Apple 年费公证证书）：直接双击 DMG 里的 **`首次打开若提示已损坏请点我.command`**，或在终端运行：
   ```bash
   xattr -cr /Applications/Cine-Upscale.app
   ```
4. 需要 AI 超分时，打开右上角「模型管理」，按需多线程下载 `Real-ESRGAN` 权重即可。

### 从源码编译

需要 Apple Silicon Mac（macOS 14+）：

```bash
brew install mlx rust ffmpeg
```

拉取代码、转换官方 GMNet 权重（可选，约 10 秒）并打包自包含 `.app` 和 `.dmg`：

```bash
git clone https://github.com/tanzhijir-04/cine-mlx.git
cd cine-mlx
python3 scripts/fetch_gmnet_weights.py
./scripts/package_macos.sh 0.3.0
open Cine-Upscale.app
```

也可以直接使用原生命令行工具（CLI）：

```bash
# 8-bit Rec.709 -> 1080p 10-bit Apple Log（自动启用 GMNet BF16）
./target/release/cine-upscale enhance input.mp4 -o out_apple_log.mov \
  --scale 1080p --fps-mult 1 --vsr-backend mlx-fast --color-space apple-log --codec hevc-10bit --quality 72

# 480p 24fps -> 1080p 48fps 真 10-bit HDR10 PQ
./target/release/cine-upscale enhance input.mp4 -o out_hdr10.mov \
  --scale 1080p --fps-mult 2 --color-space hdr10-pq --codec hevc-10bit --quality 72
```

---

## 开源协议

本项目采用 **[非商业开源许可协议 (LICENSE)](LICENSE)**：

- 允许个人免费下载使用、学习研究与非商业修改；你用本软件导出的视频素材与成片归你本人所有。
- **未经作者（[@tanzhijir-04](https://github.com/tanzhijir-04)）书面授权，严禁对本项目源代码、安装包或衍生版本进行二次商用、付费转卖、整合包售卖或商业软件套壳。**
- 第三方模型权重（GMNet、Real-ESRGAN）及依赖库遵循其各自原始许可协议。

---

## 开源致谢

- **[GMNet (ICLR 2025)](https://github.com/qtlark/GMNet)** — 双分支 HDR Gain Map 神经逆色调映射模型
- **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** & **[mlx-community](https://huggingface.co/mlx-community)** — 开源超分架构与 MLX 权重
- **[Apple MLX](https://github.com/ml-explore/mlx)** & **[Tauri v2](https://v2.tauri.app/)**

---

## 目录结构

```text
cine-mlx/
├── apps/desktop/                 # Tauri v2 桌面端（独立模块面板、达芬奇交付、多线程下载、热更新）
├── crates/cine-cli/              # 原生零拷贝命令行工具
├── native/                       # 核心零拷贝引擎（Objective-C++20 + Metal + MLX C++）
│   ├── include/cine_native.h
│   ├── shaders/cine_kernels.metal
│   └── src/cine_native.mm
├── engine/                       # Python + MLX 实验性回退管线
├── docs/assets/                  # 架构图 SVG 与界面截图
└── scripts/
    ├── fetch_gmnet_weights.py    # 拉取并转换官方 GMNet 权重为 MLX BF16 safetensors
    └── package_macos.sh          # 打包自包含 .app / .dmg / CLI 脚本
```
