<div align="center">

<img src="apps/desktop/dist/icon.png" width="96" height="96" alt="Cine-Upscale 图标" />

# Cine-MLX (Cine-Upscale)

**Apple Silicon 原生零拷贝 Rec.709 转 Log / HDR、AI 超分与光流补帧工作站**

基于 Rust · Tauri v2 · Objective-C++20 · Metal · Apple MLX C++ 构建，纯离线本地运行

<br />

<a href="https://github.com/tanzhijir-04/cine-mlx/releases/latest">
  <img src="docs/assets/download-macos-btn.svg" width="292" height="64" alt="下载 macOS 安装包 (Apple Silicon)" />
</a>

<br />

<sub>
  <a href="https://tanzhijir-04.github.io/cine-mlx/"><strong>访问产品官网 &amp; 互动实测页</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/tanzhijir-04/cine-mlx/releases">查看全部版本与 CLI 工具</a>
  &nbsp;·&nbsp;
  支持 macOS 14+ (Apple Silicon)
  &nbsp;·&nbsp;
  <a href="LICENSE">非商业开源 · 禁代码二次商用</a>
</sub>

</div>

<br />

![Cine-Upscale 界面实拍截图](docs/assets/cine-mlx-showcase.jpg)

---

## 解决什么问题？

手机直出、老微单或网络下载的视频大多是 **8-bit Rec.709**。一旦混进达芬奇或 Final Cut Pro 的 Log 时间线，高光稍微一压就变成死灰，拉一下对比就出彩色断层。

**Cine-MLX** 直接利用 Apple 芯片的统一内存与 GPU，用开源神经网络在本地重建物理高光宽容度，转出带标准 NCLC 色彩标签的 **10-bit Apple Log / DaVinci Wide Gamut / 真 HDR10**——既能像原生 Log 素材一样顺畅进达芬奇调色，又能用硬件 HEVC Main10 把文件体积压到 ProRes 422 HQ 的 **约 1/30**。

---

## 核心特性

| 模块 | 能力与亮点 |
| :--- | :--- |
| **709 转 Log / HDR** | 原生 C++ MLX (`bfloat16`) 运行开源 **GMNet (ICLR 2025)**，内置「实拍 1015 nit」与「电影 800 nit」双权重。AI 语义识别画面中的真实光源与高光，预测物理 HDR Gain Map，经 Metal 边缘感知双边上采样与时域 EMA 防频闪，准确转出 **Apple Log / DWG / HDR10 PQ / HLG**，不提暗部噪点、不偏肤色；同时保留纯 Metal 极速算法档。 |
| **三大功能独立开关** | **转 Log / HDR**、**画质超分**、**流畅补帧** 全部独立开关。只想纯粹 709 转 Log 时关掉超分和补帧，保持原分辨率和原帧率高速直出。 |
| **AI 画质超分 (VSR)** | 同一 C++ MLX 加载器自动兼容 `SRVGGNetCompact`（通用 / 夜景降噪）与 `RRDBNet`（23 层精细修复 / 6 层动漫），支持 1080p / 2K / 4K / 6K，并提供纯 Metal 锐化档。 |
| **4 层光流补帧 (VFI)** | 内置 4 层金字塔双向 Lucas-Kanade 光流，支持 30 / 50 / 60 / 90 / 120 fps 及 1–240 fps 任意目标帧率，前后向遮挡融合并自动跳过硬切转场。 |
| **达芬奇风格交付面板** | 内置 5 套一键预设（`达芬奇精调` / `FCPX ProRes` / `紧凑 10-bit` / `HDR10 直出` / `SDR 通用`），支持 `.mov / .mp4`、HEVC 10-bit / ProRes 422 / LT / HQ / H.264、4:2:0 / 4:2:2、智能画质或限速码率（8–150 Mbps）、关键帧间隔及音频直通 / AAC 320k / 静音。 |
| **实时预览与资源可控** | 暂停或拖进度条直接调用本地 MLX + Metal 渲染对比帧，支持 `Z` 键 200% 放大、`W` 键双侧亮度波形、`Log 灰片 / 模拟还原` 秒切（GPU 缓存 `< 10ms` 刷新）；`M` 键打开资源监控，**关闭主窗口立即中止任务、清空显存并退出进程**。 |
| **静默检查与热更新** | 启动后台静默检测新版 Release，发现更新时支持一键下载、静默挂载并原子替换重启，也可随时点「稍后再说」或「跳过此版本」。 |

---

## 零拷贝架构

![Cine-MLX 零拷贝架构图](docs/assets/architecture.svg)

整套渲染管线运行在单个原生进程内，没有外部 FFmpeg 管道，也没有 Python 推理子进程：

1. **硬件解码零拷贝**：`AVAssetReader`（VideoToolbox）解码出 `IOSurface` 帧，通过 `CVMetalTextureCache` 直接绑定为 Metal 纹理写入统一内存 FP16 缓冲。
2. **光流补帧与 MLX 超分**：按需在 Metal 执行 4 层金字塔双向光流插帧；超分阶段按微批次交给 `libmlx.dylib` C++ 执行 `SRVGGNetCompact` 或 `RRDBNet`，输出通过 `newBufferWithBytesNoCopy` 零拷贝交回 Metal。
3. **GMNet (BF16) 高光重建 + 10-bit 直写**：MLX `bfloat16` 运行双分支 `GMNet` 预测物理 HDR Gain Map（视频导出叠加时域 EMA 并在硬切重置，消除频闪），随后在单次融合 Metal Pass 中完成边缘感知双边上采样、8-bit 去色带、公式 `HDR_linear = SDR_linear × 2^GainMap` 还原线性光、官方 Apple Log / DWG / PQ / HLG 编码、胶片颗粒与 10-bit TPDF 抖动，直接写入 `AVAssetWriter` 复用的 `IOSurface` 平面。
4. **独立音轨线程**：支持原片压缩音轨零重编码直通、重编码 AAC 320kbps 或静音，与视频并行封装。

---

## 工程取舍与 M1 Pro 实测数据

* **为什么 GMNet 用 `bfloat16` 而非 `float16`**：无 BN 的深层残差块在 `float16` 下会超出 65504 溢出成 `NaN`。切换 Apple Silicon MLX 原生 `bfloat16`（与 FP32 同指数范围）后，与 FP32 的 Gain Map 平均误差仅 `0.00026`，显存直接减半。
* **为什么用 Gain Map 而不是直接像素生成**：Gain Map 与分辨率解耦，既保留原片 100% 锐度（不会产生 AI 涂抹塑料感），又能通过物理乘性关系还原真实线性光，一套权重同时输出精确的 Apple Log、DWG、HDR10 与 HLG。
* **硬件编码自动兼容**：M1–M3 芯片硬件 HEVC 仅支持 10-bit 4:2:0（M4 起支持 4:2:2）。引擎会在启动写入前自动探测硬件能力并安全回退，不崩溃；需要 10-bit 4:2:2 帧内母版时在交付面板选 ProRes 422 / HQ 即可。

### GMNet BF16 推理基准（Apple M1 Pro 32GB · 单帧 `mx.compile`）

| 档位 | 480p (`854×480`) | 1080p (`1920×1080`) | 4K (`3840×2160`) |
| :--- | :---: | :---: | :---: |
| **AI 极速 (`1/4` 尺度)** | **61.3 fps** · `72 MB` | **18.1 fps** · `258 MB` | **4.9 fps** · `948 MB` |
| **AI 精修 (`1/2` 尺度)** | **22.3 fps** · `209 MB` | **4.9 fps** · `948 MB` | **1.2 fps** · `1.7 GB` |

### 端到端全管线实测（`854×480@24fps` 8-bit Rec.709 → `1080p` 10-bit HEVC）

| 组合配置 | 输出规格 | 实测速度 | 峰值 MLX 显存 | 1 秒成片体积 |
| :--- | :---: | :---: | :---: | :---: |
| **纯 Metal + 4 层光流补帧** | 1080p 48fps HDR10 PQ | **53.55 fps** | `0 MB` | `0.80 MB` (`6.7 Mbps`) |
| **GMNet AI (1/4) 转 Apple Log** | 1080p 24fps Apple Log | **> 20 fps**（稳态） | `74 MB` | `0.68 MB` (`5.7 Mbps`) |
| **Real-ESRGAN-x4 (Batch 4) + Log** | 1080p 48fps Apple Log | **2.79 fps** | `1413 MB` | `0.89 MB` (`7.4 Mbps`) |

---

## 安装与使用

### 方式一：直接下载 DMG 安装包（推荐）

1. 点击页面顶部黑色下载按钮，或在 [Releases](https://github.com/tanzhijir-04/cine-mlx/releases) 下载最新 `Cine-Upscale-v0.3.0-macos-arm64.dmg`。
2. 打开 DMG，将 **`Cine-Upscale.app`** 拖进「应用程序 (Applications)」。安装包已自带 `libmlx.dylib`、`mlx.metallib`、Metal 着色器以及两套 **GMNet (BF16)** 权重，装完就能离线把 Rec.709 转成 Apple Log。
3. **首次打开防拦截说明**：本项目为个人免费开源软件，暂未购置苹果年费公证证书。如果首次双击提示“已损坏，无法打开”，直接双击 DMG 里的 **`首次打开若提示已损坏请点我.command`**，或在终端执行：
   ```bash
   xattr -cr /Applications/Cine-Upscale.app
   ```
4. 需要 AI 超分放大时，点右上角「模型管理」按需多线程下载 `Real-ESRGAN` 权重即可。

### 方式二：从源码编译（开发者）

需要 Apple Silicon Mac（macOS 14+）：

```bash
brew install mlx rust ffmpeg
git clone https://github.com/tanzhijir-04/cine-mlx.git
cd cine-mlx

# 可选：拉取并转换官方 GMNet 权重为 MLX BF16（约 10 秒，无需 PyTorch）
python3 scripts/fetch_gmnet_weights.py

# 打包自包含 .app 与 .dmg
./scripts/package_macos.sh 0.3.0
open Cine-Upscale.app
```

也可以直接使用命令行工具（CLI）：

```bash
# 8-bit Rec.709 -> 1080p 10-bit Apple Log（自动启用 GMNet BF16）
./target/release/cine-upscale enhance input.mp4 -o out_apple_log.mov \
  --scale 1080p --fps-mult 1 --vsr-backend mlx-fast --color-space apple-log --codec hevc-10bit --quality 72

# 480p 24fps -> 1080p 48fps 真 10-bit HDR10 PQ
./target/release/cine-upscale enhance input.mp4 -o out_hdr10.mov \
  --scale 1080p --fps-mult 2 --color-space hdr10-pq --codec hevc-10bit --quality 72
```

---

## 目录结构

```text
cine-mlx/
├── LICENSE                       # 非商业开源许可协议（禁代码二次商用）
├── apps/desktop/                 # Tauri v2 桌面端（独立模块、达芬奇交付、多线程下载、热更新）
├── crates/cine-cli/              # 原生零拷贝命令行工具
├── native/                       # 核心零拷贝引擎（Objective-C++20 + Metal + MLX C++）
│   ├── include/cine_native.h
│   ├── shaders/cine_kernels.metal
│   └── src/cine_native.mm
├── engine/                       # Python + MLX 实验性回退管线
├── docs/assets/                  # 架构图 SVG、界面截图与下载徽章
└── scripts/
    ├── fetch_gmnet_weights.py    # 拉取并转换官方 GMNet 权重为 MLX BF16 safetensors
    └── package_macos.sh          # 打包自包含 .app / .dmg（含修复脚本）/ CLI
```

---

## 开源协议与法律声明

> [!IMPORTANT]
> 本项目采用 **[非商业开源许可协议 (LICENSE)](LICENSE)**，代码开源供学习交流与个人免费使用，**严禁未经作者书面授权进行任何形式的二次商用**。

1. **禁止代码与安装包二次商用**：未经作者（[@tanzhijir-04](https://github.com/tanzhijir-04)）明确书面授权，严格禁止将本项目源代码、编译产物、DMG 安装包或其修改/衍生版本用于商业用途，包括但不限于付费转卖、网盘引流售卖整合包、去除署名二次分发或集成进商业收费软件/插件。
2. **用户输出成片的版权归属**：本软件 100% 本地离线运行，不收集也不上传任何素材。**你使用本软件处理并导出的视频素材与成片，版权完全归你本人所有**，本软件不对其主张任何权利。
3. **第三方开源模型与组件声明**：本项目集成或支持按需下载的第三方开源模型权重与依赖库归其各自原作者所有，并受其原始开源/非商业研究协议约束（如原协议条款比本项目更严格，请同时遵守原仓库协议）：
   - **[GMNet (ICLR 2025)](https://github.com/qtlark/GMNet)** — 双分支 HDR Gain Map 神经逆色调映射
   - **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** & **[mlx-community](https://huggingface.co/mlx-community)** — 超分网络架构与 MLX 转换权重
   - **[Apple MLX](https://github.com/ml-explore/mlx)** & **[Tauri v2](https://v2.tauri.app/)**
4. **商标声明**：`Apple`、`Apple Silicon`、`Apple Log`、`ProRes`、`macOS`、`Final Cut Pro` 为 Apple Inc. 的注册商标；`DaVinci Resolve`、`DaVinci Wide Gamut` 为 Blackmagic Design Pty. Ltd. 的商标。本项目为独立开源工具，与上述公司无任何官方隶属、合作或背书关系。
5. **免责声明**：本软件按「现状（AS IS）」免费提供，不附带任何明示或暗示的担保。在处理重要或不可替代的视频素材前，请务必保留原始文件备份。
