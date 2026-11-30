# ATTRIBUTIONS / 版权与来源声明

Yuke（语键）的运行时依赖与部分素材来自第三方项目及公开语料。
本文件按类别声明来源与许可状态；**加粗【】内为需要注意的许可条款**。

> This file attributes the third-party material and open-source
> dependencies used by Yuke. Items marked 【】 are license notes.

---

## 1. 识别模型 / Recognition model

- 编码器（`assets/model/encoder-v2*.onnx`，标准版与抗噪版）：**本项目基于下述基座模型微调**，
  与源码一起在本仓库分发。
- 基座模型（Base model）：[ModelScope `pkufool/icefall-kws-zipformer-zh-en-3M-2025-12-20`](https://modelscope.cn/models/pkufool/icefall-kws-zipformer-zh-en-3M-2025-12-20)
  （icefall / sherpa-onnx 生态的 zipformer 关键词 spotting 模型，Apache-2.0）。
  再分发时保留本节归属。
- The encoders (`assets/model/encoder-v2*.onnx`, standard and noise-robust variants)
  are fine-tuned from the Apache-2.0 icefall/sherpa-onnx zipformer KWS model above
  and are distributed with this repository. Keep this attribution when redistributing.

## 2. 数据来源 / Data sources

- 部分微调数据源自 **WenetSpeech**（CC BY 4.0）。
- Part of the fine-tuning data is derived from **WenetSpeech** (CC BY 4.0).

## 3. 触发否决层模型 / Veto-layer models（Silero 随仓库分发；CN-Celeb 可选）

- **Silero VAD**（`assets/silero_vad.onnx`）：人声活动检测模型，用于拦截非人声
  （键盘声、呼吸声等）误触发。随仓库分发，打包装入 yuke.pak。
  来源：[snakers4/silero-vad](https://github.com/snakers4/silero-vad)，许可 MIT。
  Silero VAD (`assets/silero_vad.onnx`): voice activity detection used to reject
  non-speech triggers. Bundled with this repository. Source: snakers4/silero-vad, MIT licensed.

- **wespeaker CN-Celeb ResNet34**（`assets/sv_cnceleb_resnet34.onnx`）：说话人嵌入
  模型，用于"声纹门"（实验功能，默认关闭——触发候选窗与本机注册质心比对，音频不出本机）。
  可选，不随仓库分发；缺失时该功能自动停用。
  来源：[wenet-e2e/wespeaker](https://github.com/wenet-e2e/wespeaker)（Apache-2.0）
  发布的 CN-Celeb 预训练权重。
  **【训练数据 CN-Celeb 官方条款限非商业的教育/科研/技术开发用途；本项目为免费
  分发的无障碍工具、非商业使用，模型仅在本机推理。如将本软件用于商业用途，
  请自行复核该数据许可。】**
  wespeaker CN-Celeb ResNet34 (`assets/sv_cnceleb_resnet34.onnx`): speaker
  embedding model for the voice-print gate (experimental, off by default —
  comparison against the on-device enrolled centroid; audio never leaves the
  machine). Source: pretrained weights published by wenet-e2e/wespeaker
  (Apache-2.0). 【The CN-Celeb training data terms are non-commercial
  (education/research/development); this project is a free accessibility tool
  with non-commercial use, inference on-device only. Re-verify the data license
  if you use this software commercially.】

## 4. 运行时依赖 / Runtime dependencies

运行时依赖均为宽松许可（MIT / Apache-2.0 / BSD-3-Clause / Zlib）；随包分发的
onnxruntime DLL 为微软 MIT 许可。完整依赖树（含传递依赖）见 `Cargo.lock`，
各依赖的许可全文随上游项目分发，源码可经 `cargo vendor` 或 crates.io 获取。

Every runtime dependency is permissively licensed (MIT / Apache-2.0 /
BSD-3-Clause / Zlib); the bundled onnxruntime DLL is Microsoft MIT. The
complete dependency tree is recorded in `Cargo.lock`, license texts ship with
each upstream project, and the sources are available via `cargo vendor` or
crates.io.

## 5. 按键浮窗 / Key HUD

- 分层窗口呈现与键帽绘制参考/改编自 **keycast-rs**（MIT，
  Copyright (c) 2026 yef）：<https://github.com/yefersoncm/keycast-rs>。
  本项目只取窗口呈现与光栅化思路，不含其全局键盘钩子、托盘、设置页或遥测。
  许可全文：`assets/licenses/keycast-rs.txt`（分发包内为 `licenses/keycast-rs.txt`）。
  The layered-window presentation and keycap drawing are adapted from
  keycast-rs (MIT, Copyright (c) 2026 yef). Only the window/renderer pieces are
  used; its global keyboard hook, tray, settings UI and telemetry are not.
  Full license: `assets/licenses/keycast-rs.txt` (shipped as `licenses/keycast-rs.txt`).
- 浮窗字体 **Inter Medium**（SIL Open Font License 1.1，
  Copyright (c) 2016 The Inter Project Authors）：`assets/fonts/Inter-Medium.ttf`，
  完整许可见 `assets/fonts/OFL.txt`（分发包内为 `licenses/Inter-OFL.txt`）。
  The HUD bundles Inter Medium under the SIL Open Font License 1.1; the full
  license text is in `assets/fonts/OFL.txt` (shipped as `licenses/Inter-OFL.txt`).

## 6. 本项目许可 / This project's license

Yuke 本体以 MIT 许可开源，见 `Cargo.toml` 的 `license = "MIT"`。
Yuke itself is open-sourced under the MIT license (see `license = "MIT"` in `Cargo.toml`).
