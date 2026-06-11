<h1 align="center">
  GPUPixel — 皮肤分割增强版
</h1>

<p align="center">
  <em>基于 <a href="https://github.com/pixpark/gpupixel">pixpark/gpupixel</a> 的增强分支，专注移动端实时皮肤分割</em>
</p>

<p align="center">
  <a href="https://github.com/yuuuuke/gpupixel/stargazers"><img alt="Stars" src="https://img.shields.io/github/stars/yuuuuke/gpupixel?style=social"/></a>
  <a href="https://github.com/yuuuuke/gpupixel/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/pixpark/gpupixel"/></a>
</p>

---

## 📋 项目说明

本项目源自 [pixpark/gpupixel](https://github.com/pixpark/gpupixel) —— 一个高性能、跨平台的图像视频滤镜库，支持 OpenGL/ES 硬件加速，提供美颜滤镜，兼容 iOS、Android、Mac、Windows、Linux。

在此基础之上，本项目新增了 **皮肤分割模型** 用于驱动美颜滤镜的皮肤遮罩（Skin Mask），实现面部皮肤的精准检测与美颜处理。

---

## 🧠 新增皮肤分割模型

### 1️⃣ abd-skin-segmentation (U-Net) — ✅ 已集成

- **来源**: [MRE-Lab-UMD/abd-skin-segmentation](https://github.com/MRE-Lab-UMD/abd-skin-segmentation)
- **架构**: U-Net (4层 encoder-decoder)
- **输入**: 128×128×3 RGB, 归一化至 [0,1]
- **输出**: 128×128×1 sigmoid (皮肤概率)
- **模型大小**: 3.7MB (FP16) / 7.4MB (FP32)
- **格式**: TFLite (`unet_skin_128x128_fp16.tflite` / `unet_skin_128x128.tflite`)
- **推理速度**: 最快，128×128 小输入，CPU 实时推理，实测可在视频录制场景下使用
- **集成**: `UNetSkinSegmenter.java` 已完整接入 `MainActivity` 管线，含可调阈值 + 形态学后处理（腐蚀去噪、膨胀补洞）
- **说明**: 原始模型基于腹部皮肤数据训练。128×128 的低分辨率输入使其在移动端 CPU 上速度最优。

### 2️⃣ MediaPipe Selfie Multiclass (Qualcomm 优化版) — ✅ 已接入

- **来源**: 
  - Google MediaPipe 原版
  - [Qualcomm 优化版 (HuggingFace)](https://huggingface.co/qualcomm/MediaPipe-Selfie-Segmentation)
- **架构**: MobileNetV3-like 多类分割
- **输入**: 256×256×3 RGB
- **输出**: 256×256×6 类别 (channel 3 = **面部皮肤**)
- **模型大小**: 7.8MB (FP16)
- **格式**: TFLite (`selfie_multiclass_256x256_fp16.tflite`)
- **推理速度**: 略慢于 UNet（256×256 输入较大），但精度更高
- **集成**: `MediaPipeSkinSegmenter.java` 已接入 `MainActivity` 管线，默认只提取 face-skin (channel 3)，可切换启用
- **说明**: Demo 中使用的是 Qualcomm 优化版 TFLite 模型，在移动端运行时速度优于原版 MediaPipe。

> **关于 Google 原版 MediaPipe：**
> 体积过大，推理速度基本在 250ms 左右，官方未提供 GPU 加速方案，且无法切换到 FP16 模型，不适合移动端视频录制场景。本项目使用的 Qualcomm 优化版在移动端运行效率有明显提升。

### 3️⃣ ~~Qualcomm SINet~~ — ❌ 已弃用

此前尝试引入 SINet（人像分割模型）做面部裁剪后分割的方案被证明不适用——SINet 是二分类人像分割，无法提供皮肤级别的遮罩，且模型未曾成功下载部署。

---

## ⚡ 性能对比

| 模型 | 大小 | 输入 | CPU 推理 | 管线状态 |
|------|:----:|:----:|:--------:|:--------:|
| **U-Net (abd-skin)** | 3.7MB FP16 | 128×128 | ✅ 最快 | **已接入 MainActivity** |
| **MediaPipe Selfie (高通优化)** | 7.8MB FP16 | 256×256 | 略慢于 UNet | **已接入 MainActivity** |

---

## 🏗 技术方案

```
Camera2 帧
    ↓
YUV_420_888 → RGBA (GPU 旋转)
    ↓
├── 人脸检测 (~10ms, 106点 landmarks)
│
├── UNetSkinSegmenter (128×128 TFLite 推理，默认启用)
│   │   ↓
│   │   阈值 0.3 → 形态学腐蚀+膨胀 → 皮肤 mask
│   │
├── MediaPipeSkinSegmenter (256×256 TFLite 推理，可切换)
│   │   ↓
│   │   Softmax 6类 → 提取 face-skin channel 3 → 皮肤 mask
│   │
└── beauty_face_filter.SetSkinMask(mask)
        ↓
    GPU Shader → 磨皮 + 美白 + 瘦脸
```

关键类文件：

| 文件 | 功能 |
|------|------|
| [UNetSkinSegmenter.java](demo/android/app/src/main/java/com/pixpark/GPUPixelApp/UNetSkinSegmenter.java) | ✅ U-Net TFLite 推理，含阈值调整 + 腐蚀/膨胀后处理，**已接入 MainActivity** |
| [MediaPipeSkinSegmenter.java](demo/android/app/src/main/java/com/pixpark/GPUPixelApp/MediaPipeSkinSegmenter.java) | 📁 MediaPipe 6类分割代码，只提取 face-skin channel 3，**未接入管线** |
| [convert_unet_to_tflite.py](tools/convert_unet_to_tflite.py) | U-Net H5 → TFLite 转换脚本（含架构重建+权重迁移） |

---

## 🛠 技术栈

- **核心库**: [GPUPixel](https://github.com/pixpark/gpupixel) — C++11 + OpenGL/ES 美颜引擎
- **推理框架**: [TensorFlow Lite](https://www.tensorflow.org/lite) (Android `Interpreter` API)
- **模型转换**: TensorFlow 2.x Keras → SavedModel → TFLite (FP16/FP32)
- **面部检测**: MarsFaceLandmarker (GPUPixel 内置, 106点 landmarks)

---

## 📦 构建

```bash
# Android
cd demo/android/
./gradlew assembleDebug
```

TFLite 依赖已添加至 `build.gradle`:

```gradle
implementation 'org.tensorflow:tensorflow-lite:2.11.0'
implementation 'org.tensorflow:tensorflow-lite-api:2.11.0'
```

---

## 📄 License

本项目基于 [Apache-2.0 License](https://github.com/pixpark/gpupixel?tab=Apache-2.0-1-ov-file)（继承自上游 [pixpark/gpupixel](https://github.com/pixpark/gpupixel)）。

---

## 🔗 相关链接

- [GPUPixel 原项目](https://github.com/pixpark/gpupixel)
- [abd-skin-segmentation](https://github.com/MRE-Lab-UMD/abd-skin-segmentation)
- [MediaPipe Selfie Segmentation](https://mediapipe.page.link/multiclass-mc)
