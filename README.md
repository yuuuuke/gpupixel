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

在此基础之上，本项目新增了 **三种皮肤分割方案**，用于驱动美颜滤镜的皮肤遮罩（Skin Mask），实现精准的人脸皮肤检测与美颜处理。

---

## 🧠 新增皮肤分割模型

### 1️⃣ abd-skin-segmentation (U-Net)

- **来源**: [MRE-Lab-UMD/abd-skin-segmentation](https://github.com/MRE-Lab-UMD/abd-skin-segmentation)
- **架构**: U-Net (4层 encoder-decoder)
- **输入**: 128×128×3 RGB, 归一化至 [0,1]
- **输出**: 128×128×1 sigmoid (皮肤概率)
- **模型大小**: 3.7MB (FP16 量化)
- **格式**: TFLite (`unet_skin_128x128_fp16.tflite`)
- **用途**: 通用皮肤分割

### 2️⃣ MediaPipe Selfie Multiclass (面部皮肤分割)

- **来源**: Google MediaPipe
- **架构**: MobileNetV3-like 多类分割
- **输入**: 256×256×3 RGB
- **输出**: 256×256×6 类别 (channel 3 = **面部皮肤**)
- **模型大小**: 7.8MB (FP16)
- **格式**: TFLite (`selfie_multiclass_256x256_fp16.tflite`)
- **用途**: 精准面部皮肤分割，可区分 face-skin / body-skin / hair / clothes

### 3️⃣ Qualcomm SINet (超轻量人像分割)

- **来源**: [Qualcomm SINet on HuggingFace](https://huggingface.co/qualcomm/SINet)
- **架构**: SINet (超轻量, 91.9K 参数)
- **输入**: 224×224×3 RGB
- **输出**: 224×224×1 sigmoid (前景/人像概率)
- **模型大小**: **415KB** 🔥
- **格式**: TFLite (`sinet_224x224.tflite`)
- **推理速度**: ~1-5ms CPU (Snapdragon 8 Gen 2)
- **用途**: 结合人脸检测框 → 快速人像分割 → 美颜遮罩

---

## ⚡ 性能对比

| 模型 | 大小 | CPU 推理 | 精度 | 遮挡鲁棒 | GPU Delegate |
|------|:----:|:--------:|:----:|:--------:|:------------:|
| abd-skin-segmentation (U-Net) | 3.7MB | ~10ms | 腹部数据 | ❌ | 不需要 |
| MediaPipe Selfie | 7.8MB | ~250ms ⚠️ | ✅ 精确 | ✅ | 可选 |
| **SINet (推荐)** | **415KB** | **~2-5ms** ✅ | ✅ 面部 | ✅ | **不需要** |

---

## 🏗 技术方案

三种模型共享同一套 Android 集成架构：

```
Camera2 帧
    ↓
YUV_420_888 → RGBA
    ↓
旋转校正 + 人脸检测 (~10ms)
    ↓
├── UNetSkinSegmenter     (abd-skin-segmentation, 128×128)
├── MediaPipeSkinSegmenter (MediaPipe Selfie, 256×256)
└── FastSkinSegmenter     (SINet + face crop, 224×224)
    ↓
皮肤 mask → beauty_face_filter.SetSkinMask()
    ↓
GPU Shader → 磨皮 + 美白 + 瘦脸
```

关键类文件：

| 文件 | 功能 |
|------|------|
| [UNetSkinSegmenter.java](demo/android/app/src/main/java/com/pixpark/GPUPixelApp/UNetSkinSegmenter.java) | U-Net 推理，含形态学后处理（腐蚀+膨胀） |
| [MediaPipeSkinSegmenter.java](demo/android/app/src/main/java/com/pixpark/GPUPixelApp/MediaPipeSkinSegmenter.java) | MediaPipe 6类分割，只提取 face-skin 通道 |
| [FastSkinSegmenter.java](demo/android/app/src/main/java/com/pixpark/GPUPixelApp/FastSkinSegmenter.java) | SINet + 人脸检测框裁剪 → 快速人像分割 |
| [convert_unet_to_tflite.py](tools/convert_unet_to_tflite.py) | U-Net H5 → TFLite 转换脚本 |

---

## 🛠 技术栈

- **核心库**: [GPUPixel](https://github.com/pixpark/gpupixel) — C++11 + OpenGL/ES 美颜引擎
- **推理框架**: [TensorFlow Lite](https://www.tensorflow.org/lite) (Android)
- **模型转换**: TensorFlow 2.x Keras → TFLite
- **面部检测**: MarsFaceLandmarker (GPUPixel 内置, 106点 landmarks)
- **可选加速**: NNAPI Delegate (自动回退 CPU XNNPack)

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
- [Qualcomm SINet](https://huggingface.co/qualcomm/SINet)
- [Qualcomm MediaPipe Selfie](https://huggingface.co/qualcomm/MediaPipe-Selfie-Segmentation)
