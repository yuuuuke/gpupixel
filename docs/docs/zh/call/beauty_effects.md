---
title: 美颜特效
editLink: true
description: 本文介绍如何在 GPUPixel 库中使用美颜特效滤镜。
---

# 美颜特效

## 高级滤镜链示例

对于更复杂的效果，你可以创建多个滤镜并将它们链接在一起：

```cpp
   // 创建源
   gpuPixelRawInput = SourceRawData::Create();

   // 创建目标
   target_raw_output_ = SinkRawData::Create();

   // 创建滤镜
   beauty_face_filter_ = BeautyFaceFilter::Create();

   // 链接滤镜链
   gpuPixelRawInput->AddSink(beauty_face_filter_)
                  ->AddSink(target_raw_output_);
```

在每帧处理前，如有需要可将人脸关键点传给美颜滤镜（需要外部人脸检测器，106 点格式）：

```cpp
   // 从外部人脸检测器获取关键点（106 点，归一化 0-1）
   std::vector<float> landmarks = ...;  // 212 个浮点数 (x0,y0,x1,y1,...,x105,y105)

   if (!landmarks.empty()) {
      beauty_face_filter_->SetFaceLandmarks(landmarks);
   }

   // 再执行滤镜链
   gpuPixelRawInput->ProcessData(buffer, width, height, stride,
                                GPUPIXEL_FRAME_TYPE_RGBA);
```

## 调整滤镜参数

每个滤镜都有可以调整的特定参数：

### 美颜滤镜

```cpp
// 设置磨皮程度 (0.0-1.0)
beauty_face_filter_->SetBlurAlpha(value/10);

// 设置美白程度 (0.0-1.0)
beauty_face_filter_->SetWhite(value/20);
```

### 美颜滤镜（仅）

`BeautyFaceFilter` 提供面部感知的磨皮和美白功能。需要从外部检测器传入人脸关键点以获得最佳效果。如未设置关键点，会退化到皮肤颜色启发式或使用 `SetSkinMask()` 提供的皮肤遮罩。