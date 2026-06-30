---
title: Beauty Effects
editLink: true
description: This article introduces how to use beauty effects filters in GPUPixel library.
---

# Beauty Effects

## Advanced Filter Chain Example

For more complex effects, you can create multiple filters and chain them together:

```cpp
   // Create source
   gpuPixelRawInput = SourceRawData::Create();
   
   // Create sink
   target_raw_output_ = SinkRawData::Create();
   
   // Create filters
   beauty_face_filter_ = BeautyFaceFilter::Create();
   
   // Link the filter chain
   gpuPixelRawInput->AddSink(beauty_face_filter_)
                  ->AddSink(target_raw_output_);
```

Before processing each frame, pass facial landmarks to the beauty filter if you have an external face detector (106-point format):

```cpp
   // Obtain landmarks from an external face detector (106 points, normalized 0-1)
   std::vector<float> landmarks = ...;  // 212 floats (x0,y0,x1,y1,...,x105,y105)

   if (!landmarks.empty()) {
      beauty_face_filter_->SetFaceLandmarks(landmarks);
   }

   // Then run the filter pipeline
   gpuPixelRawInput->ProcessData(buffer, width, height, stride,
                                GPUPIXEL_FRAME_TYPE_RGBA);
```

## Adjusting Filter Parameters

Each filter has specific parameters that can be adjusted:

### Beauty Face Filter

```cpp
// Set smoothing level (0.0-1.0)
beauty_face_filter_->SetBlurAlpha(value/10);

// Set whitening level (0.0-1.0)
beauty_face_filter_->SetWhite(value/20);
```

### Beauty Face Filter (only)

The `BeautyFaceFilter` provides face-aware smoothing and whitening. It requires facial landmarks from an external detector to work optimally. If landmarks are not set, it will fall back to a skin-color heuristic or use an external skin mask if provided via `SetSkinMask()`.