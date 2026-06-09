/*
 * GPUPixel
 *
 * Created by PixPark on 2021/6/24.
 * Copyright © 2021 PixPark. All rights reserved.
 */

#pragma once

#include <cstdint>
#include <vector>
#include "gpupixel/filter/filter.h"
#include "gpupixel/gpupixel_define.h"

namespace gpupixel {
class SourceImage;

class GPUPIXEL_API BeautyFaceUnitFilter : public Filter {
 public:
  static std::shared_ptr<BeautyFaceUnitFilter> Create();
  ~BeautyFaceUnitFilter();
  bool Init();
  bool DoRender(bool updateSinks = true) override;

  void SetSharpen(float sharpen);
  void SetBlurAlpha(float blurAlpha);
  void SetWhite(float white);
  void SetFaceLandmarks(std::vector<float> landmarks);
  void SetSkinMask(const uint8_t* mask, int width, int height);
  void ClearSkinMask();

 protected:
  BeautyFaceUnitFilter();

  std::shared_ptr<SourceImage> gray_image_;
  std::shared_ptr<SourceImage> original_image_;
  std::shared_ptr<SourceImage> skin_image_;
  std::shared_ptr<SourceImage> custom_image_;
  std::shared_ptr<SourceImage> skin_mask_image_;

 private:
  bool HasLookupTextures() const;
  float GetSkinMaskAvailability() const;
  void UpdateFaceMaskBounds();
  static constexpr int kFaceLandmarkPointCount = 106;
  static constexpr int kMaxTrackedFaces = 4;

  float sharpen_factor_ = 0.0;
  float blur_alpha_ = 0.0;
  float white_balance_ = 0.0;
  std::vector<float> face_landmarks_;
  bool has_face_ = false;
  int tracked_face_count_ = 0;
  std::vector<float> face_centers_;
  std::vector<float> face_radii_;
  std::vector<unsigned char> skin_mask_rgba_bytes_;
};

}  // namespace gpupixel
