/*
 * GPUPixel
 *
 * Created by PixPark on 2021/6/24.
 * Copyright © 2021 PixPark. All rights reserved.
 */

#include "gpupixel/filter/beauty_face_filter.h"
#include "core/gpupixel_context.h"
namespace gpupixel {

BeautyFaceFilter::BeautyFaceFilter() {}

BeautyFaceFilter::~BeautyFaceFilter() {}

std::shared_ptr<BeautyFaceFilter> BeautyFaceFilter::Create() {
  auto ret = std::shared_ptr<BeautyFaceFilter>(new BeautyFaceFilter());
  gpupixel::GPUPixelContext::GetInstance()->SyncRunWithContext([&] {
    if (ret && !ret->Init()) {
      ret.reset();
    }
  });
  return ret;
}

bool BeautyFaceFilter::Init() {
  if (!FilterGroup::Init()) {
    return false;
  }

  box_blur_filter_ = BoxBlurFilter::Create();
  if (!box_blur_filter_) {
    return false;
  }
  AddFilter(box_blur_filter_);

  box_high_pass_filter_ = BoxHighPassFilter::Create();
  if (!box_high_pass_filter_) {
    return false;
  }
  AddFilter(box_high_pass_filter_);

  beauty_face_filter_ = BeautyFaceUnitFilter::Create();
  if (!beauty_face_filter_) {
    return false;
  }
  AddFilter(beauty_face_filter_);

  box_blur_filter_->AddSink(beauty_face_filter_, 1);
  box_high_pass_filter_->AddSink(beauty_face_filter_, 2);

  SetTerminalFilter(beauty_face_filter_);

  box_blur_filter_->SetTexelSpacingMultiplier(4);
  SetRadius(4);

  RegisterProperty("whiteness", 0,
                   "The whiteness of filter with range between -1 and 1.",
                   [this](float& val) { SetWhite(val); });

  RegisterProperty("skin_smoothing", 0,
                   "The smoothing of filter with range between -1 and 1.",
                   [this](float& val) { SetBlurAlpha(val); });

  std::vector<float> defaut;
  RegisterProperty("face_landmark", defaut,
                   "The detected face landmarks normalized to [0, 1].",
                   [this](std::vector<float> val) { SetFaceLandmarks(val); });
  return true;
}

void BeautyFaceFilter::SetInputFramebuffer(
    std::shared_ptr<GPUPixelFramebuffer> framebuffer,
    RotationMode rotation_mode /* = NoRotation*/,
    int texIdx /* = 0*/) {
  for (auto& filter : filters_) {
    filter->SetInputFramebuffer(framebuffer, rotation_mode, texIdx);
  }
}

void BeautyFaceFilter::SetHighPassDelta(float highPassDelta) {
  box_high_pass_filter_->SetDelta(highPassDelta);
}

void BeautyFaceFilter::SetSharpen(float sharpen) {
  beauty_face_filter_->SetSharpen(sharpen);
}

void BeautyFaceFilter::SetBlurAlpha(float blurAlpha) {
  beauty_face_filter_->SetBlurAlpha(blurAlpha);
}

void BeautyFaceFilter::SetWhite(float white) {
  beauty_face_filter_->SetWhite(white);
}

void BeautyFaceFilter::SetFaceLandmarks(std::vector<float> landmarks) {
  beauty_face_filter_->SetFaceLandmarks(std::move(landmarks));
}

void BeautyFaceFilter::SetSkinMask(const uint8_t* mask, int width, int height) {
  beauty_face_filter_->SetSkinMask(mask, width, height);
}

void BeautyFaceFilter::ClearSkinMask() {
  beauty_face_filter_->ClearSkinMask();
}

void BeautyFaceFilter::SetRadius(float radius) {
  box_blur_filter_->SetRadius(radius);
  box_high_pass_filter_->SetRadius(radius);
}
}  // namespace gpupixel
