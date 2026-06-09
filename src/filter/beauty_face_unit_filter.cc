/*
 * GPUPixel
 *
 * Created by PixPark on 2021/6/24.
 * Copyright © 2021 PixPark. All rights reserved.
 */

#include "gpupixel/filter/beauty_face_unit_filter.h"
#include <algorithm>
#include "core/gpupixel_context.h"
#include "gpupixel/source/source_image.h"
#include "utils/logging.h"
#include "utils/util.h"

namespace gpupixel {
const std::string kGPUImageBaseBeautyFaceVertexShaderString = R"(
    attribute vec3 position; attribute vec2 inputTextureCoordinate;

    varying vec2 textureCoordinate;
    varying vec4 textureShift_1;
    varying vec4 textureShift_2;
    varying vec4 textureShift_3;
    varying vec4 textureShift_4;

    uniform float widthOffset;
    uniform float heightOffset;
    void main(void) {
      gl_Position = vec4(position, 1.0);
      textureCoordinate = inputTextureCoordinate;
      textureShift_1 = vec4(inputTextureCoordinate + vec2(-widthOffset, 0.0),
                            inputTextureCoordinate + vec2(widthOffset, 0.0));
      textureShift_2 = vec4(inputTextureCoordinate + vec2(0.0, -heightOffset),
                            inputTextureCoordinate + vec2(0.0, heightOffset));
      textureShift_3 =
          vec4(inputTextureCoordinate + vec2(widthOffset, heightOffset),
               inputTextureCoordinate + vec2(-widthOffset, -heightOffset));
      textureShift_4 =
          vec4(inputTextureCoordinate + vec2(-widthOffset, heightOffset),
               inputTextureCoordinate + vec2(widthOffset, -heightOffset));
    })";
#if defined(GPUPIXEL_GLES_SHADER)
const std::string kGPUImageBaseBeautyFaceFragmentShaderString = R"(
    precision highp float; 
    varying highp vec2 textureCoordinate;
    varying highp vec4 textureShift_1;
    varying highp vec4 textureShift_2;
    varying highp vec4 textureShift_3;
    varying highp vec4 textureShift_4;

    uniform sampler2D inputImageTexture;
    uniform sampler2D inputImageTexture2;
    uniform sampler2D inputImageTexture3;
    uniform sampler2D lookUpGray;
    uniform sampler2D lookUpOrigin;
    uniform sampler2D lookUpSkin;
    uniform sampler2D lookUpCustom;
    uniform sampler2D inputSkinMaskTexture;

    uniform highp float sharpen;
    uniform highp float blurAlpha;
    uniform highp float whiten;
    uniform highp float hasFace;
    uniform highp float hasSkinMask;
    uniform int faceCount;
    uniform float faceCenters[4 * 2];
    uniform float faceRadii[4 * 2];

    const float levelRangeInv = 1.02657;
    const float levelBlack = 0.0258820;
    const float alpha = 0.7;

    float ellipseFaceMask(vec2 uv, vec2 center, vec2 radius) {
      vec2 safeRadius = max(radius, vec2(0.001));
      vec2 delta = (uv - center) / safeRadius;
      float dist = dot(delta, delta);
      return 1.0 - smoothstep(0.55, 1.0, dist);
    }

    float faceMask(vec2 uv) {
      if (hasFace < 0.5) {
        return 0.0;
      }
      float mask = 0.0;
      for (int i = 0; i < 4; ++i) {
        if (i >= faceCount) {
          break;
        }
        vec2 center = vec2(faceCenters[i * 2], faceCenters[i * 2 + 1]);
        vec2 radius = vec2(faceRadii[i * 2], faceRadii[i * 2 + 1]);
        mask = max(mask, ellipseFaceMask(uv, center, radius));
      }
      return mask;
    }

    float sampledSkinMask(vec2 uv) {
      if (hasSkinMask < 0.5) {
        return -1.0;
      }
      return texture2D(inputSkinMaskTexture, uv).r;
    }

    // Refine mask using skin color heuristics to reduce ghosting
    float refineMaskWithColor(float mask, vec3 rgb) {
      if (mask <= 0.01) return 0.0;
      
      // Simple skin color detection in RGB space
      // Typical skin: R > G, R > B, R > 0.3
      float isSkin = 0.0;
      if (rgb.r > rgb.g && rgb.r > rgb.b && rgb.r > 0.25) {
        float rg_diff = rgb.r - rgb.g;
        if (rg_diff > 0.05 && rg_diff < 0.6) {
           isSkin = 1.0;
        }
      }
      
      // Smoothly blend the skin color heuristic with the neural mask
      return mask * mix(0.5, 1.0, isSkin);
    }

    void main() {
      vec4 iColor = texture2D(inputImageTexture, textureCoordinate);
      vec4 meanColor = texture2D(inputImageTexture2, textureCoordinate);
      vec4 varColor = texture2D(inputImageTexture3, textureCoordinate);
      float sampledMask = sampledSkinMask(textureCoordinate);
      float mask = sampledMask >= 0.0 ? sampledMask : faceMask(textureCoordinate);
      
      // Apply skin color refinement to the mask
      mask = refineMaskWithColor(mask, iColor.rgb);

      vec3 color = iColor.rgb;
      if (blurAlpha >= 0.0 && mask > 0.0) {
        float theta = 0.1;
        float p =
            clamp((min(iColor.r, meanColor.r - 0.1) - 0.2) * 4.0, 0.0, 1.0);
        float meanVar = (varColor.r + varColor.g + varColor.b) / 3.0;
        float kMin;
        highp vec3 resultColor;
        kMin = (1.0 - meanVar / (meanVar + theta)) * p * blurAlpha;
        kMin = clamp(kMin, 0.0, 1.0);
        resultColor = mix(iColor.rgb, meanColor.rgb, kMin);

        vec3 sum = 0.25 * iColor.rgb;
        sum += 0.125 * texture2D(inputImageTexture, textureShift_1.xy).rgb;
        sum += 0.125 * texture2D(inputImageTexture, textureShift_1.zw).rgb;
        sum += 0.125 * texture2D(inputImageTexture, textureShift_2.xy).rgb;
        sum += 0.125 * texture2D(inputImageTexture, textureShift_2.zw).rgb;
        sum += 0.0625 * texture2D(inputImageTexture, textureShift_3.xy).rgb;
        sum += 0.0625 * texture2D(inputImageTexture, textureShift_3.zw).rgb;
        sum += 0.0625 * texture2D(inputImageTexture, textureShift_4.xy).rgb;
        sum += 0.0625 * texture2D(inputImageTexture, textureShift_4.zw).rgb;

        vec3 hPass = iColor.rgb - sum;
        vec3 beautyColor = resultColor + sharpen * hPass * 2.0;
        color = mix(iColor.rgb, beautyColor, mask);
      }

      if (whiten > 0.0 && mask > 0.0) {
        vec3 originalColor = color;
        vec3 colorEPM = color;
        color =
            clamp((colorEPM - vec3(levelBlack)) * levelRangeInv, 0.0, 1.0);
        vec3 texel = vec3(texture2D(lookUpGray, vec2(color.r, 0.5)).r,
                          texture2D(lookUpGray, vec2(color.g, 0.5)).g,
                          texture2D(lookUpGray, vec2(color.b, 0.5)).b);
        texel = mix(color, texel, 0.5);
        texel = mix(colorEPM, texel, alpha);

        texel = clamp(texel, 0., 1.);
        float blueColor = texel.b * 15.0;
        vec2 quad1;
        quad1.y = floor(floor(blueColor) * 0.25);
        quad1.x = floor(blueColor) - (quad1.y * 4.0);
        vec2 quad2;
        quad2.y = floor(ceil(blueColor) * 0.25);
        quad2.x = ceil(blueColor) - (quad2.y * 4.0);
        vec2 texPos2 = texel.rg * 0.234375 + 0.0078125;
        vec2 texPos1 = quad1 * 0.25 + texPos2;
        texPos2 = quad2 * 0.25 + texPos2;
        vec3 newColor1Origin = texture2D(lookUpOrigin, texPos1).rgb;
        vec3 newColor2Origin = texture2D(lookUpOrigin, texPos2).rgb;
        vec3 colorOrigin =
            mix(newColor1Origin, newColor2Origin, fract(blueColor));
        texel = mix(colorOrigin, color, alpha);

        texel = clamp(texel, 0., 1.);
        blueColor = texel.b * 15.0;
        quad1.y = floor(floor(blueColor) * 0.25);
        quad1.x = floor(blueColor) - (quad1.y * 4.0);
        quad2.y = floor(ceil(blueColor) * 0.25);
        quad2.x = ceil(blueColor) - (quad2.y * 4.0);
        texPos2 = texel.rg * 0.234375 + 0.0078125;
        texPos1 = quad1 * 0.25 + texPos2;
        texPos2 = quad2 * 0.25 + texPos2;
        vec3 newColor1 = texture2D(lookUpSkin, texPos1).rgb;
        vec3 newColor2 = texture2D(lookUpSkin, texPos2).rgb;
        color = mix(newColor1.rgb, newColor2.rgb, fract(blueColor));
        color = clamp(color, 0., 1.);

        highp float blueColor_custom = color.b * 63.0;
        highp vec2 quad1_custom;
        quad1_custom.y = floor(floor(blueColor_custom) / 8.0);
        quad1_custom.x = floor(blueColor_custom) - (quad1_custom.y * 8.0);
        highp vec2 quad2_custom;
        quad2_custom.y = floor(ceil(blueColor_custom) / 8.0);
        quad2_custom.x = ceil(blueColor_custom) - (quad2_custom.y * 8.0);
        highp vec2 texPos1_custom;
        texPos1_custom.x = (quad1_custom.x * 1.0 / 8.0) + 0.5 / 512.0 +
                           ((1.0 / 8.0 - 1.0 / 512.0) * color.r);
        texPos1_custom.y = (quad1_custom.y * 1.0 / 8.0) + 0.5 / 512.0 +
                           ((1.0 / 8.0 - 1.0 / 512.0) * color.g);
        highp vec2 texPos2_custom;
        texPos2_custom.x = (quad2_custom.x * 1.0 / 8.0) + 0.5 / 512.0 +
                           ((1.0 / 8.0 - 1.0 / 512.0) * color.r);
        texPos2_custom.y = (quad2_custom.y * 1.0 / 8.0) + 0.5 / 512.0 +
                           ((1.0 / 8.0 - 1.0 / 512.0) * color.g);
        newColor1 = texture2D(lookUpCustom, texPos1_custom).rgb;
        newColor2 = texture2D(lookUpCustom, texPos2_custom).rgb;
        vec3 color_custom =
            mix(newColor1, newColor2, fract(blueColor_custom));
        vec3 whitenedColor = mix(color, color_custom, whiten);
        color = mix(originalColor, whitenedColor, mask);
      }

      gl_FragColor = vec4(color, iColor.a);
    })";
#elif defined(GPUPIXEL_GL_SHADER)
const std::string kGPUImageBaseBeautyFaceFragmentShaderString = R"(
    float; varying vec2 textureCoordinate; varying vec4 textureShift_1;
    varying vec4 textureShift_2;
    varying vec4 textureShift_3;
    varying vec4 textureShift_4;

    uniform sampler2D inputImageTexture;
    uniform sampler2D inputImageTexture2;
    uniform sampler2D inputImageTexture3;
    uniform sampler2D lookUpGray;
    uniform sampler2D lookUpOrigin;
    uniform sampler2D lookUpSkin;
    uniform sampler2D lookUpCustom;
    uniform sampler2D inputSkinMaskTexture;

    uniform float sharpen;
    uniform float blurAlpha;
    uniform float whiten;
    uniform float hasFace;
    uniform float hasSkinMask;
    uniform int faceCount;
    uniform float faceCenters[4 * 2];
    uniform float faceRadii[4 * 2];

    const float levelRangeInv = 1.02657;
    const float levelBlack = 0.0258820;
    const float alpha = 0.7;

    float ellipseFaceMask(vec2 uv, vec2 center, vec2 radius) {
      vec2 safeRadius = max(radius, vec2(0.001));
      vec2 delta = (uv - center) / safeRadius;
      float dist = dot(delta, delta);
      return 1.0 - smoothstep(0.55, 1.0, dist);
    }

    float faceMask(vec2 uv) {
      if (hasFace < 0.5) {
        return 0.0;
      }
      float mask = 0.0;
      for (int i = 0; i < 4; ++i) {
        if (i >= faceCount) {
          break;
        }
        vec2 center = vec2(faceCenters[i * 2], faceCenters[i * 2 + 1]);
        vec2 radius = vec2(faceRadii[i * 2], faceRadii[i * 2 + 1]);
        mask = max(mask, ellipseFaceMask(uv, center, radius));
      }
      return mask;
    }

    float sampledSkinMask(vec2 uv) {
      if (hasSkinMask < 0.5) {
        return -1.0;
      }
      return texture2D(inputSkinMaskTexture, uv).r;
    }

    // Refine mask using skin color heuristics to reduce ghosting
    float refineMaskWithColor(float mask, vec3 rgb) {
      if (mask <= 0.01) return 0.0;
      
      // Simple skin color detection in RGB space
      float isSkin = 0.0;
      if (rgb.r > rgb.g && rgb.r > rgb.b && rgb.r > 0.25) {
        float rg_diff = rgb.r - rgb.g;
        if (rg_diff > 0.05 && rg_diff < 0.6) {
           isSkin = 1.0;
        }
      }
      return mask * mix(0.5, 1.0, isSkin);
    }

    void main() {
      vec4 iColor = texture2D(inputImageTexture, textureCoordinate);
      vec4 meanColor = texture2D(inputImageTexture2, textureCoordinate);
      vec4 varColor = texture2D(inputImageTexture3, textureCoordinate);
      float sampledMask = sampledSkinMask(textureCoordinate);
      float mask = sampledMask >= 0.0 ? sampledMask : faceMask(textureCoordinate);
      
      mask = refineMaskWithColor(mask, iColor.rgb);

      vec3 color = iColor.rgb;
      if (blurAlpha > 0.0 && mask > 0.0) {
        float theta = 0.1;
        float p =
            clamp((min(iColor.r, meanColor.r - 0.1) - 0.2) * 4.0, 0.0, 1.0);
        float meanVar = (varColor.r + varColor.g + varColor.b) / 3.0;
        float kMin;
        vec3 resultColor;
        kMin = (1.0 - meanVar / (meanVar + theta)) * p * blurAlpha;
        kMin = clamp(kMin, 0.0, 1.0);
        resultColor = mix(iColor.rgb, meanColor.rgb, kMin);

        vec3 sum = 0.25 * iColor.rgb;
        sum += 0.125 * texture2D(inputImageTexture, textureShift_1.xy).rgb;
        sum += 0.125 * texture2D(inputImageTexture, textureShift_1.zw).rgb;
        sum += 0.125 * texture2D(inputImageTexture, textureShift_2.xy).rgb;
        sum += 0.125 * texture2D(inputImageTexture, textureShift_2.zw).rgb;
        sum += 0.0625 * texture2D(inputImageTexture, textureShift_3.xy).rgb;
        sum += 0.0625 * texture2D(inputImageTexture, textureShift_3.zw).rgb;
        sum += 0.0625 * texture2D(inputImageTexture, textureShift_4.xy).rgb;
        sum += 0.0625 * texture2D(inputImageTexture, textureShift_4.zw).rgb;

        vec3 hPass = iColor.rgb - sum;
        vec3 beautyColor = resultColor + sharpen * hPass * 2.0;
        color = mix(iColor.rgb, beautyColor, mask);
      }

      // whiten
      if (whiten > 0.0 && mask > 0.0) {
        vec3 originalColor = color;
        vec3 colorEPM = color;
        color =
            clamp((colorEPM - vec3(levelBlack)) * levelRangeInv, 0.0, 1.0);
        vec3 texel = vec3(texture2D(lookUpGray, vec2(color.r, 0.5)).r,
                          texture2D(lookUpGray, vec2(color.g, 0.5)).g,
                          texture2D(lookUpGray, vec2(color.b, 0.5)).b);
        texel = mix(color, texel, 0.5);
        texel = mix(colorEPM, texel, alpha);

        texel = clamp(texel, 0., 1.);
        float blueColor = texel.b * 15.0;
        vec2 quad1;
        quad1.y = floor(floor(blueColor) * 0.25);
        quad1.x = floor(blueColor) - (quad1.y * 4.0);
        vec2 quad2;
        quad2.y = floor(ceil(blueColor) * 0.25);
        quad2.x = ceil(blueColor) - (quad2.y * 4.0);
        vec2 texPos2 = texel.rg * 0.234375 + 0.0078125;
        vec2 texPos1 = quad1 * 0.25 + texPos2;
        texPos2 = quad2 * 0.25 + texPos2;
        vec3 newColor1Origin = texture2D(lookUpOrigin, texPos1).rgb;
        vec3 newColor2Origin = texture2D(lookUpOrigin, texPos2).rgb;
        vec3 colorOrigin =
            mix(newColor1Origin, newColor2Origin, fract(blueColor));
        texel = mix(colorOrigin, color, alpha);

        texel = clamp(texel, 0., 1.);
        blueColor = texel.b * 15.0;
        quad1.y = floor(floor(blueColor) * 0.25);
        quad1.x = floor(blueColor) - (quad1.y * 4.0);
        quad2.y = floor(ceil(blueColor) * 0.25);
        quad2.x = ceil(blueColor) - (quad2.y * 4.0);
        texPos2 = texel.rg * 0.234375 + 0.0078125;
        texPos1 = quad1 * 0.25 + texPos2;
        texPos2 = quad2 * 0.25 + texPos2;
        vec3 newColor1 = texture2D(lookUpSkin, texPos1).rgb;
        vec3 newColor2 = texture2D(lookUpSkin, texPos2).rgb;
        color = mix(newColor1.rgb, newColor2.rgb, fract(blueColor));
        color = clamp(color, 0., 1.);

        float blueColor_custom = color.b * 63.0;
        vec2 quad1_custom;
        quad1_custom.y = floor(floor(blueColor_custom) / 8.0);
        quad1_custom.x = floor(blueColor_custom) - (quad1_custom.y * 8.0);
        vec2 quad2_custom;
        quad2_custom.y = floor(ceil(blueColor_custom) / 8.0);
        quad2_custom.x = ceil(blueColor_custom) - (quad2_custom.y * 8.0);
        vec2 texPos1_custom;
        texPos1_custom.x = (quad1_custom.x * 1.0 / 8.0) + 0.5 / 512.0 +
                           ((1.0 / 8.0 - 1.0 / 512.0) * color.r);
        texPos1_custom.y = (quad1_custom.y * 1.0 / 8.0) + 0.5 / 512.0 +
                           ((1.0 / 8.0 - 1.0 / 512.0) * color.g);
        vec2 texPos2_custom;
        texPos2_custom.x = (quad2_custom.x * 1.0 / 8.0) + 0.5 / 512.0 +
                           ((1.0 / 8.0 - 1.0 / 512.0) * color.r);
        texPos2_custom.y = (quad2_custom.y * 1.0 / 8.0) + 0.5 / 512.0 +
                           ((1.0 / 8.0 - 1.0 / 512.0) * color.g);
        newColor1 = texture2D(lookUpCustom, texPos1_custom).rgb;
        newColor2 = texture2D(lookUpCustom, texPos2_custom).rgb;
        vec3 color_custom =
            mix(newColor1, newColor2, fract(blueColor_custom));
        vec3 whitenedColor = mix(color, color_custom, whiten);
        color = mix(originalColor, whitenedColor, mask);
      }
      
      gl_FragColor = vec4(color, 1.0);
      
    })";
#endif

BeautyFaceUnitFilter::BeautyFaceUnitFilter() {}

BeautyFaceUnitFilter::~BeautyFaceUnitFilter() {}

std::shared_ptr<BeautyFaceUnitFilter> BeautyFaceUnitFilter::Create() {
  auto ret = std::shared_ptr<BeautyFaceUnitFilter>(new BeautyFaceUnitFilter());
  gpupixel::GPUPixelContext::GetInstance()->SyncRunWithContext([&] {
    if (ret && !ret->Init()) {
      ret.reset();
    }
  });
  return ret;
}

bool BeautyFaceUnitFilter::Init() {
  if (!Filter::InitWithShaderString(kGPUImageBaseBeautyFaceVertexShaderString,
                                    kGPUImageBaseBeautyFaceFragmentShaderString,
                                    3)) {
    return false;
  }

  auto path = Util::GetResourcePath() / "res";
  gray_image_ = SourceImage::Create((path / "lookup_gray.png").string());
  original_image_ = SourceImage::Create((path / "lookup_origin.png").string());
  skin_image_ = SourceImage::Create((path / "lookup_skin.png").string());
  custom_image_ = SourceImage::Create((path / "lookup_light.png").string());
  if (!HasLookupTextures()) {
    LOG_ERROR(
        "BeautyFaceUnitFilter init failed, lookup textures are missing under: {}",
        path.string());
    return false;
  }

  std::vector<float> defaut;
  RegisterProperty("face_landmark", defaut,
                   "The detected face landmarks normalized to [0, 1].",
                   [this](std::vector<float> val) { SetFaceLandmarks(val); });
  return true;
}

bool BeautyFaceUnitFilter::DoRender(bool updateSinks) {
  if (input_framebuffers_.size() < 3 || input_framebuffers_[0].frame_buffer == nullptr ||
      input_framebuffers_[1].frame_buffer == nullptr ||
      input_framebuffers_[2].frame_buffer == nullptr) {
    LOG_ERROR("BeautyFaceUnitFilter render skipped: missing input framebuffers");
    return false;
  }
  if (!HasLookupTextures()) {
    LOG_ERROR("BeautyFaceUnitFilter render skipped: lookup textures unavailable");
    return false;
  }

  LOG_INFO("BeautyFaceUnitFilter::DoRender: smooth=%.4f whiten=%.4f hasFace=%d faces=%d",
           blur_alpha_, white_balance_, has_face_ ? 1 : 0, tracked_face_count_);

  static const float imageVertices[] = {
      -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f,
  };

  GPUPixelContext::GetInstance()->SetActiveGlProgram(filter_program_);
  framebuffer_->Activate();
  GL_CALL(glClearColor(background_color_.r, background_color_.g,
                       background_color_.b, background_color_.a));
  GL_CALL(glClear(GL_COLOR_BUFFER_BIT));

  GL_CALL(glActiveTexture(GL_TEXTURE2));
  GL_CALL(glBindTexture(GL_TEXTURE_2D,
                        input_framebuffers_[0].frame_buffer->GetTexture()));
  filter_program_->SetUniformValue("inputImageTexture", 2);

  GL_CALL(glActiveTexture(GL_TEXTURE3));
  GL_CALL(glBindTexture(GL_TEXTURE_2D,
                        input_framebuffers_[1].frame_buffer->GetTexture()));
  filter_program_->SetUniformValue("inputImageTexture2", 3);

  GL_CALL(glActiveTexture(GL_TEXTURE4));
  GL_CALL(glBindTexture(GL_TEXTURE_2D,
                        input_framebuffers_[2].frame_buffer->GetTexture()));
  filter_program_->SetUniformValue("inputImageTexture3", 4);

  // texcoord attribute
  uint32_t filter_tex_coord_attribute =
      filter_program_->GetAttribLocation("inputTextureCoordinate");
  GL_CALL(glEnableVertexAttribArray(filter_tex_coord_attribute));
  GL_CALL(glVertexAttribPointer(
      filter_tex_coord_attribute, 2, GL_FLOAT, 0, 0,
      GetTextureCoordinate(input_framebuffers_[0].rotation_mode)));

  glActiveTexture(GL_TEXTURE5);
  glBindTexture(GL_TEXTURE_2D, gray_image_->GetFramebuffer()->GetTexture());
  filter_program_->SetUniformValue("lookUpGray", 5);

  glActiveTexture(GL_TEXTURE6);
  glBindTexture(GL_TEXTURE_2D, original_image_->GetFramebuffer()->GetTexture());
  filter_program_->SetUniformValue("lookUpOrigin", 6);

  glActiveTexture(GL_TEXTURE7);
  glBindTexture(GL_TEXTURE_2D, skin_image_->GetFramebuffer()->GetTexture());
  filter_program_->SetUniformValue("lookUpSkin", 7);

  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, custom_image_->GetFramebuffer()->GetTexture());
  filter_program_->SetUniformValue("lookUpCustom", 0);

  float has_skin_mask = GetSkinMaskAvailability();
  LOG_INFO("BeautyFaceUnitFilter::DoRender: whiten=%.4f blurAlpha=%.4f hasFace=%d faces=%d hasSkinMask=%.1f",
           white_balance_, blur_alpha_, has_face_ ? 1 : 0, tracked_face_count_, has_skin_mask);
  if (has_skin_mask > 0.5f) {
    GL_CALL(glActiveTexture(GL_TEXTURE1));
    GL_CALL(glBindTexture(GL_TEXTURE_2D,
                          skin_mask_image_->GetFramebuffer()->GetTexture()));
    // Set linear filtering for smoother mask scaling
    GL_CALL(glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR));
    GL_CALL(glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR));
    GL_CALL(glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE));
    GL_CALL(glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE));
    filter_program_->SetUniformValue("inputSkinMaskTexture", 1);
  }

  float width_offset = 1.0 / this->GetRotatedFramebufferWidth();
  float height_offset = 1.0 / this->GetRotatedFramebufferHeight();
  filter_program_->SetUniformValue("widthOffset", width_offset);
  filter_program_->SetUniformValue("heightOffset", height_offset);

  // vertex position
  GL_CALL(glVertexAttribPointer(filter_position_attribute_, 2, GL_FLOAT, 0, 0,
                                imageVertices));

  filter_program_->SetUniformValue("sharpen", sharpen_factor_);
  filter_program_->SetUniformValue("blurAlpha", blur_alpha_);
  filter_program_->SetUniformValue("whiten", white_balance_);
  filter_program_->SetUniformValue("hasFace", has_face_ ? 1.0f : 0.0f);
  filter_program_->SetUniformValue("hasSkinMask", has_skin_mask);
  filter_program_->SetUniformValue("faceCount", tracked_face_count_);
  if (!face_centers_.empty()) {
    filter_program_->SetUniformValue("faceCenters", face_centers_.data(),
                                     static_cast<int>(face_centers_.size()));
  }
  if (!face_radii_.empty()) {
    filter_program_->SetUniformValue("faceRadii", face_radii_.data(),
                                     static_cast<int>(face_radii_.size()));
  }

  // draw
  GL_CALL(glDrawArrays(GL_TRIANGLE_STRIP, 0, 4));

  framebuffer_->Deactivate();

  return Source::DoRender(updateSinks);
}

void BeautyFaceUnitFilter::SetSharpen(float sharpen) {
  sharpen_factor_ = sharpen;
}

void BeautyFaceUnitFilter::SetBlurAlpha(float blur_alpha) {
  blur_alpha_ = blur_alpha;
  LOG_INFO("BeautyFaceUnitFilter::SetBlurAlpha: %.4f", blur_alpha_);
}

void BeautyFaceUnitFilter::SetWhite(float white) {
#if defined(GPUPIXEL_MAC)
  white_balance_ = white / 10;
#else
  white_balance_ = white;
#endif
  LOG_INFO("BeautyFaceUnitFilter::SetWhite: %.4f", white_balance_);
}

bool BeautyFaceUnitFilter::HasLookupTextures() const {
  return gray_image_ != nullptr && gray_image_->GetFramebuffer() != nullptr &&
         original_image_ != nullptr &&
         original_image_->GetFramebuffer() != nullptr &&
         skin_image_ != nullptr && skin_image_->GetFramebuffer() != nullptr &&
         custom_image_ != nullptr && custom_image_->GetFramebuffer() != nullptr;
}

float BeautyFaceUnitFilter::GetSkinMaskAvailability() const {
  return skin_mask_image_ != nullptr && skin_mask_image_->GetFramebuffer() != nullptr
             ? 1.0f
             : 0.0f;
}

void BeautyFaceUnitFilter::SetFaceLandmarks(std::vector<float> landmarks) {
  LOG_INFO("BeautyFaceUnitFilter::SetFaceLandmarks: size=%zu", landmarks.size());
  if (landmarks.size() < 4 || landmarks.size() % 2 != 0) {
    has_face_ = false;
    face_landmarks_.clear();
    tracked_face_count_ = 0;
    face_centers_.assign(kMaxTrackedFaces * 2, 0.0f);
    face_radii_.assign(kMaxTrackedFaces * 2, 0.0f);
    LOG_INFO("BeautyFaceUnitFilter::SetFaceLandmarks: cleared (invalid input)");
    return;
  }

  face_landmarks_ = std::move(landmarks);
  has_face_ = true;
  UpdateFaceMaskBounds();
  LOG_INFO("BeautyFaceUnitFilter::SetFaceLandmarks: faces=%d", tracked_face_count_);
}

void BeautyFaceUnitFilter::SetSkinMask(const uint8_t* mask, int width, int height) {
  if (mask == nullptr || width <= 0 || height <= 0) {
    LOG_WARN("BeautyFaceUnitFilter::SetSkinMask: invalid params mask=%p w=%d h=%d",
             (void*)mask, width, height);
    ClearSkinMask();
    return;
  }

  size_t pixel_count = static_cast<size_t>(width) * height;
  
  // Use 1-channel data (LUMINANCE) to save 75% memory and bandwidth
  // This avoids the CPU-heavy loop converting to RGBA
  GPUPixelContext::GetInstance()->SyncRunWithContext([&] {
    if (!skin_mask_image_) {
      // Create as 1-channel texture
      skin_mask_image_ =
          SourceImage::CreateFromBuffer(width, height, 1, mask);
      return;
    }
    skin_mask_image_->Init(width, height, 1, mask);
  });
}

void BeautyFaceUnitFilter::ClearSkinMask() {
  GPUPixelContext::GetInstance()->SyncRunWithContext([&] { skin_mask_image_.reset(); });
  skin_mask_rgba_bytes_.clear();
}

void BeautyFaceUnitFilter::UpdateFaceMaskBounds() {
  face_centers_.assign(kMaxTrackedFaces * 2, 0.0f);
  face_radii_.assign(kMaxTrackedFaces * 2, 0.0f);
  tracked_face_count_ = 0;

  const size_t values_per_face = kFaceLandmarkPointCount * 2;
  if (face_landmarks_.size() < values_per_face) {
    has_face_ = false;
    return;
  }

  int max_faces = static_cast<int>(face_landmarks_.size() / values_per_face);
  max_faces = std::min(max_faces, kMaxTrackedFaces);

  for (int face_index = 0; face_index < max_faces; ++face_index) {
    size_t base = static_cast<size_t>(face_index) * values_per_face;
    float min_x = 1.0f;
    float min_y = 1.0f;
    float max_x = 0.0f;
    float max_y = 0.0f;
    bool has_valid_point = false;

    for (size_t i = 0; i + 1 < values_per_face; i += 2) {
      float x = face_landmarks_[base + i];
      float y = face_landmarks_[base + i + 1];
      if (x < 0.0f || x > 1.0f || y < 0.0f || y > 1.0f) {
        continue;
      }
      has_valid_point = true;
      min_x = std::min(min_x, x);
      min_y = std::min(min_y, y);
      max_x = std::max(max_x, x);
      max_y = std::max(max_y, y);
    }

    if (!has_valid_point) {
      continue;
    }

    float face_width = max_x - min_x;
    float face_height = max_y - min_y;
    if (face_width < 0.05f || face_height < 0.05f) {
      continue;
    }

    float center_x = (min_x + max_x) * 0.5f;
    float center_y = (min_y + max_y) * 0.5f;
    float radius_x = std::min(std::max(face_width * 0.62f, 0.08f), 0.5f);
    float radius_y = std::min(std::max(face_height * 0.75f, 0.10f), 0.5f);
    center_y =
        std::max(0.0f, std::min(1.0f, center_y - radius_y * 0.08f));

    face_centers_[tracked_face_count_ * 2] = center_x;
    face_centers_[tracked_face_count_ * 2 + 1] = center_y;
    face_radii_[tracked_face_count_ * 2] = radius_x;
    face_radii_[tracked_face_count_ * 2 + 1] = radius_y;
    tracked_face_count_++;
  }

  has_face_ = tracked_face_count_ > 0;
}

}  // namespace gpupixel
