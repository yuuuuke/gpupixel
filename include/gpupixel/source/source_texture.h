/*
 * GPUPixel
 *
 * Created by OpenAI Codex.
 */

#pragma once

#include "gpupixel/filter/filter.h"
#include "gpupixel/source/source.h"

namespace gpupixel {
class GPUPixelGLProgram;

class GPUPIXEL_API SourceTexture : public Filter {
 public:
  static std::shared_ptr<SourceTexture> Create();

  ~SourceTexture() override;

  void ProcessTexture(uint32_t texture,
                      int width,
                      int height,
                      int texture_target);

  void SetRotation(RotationMode rotation);

  bool Init();

 private:
  SourceTexture();

  int RenderTexture(uint32_t texture,
                    int width,
                    int height,
                    int texture_target);

  GPUPixelGLProgram* texture_2d_program_ = nullptr;
  GPUPixelGLProgram* texture_oes_program_ = nullptr;
  uint32_t filter_position_attribute_ = 0;
  uint32_t filter_tex_coord_attribute_ = 0;
  RotationMode rotation_ = NoRotation;
  std::shared_ptr<GPUPixelFramebuffer> framebuffer_;
};

}  // namespace gpupixel
