/*
 * GPUPixel
 *
 * Created by OpenAI Codex.
 */

#include "gpupixel/source/source_texture.h"

#include "core/gpupixel_context.h"
#include "utils/logging.h"

namespace gpupixel {

namespace {
const std::string kVertexShaderString = R"(
    attribute vec4 position;
    attribute vec4 inputTextureCoordinate;
    varying vec2 textureCoordinate;

    void main() {
      textureCoordinate = inputTextureCoordinate.xy;
      gl_Position = position;
    })";

#if defined(GPUPIXEL_GLES_SHADER)
const std::string kTexture2DFragmentShaderString = R"(
    precision mediump float;
    varying mediump vec2 textureCoordinate;
    uniform sampler2D inputImageTexture;

    void main() {
      gl_FragColor = texture2D(inputImageTexture, textureCoordinate);
    })";

const std::string kTextureOesFragmentShaderString = R"(
    #extension GL_OES_EGL_image_external : require
    precision mediump float;
    varying mediump vec2 textureCoordinate;
    uniform samplerExternalOES inputImageTexture;

    void main() {
      gl_FragColor = texture2D(inputImageTexture, textureCoordinate);
    })";
#elif defined(GPUPIXEL_GL_SHADER)
const std::string kTexture2DFragmentShaderString = R"(
    varying vec2 textureCoordinate;
    uniform sampler2D inputImageTexture;

    void main() {
      gl_FragColor = texture(inputImageTexture, textureCoordinate);
    })";

const std::string kTextureOesFragmentShaderString = R"(
    varying vec2 textureCoordinate;
    uniform sampler2D inputImageTexture;

    void main() {
      gl_FragColor = texture(inputImageTexture, textureCoordinate);
    })";
#endif
}  // namespace

std::shared_ptr<SourceTexture> SourceTexture::Create() {
  auto ret = std::shared_ptr<SourceTexture>(new SourceTexture());
  gpupixel::GPUPixelContext::GetInstance()->SyncRunWithContext([&] {
    if (!ret->Init()) {
      ret.reset();
    }
  });
  return ret;
}

SourceTexture::SourceTexture() {}

SourceTexture::~SourceTexture() {
  GPUPixelContext::GetInstance()->SyncRunWithContext([=] {
    if (texture_2d_program_ != nullptr) {
      delete texture_2d_program_;
      texture_2d_program_ = nullptr;
    }
    if (texture_oes_program_ != nullptr) {
      delete texture_oes_program_;
      texture_oes_program_ = nullptr;
    }
  });
}

bool SourceTexture::Init() {
  texture_2d_program_ = GPUPixelGLProgram::CreateWithShaderString(
      kVertexShaderString, kTexture2DFragmentShaderString);
  texture_oes_program_ = GPUPixelGLProgram::CreateWithShaderString(
      kVertexShaderString, kTextureOesFragmentShaderString);

  if (texture_2d_program_ == nullptr || texture_oes_program_ == nullptr) {
    return false;
  }

  GPUPixelContext::GetInstance()->SetActiveGlProgram(texture_2d_program_);
  return true;
}

void SourceTexture::SetRotation(RotationMode rotation) {
  rotation_ = rotation;
}

void SourceTexture::ProcessTexture(uint32_t texture,
                                   int width,
                                   int height,
                                   int texture_target) {
  LOG_INFO("SourceTexture::ProcessTexture: tex=%u size=%dx%d target=%d", texture,
           width, height, texture_target);
  GPUPixelContext::GetInstance()->SyncRunWithContext([=] {
    RenderTexture(texture, width, height, texture_target);
  });
}

int SourceTexture::RenderTexture(uint32_t texture,
                                 int width,
                                 int height,
                                 int texture_target) {
  if (texture == 0 || width <= 0 || height <= 0) {
    return -1;
  }

  if (!framebuffer_ || framebuffer_->GetWidth() != width ||
      framebuffer_->GetHeight() != height) {
    framebuffer_ = GPUPixelContext::GetInstance()
                       ->GetFramebufferFactory()
                       ->CreateFramebuffer(width, height);
  }
  this->SetFramebuffer(framebuffer_, NoRotation);

  GPUPixelGLProgram* program =
      texture_target == GL_TEXTURE_EXTERNAL_OES ? texture_oes_program_
                                                : texture_2d_program_;
  if (program == nullptr) {
    return -1;
  }
  filter_position_attribute_ = program->GetAttribLocation("position");
  filter_tex_coord_attribute_ =
      program->GetAttribLocation("inputTextureCoordinate");

  GPUPixelContext::GetInstance()->SetActiveGlProgram(program);
  this->GetFramebuffer()->Activate();

  static const float image_vertices[] = {
      -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f,
  };

  GL_CALL(glEnableVertexAttribArray(filter_position_attribute_));
  GL_CALL(glVertexAttribPointer(filter_position_attribute_, 2, GL_FLOAT, 0, 0,
                                image_vertices));

  GL_CALL(glEnableVertexAttribArray(filter_tex_coord_attribute_));
  GL_CALL(glVertexAttribPointer(filter_tex_coord_attribute_, 2, GL_FLOAT, 0, 0,
                                GetTextureCoordinate(rotation_)));

  GL_CALL(glActiveTexture(GL_TEXTURE0));
  GL_CALL(glBindTexture(texture_target, texture));
  program->SetUniformValue("inputImageTexture", 0);

  GL_CALL(glDrawArrays(GL_TRIANGLE_STRIP, 0, 4));
  this->GetFramebuffer()->Deactivate();
  GL_CALL(glBindTexture(texture_target, 0));

  Source::DoRender(true);
  return 0;
}

}  // namespace gpupixel
