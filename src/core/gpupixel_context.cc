/*
 * GPUPixel
 *
 * Created by PixPark on 2021/6/24.
 * Copyright © 2021 PixPark. All rights reserved.
 */

#include "core/gpupixel_context.h"
#include "utils/dispatch_queue.h"
#include "utils/logging.h"
#include "utils/util.h"
#if defined(GPUPIXEL_WASM)
#include <emscripten.h>
#include <emscripten/html5.h>
#endif

namespace gpupixel {

GPUPixelContext* GPUPixelContext::instance_ = 0;
std::mutex GPUPixelContext::mutex_;

GPUPixelContext::GPUPixelContext() : current_shader_program_(0) {
  LOG_DEBUG("Creating GPUPixelContext");
#if !defined(GPUPIXEL_WASM)
  task_queue_ = std::make_shared<DispatchQueue>();
#endif
  framebuffer_factory_ = new FramebufferFactory();
  Init();
}

GPUPixelContext::~GPUPixelContext() {
  LOG_DEBUG("Destroying GPUPixelContext");
  ReleaseContext();
  delete framebuffer_factory_;
  task_queue_->stop();
}

GPUPixelContext* GPUPixelContext::GetInstance() {
  if (!instance_) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!instance_) {
      instance_ = new (std::nothrow) GPUPixelContext;
    }
  }
  return instance_;
};

void GPUPixelContext::Destroy() {
  if (instance_) {
    delete instance_;
    instance_ = 0;
  }
}

void GPUPixelContext::Init() {
  SyncRunWithContext([=] {
    LOG_INFO("Initializing GPUPixelContext");
    this->CreateContext();
  });
}

FramebufferFactory* GPUPixelContext::GetFramebufferFactory() const {
  return framebuffer_factory_;
}

void GPUPixelContext::SetActiveGlProgram(GPUPixelGLProgram* shaderProgram) {
  if (current_shader_program_ != shaderProgram) {
    current_shader_program_ = shaderProgram;
    shaderProgram->UseProgram();
  }
}

void GPUPixelContext::Clean() {
  LOG_DEBUG("Cleaning GPUPixelContext resources");
  framebuffer_factory_->Clean();
}

void GPUPixelContext::CreateContext() {
#if defined(GPUPIXEL_IOS)
  LOG_DEBUG("Creating iOS OpenGL ES 2.0 context");
  egl_context_ = [[EAGLContext alloc] initWithAPI:kEAGLRenderingAPIOpenGLES2];
  if (!egl_context_) {
    LOG_ERROR("Failed to create iOS OpenGL ES 2.0 context");
    return;
  }
  [EAGLContext setCurrentContext:egl_context_];
  LOG_INFO("iOS OpenGL ES 2.0 context created successfully");
#elif defined(GPUPIXEL_MAC)
  LOG_DEBUG("Creating macOS OpenGL context");
  NSOpenGLPixelFormatAttribute pixelFormatAttributes[] = {
      NSOpenGLPFADoubleBuffer,
      NSOpenGLPFAOpenGLProfile,
      NSOpenGLProfileVersionLegacy,
      NSOpenGLPFAAccelerated,
      0,
      NSOpenGLPFAColorSize,
      24,
      NSOpenGLPFAAlphaSize,
      8,
      NSOpenGLPFADepthSize,
      24,
      0};

  pixel_format_ =
      [[NSOpenGLPixelFormat alloc] initWithAttributes:pixelFormatAttributes];
  if (!pixel_format_) {
    LOG_ERROR("Failed to create NSOpenGLPixelFormat");
    return;
  }

  image_processing_context_ =
      [[NSOpenGLContext alloc] initWithFormat:pixel_format_ shareContext:nil];
  if (!image_processing_context_) {
    LOG_ERROR("Failed to create NSOpenGLContext");
    return;
  }

  GLint interval = 0;
  [image_processing_context_ makeCurrentContext];
  [image_processing_context_ setValues:&interval
                          forParameter:NSOpenGLContextParameterSwapInterval];
  LOG_INFO("macOS OpenGL context created successfully");
#elif defined(GPUPIXEL_ANDROID)
  // When the calling thread already has an active EGL context (e.g.
  // GLSurfaceView renderer), reuse it directly — all GPU operations run
  // inline on the same thread and context.  This avoids cross-context
  // texture sharing and GL state corruption issues.
  if (eglGetCurrentContext() != EGL_NO_CONTEXT) {
    use_external_context_ = true;
    LOG_INFO("Using external EGL context — GPU ops will run inline on calling thread");
    return;
  }

  // Standalone path: create GPUPixel's own EGL context and worker thread.
  LOG_DEBUG("Creating Android EGL context");
  egl_display_ = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  if (egl_display_ == EGL_NO_DISPLAY) {
    LOG_ERROR("Failed to get EGL display");
    return;
  }

  EGLint major, minor;
  if (!eglInitialize(egl_display_, &major, &minor)) {
    LOG_ERROR("Failed to initialize EGL");
    return;
  }

  const EGLint configAttribs[] = {
      EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
      EGL_DEPTH_SIZE, 16, EGL_STENCIL_SIZE, 0,
      EGL_SURFACE_TYPE, EGL_PBUFFER_BIT | EGL_WINDOW_BIT,
      EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
      EGL_NONE};

  EGLint numConfigs;
  if (!eglChooseConfig(egl_display_, configAttribs, &egl_config_, 1,
                       &numConfigs)) {
    LOG_ERROR("Failed to choose EGL config");
    return;
  }

  const EGLint contextAttribs[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
  egl_context_ = eglCreateContext(egl_display_, egl_config_, EGL_NO_CONTEXT,
                                  contextAttribs);
  if (egl_context_ == EGL_NO_CONTEXT) {
    LOG_ERROR("Failed to create EGL context");
    return;
  }

  const EGLint pbufferAttribs[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
  egl_surface_ =
      eglCreatePbufferSurface(egl_display_, egl_config_, pbufferAttribs);
  if (egl_surface_ == EGL_NO_SURFACE) {
    LOG_ERROR("Failed to create EGL surface");
    return;
  }

  if (!eglMakeCurrent(egl_display_, egl_surface_, egl_surface_, egl_context_)) {
    LOG_ERROR("Failed to make EGL context current");
    return;
  }
  context_created_ = true;
  LOG_INFO("Android EGL context created successfully");
#elif defined(GPUPIXEL_WIN) || defined(GPUPIXEL_LINUX)
  LOG_DEBUG("Creating Windows/Linux OpenGL context");
  int ret = glfwInit();

  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);

  if (ret) {
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
  } else {
    LOG_ERROR("Failed to initialize GLFW");
    return;
  }
  gl_context_ = glfwCreateWindow(1, 1, "gpupixel opengl context", NULL, NULL);
  if (!gl_context_) {
    LOG_ERROR("Failed to create GLFW window");
    glfwTerminate();
    return;
  }
  glfwMakeContextCurrent(gl_context_);

  if (!gladLoadGL()) {
    LOG_ERROR("Failed to initialize GLAD");
    return;
  }
  LOG_INFO("Windows/Linux OpenGL context created successfully");
#elif defined(GPUPIXEL_WASM)
  LOG_DEBUG("Creating WebGL context");
  EmscriptenWebGLContextAttributes attrs;
  emscripten_webgl_init_context_attributes(&attrs);
  attrs.majorVersion = 2;  // Use WebGL 2.0
  attrs.minorVersion = 0;
  wasm_context_ = emscripten_webgl_create_context("#gpupixel_canvas", &attrs);
  if (wasm_context_ <= 0) {
    LOG_ERROR("Failed to create WebGL context: {}", wasm_context_);
    return;
  }
  emscripten_webgl_make_context_current(wasm_context_);
  LOG_INFO("WebGL context created successfully");
#endif
}

void GPUPixelContext::UseAsCurrent() {
#if defined(GPUPIXEL_IOS)
  if ([EAGLContext currentContext] != egl_context_) {
    LOG_TRACE("Setting current EAGLContext");
    [EAGLContext setCurrentContext:egl_context_];
  }
#elif defined(GPUPIXEL_MAC)
  if ([NSOpenGLContext currentContext] != image_processing_context_) {
    LOG_TRACE("Setting current NSOpenGLContext");
    [image_processing_context_ makeCurrentContext];
  }
#elif defined(GPUPIXEL_ANDROID)
  if (eglGetCurrentContext() != egl_context_) {
    LOG_TRACE("Setting current EGL context");
    eglMakeCurrent(egl_display_, egl_surface_, egl_surface_, egl_context_);
  }
#elif defined(GPUPIXEL_WIN) || defined(GPUPIXEL_LINUX)
  if (glfwGetCurrentContext() != gl_context_) {
    LOG_TRACE("Setting current GLFW context");
    glfwMakeContextCurrent(gl_context_);
  }
#elif defined(GPUPIXEL_WASM)
  LOG_TRACE("Setting current WebGL context");
  emscripten_webgl_make_context_current(wasm_context_);
#endif
}

void GPUPixelContext::PresentBufferForDisplay() {
#if defined(GPUPIXEL_IOS)
  [egl_context_ presentRenderbuffer:GL_RENDERBUFFER];
#elif defined(GPUPIXEL_MAC)
  // No implementation needed
#elif defined(GPUPIXEL_ANDROID)
  // For offscreen rendering, no need to swap buffers
  // If display to screen is needed, use eglSwapBuffers(egl_display_,
  // egl_surface_);
#endif
}

void GPUPixelContext::ReleaseContext() {
  LOG_DEBUG("Releasing OpenGL context");
#if defined(GPUPIXEL_ANDROID)
  if (use_external_context_) {
    Clean();
    return;
  }
  if (egl_display_ != EGL_NO_DISPLAY) {
    eglMakeCurrent(egl_display_, EGL_NO_SURFACE, EGL_NO_SURFACE,
                   EGL_NO_CONTEXT);

    if (egl_surface_ != EGL_NO_SURFACE) {
      LOG_TRACE("Destroying EGL surface");
      eglDestroySurface(egl_display_, egl_surface_);
      egl_surface_ = EGL_NO_SURFACE;
    }

    if (egl_context_ != EGL_NO_CONTEXT) {
      LOG_TRACE("Destroying EGL context");
      eglDestroyContext(egl_display_, egl_context_);
      egl_context_ = EGL_NO_CONTEXT;
    }

    LOG_TRACE("Terminating EGL display");
    eglTerminate(egl_display_);
    egl_display_ = EGL_NO_DISPLAY;
  }
#elif defined(GPUPIXEL_WIN) || defined(GPUPIXEL_LINUX)
  if (gl_context_) {
    LOG_TRACE("Destroying GLFW window");
    glfwDestroyWindow(gl_context_);
  }
  LOG_TRACE("Terminating GLFW");
  glfwTerminate();
#elif defined(GPUPIXEL_WASM)
  LOG_TRACE("Destroying WebGL context");
  emscripten_webgl_destroy_context(wasm_context_);
#endif
  LOG_INFO("OpenGL context released successfully");
}

void GPUPixelContext::SyncRunWithContext(std::function<void(void)> task) {
#if defined(GPUPIXEL_IOS) || defined(GPUPIXEL_MAC)
  if (!Util::IsAppleAppActive()) {
    return;
  }
#endif

#if defined(GPUPIXEL_WASM)
  LOG_TRACE("Running task synchronously (WebGL)");
  UseAsCurrent();
  task();
#elif defined(GPUPIXEL_ANDROID)
  if (use_external_context_) {
    // --- Save all GL state that GPUPixel may modify ---
    GLint st_fb = 0, st_rb = 0, st_prog = 0, st_tex = 0, st_buf = 0,
          st_elem_buf = 0, st_blend = 0, st_scissor = 0, st_depth = 0,
          st_cull = 0;
    GLint st_vp[4] = {0};
    GLint st_tex2d[8] = {0};
    GLint st_tex_oes[8] = {0};
    GLint st_va_enabled[4] = {0};
    GLint st_color_mask[4] = {0};

    GL_CALL(glGetIntegerv(GL_FRAMEBUFFER_BINDING, &st_fb));
    GL_CALL(glGetIntegerv(GL_RENDERBUFFER_BINDING, &st_rb));
    GL_CALL(glGetIntegerv(GL_VIEWPORT, st_vp));
    GL_CALL(glGetIntegerv(GL_CURRENT_PROGRAM, &st_prog));
    GL_CALL(glGetIntegerv(GL_ACTIVE_TEXTURE, &st_tex));
    GL_CALL(glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &st_buf));
    GL_CALL(glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &st_elem_buf));
    GL_CALL(glGetIntegerv(GL_BLEND, &st_blend));
    GL_CALL(glGetIntegerv(GL_SCISSOR_TEST, &st_scissor));
    GL_CALL(glGetIntegerv(GL_DEPTH_TEST, &st_depth));
    GL_CALL(glGetIntegerv(GL_CULL_FACE, &st_cull));
    GL_CALL(glGetIntegerv(GL_COLOR_WRITEMASK, st_color_mask));
    for (int i = 0; i < 4; i++) {
      GL_CALL(glGetVertexAttribiv(
          static_cast<GLuint>(i), GL_VERTEX_ATTRIB_ARRAY_ENABLED,
          &st_va_enabled[i]));
    }
    // Save texture bindings on units 0-7 (GPUPixel uses many units)
    for (int i = 0; i < 8; i++) {
      GL_CALL(glActiveTexture(GL_TEXTURE0 + i));
      GL_CALL(glGetIntegerv(GL_TEXTURE_BINDING_2D, &st_tex2d[i]));
#ifdef GL_TEXTURE_BINDING_EXTERNAL_OES
      GL_CALL(glGetIntegerv(GL_TEXTURE_BINDING_EXTERNAL_OES, &st_tex_oes[i]));
#endif
    }

    // --- Execute GPUPixel processing ---
    task();

    // Flush GPU commands so the output texture is ready for subsequent use
    GL_CALL(glFinish());

    // --- Restore GL state in reverse dependency order ---
    GL_CALL(glUseProgram(static_cast<GLuint>(st_prog)));
    GL_CALL(glBindFramebuffer(GL_FRAMEBUFFER, static_cast<GLuint>(st_fb)));
    GL_CALL(glBindRenderbuffer(GL_RENDERBUFFER, static_cast<GLuint>(st_rb)));
    GL_CALL(glViewport(st_vp[0], st_vp[1], static_cast<GLsizei>(st_vp[2]),
                       static_cast<GLsizei>(st_vp[3])));
    GL_CALL(glBindBuffer(GL_ARRAY_BUFFER, static_cast<GLuint>(st_buf)));
    GL_CALL(
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLuint>(st_elem_buf)));
    // Restore texture bindings
    for (int i = 0; i < 8; i++) {
      GL_CALL(glActiveTexture(GL_TEXTURE0 + i));
      GL_CALL(glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(st_tex2d[i])));
#ifdef GL_TEXTURE_EXTERNAL_OES
      GL_CALL(glBindTexture(GL_TEXTURE_EXTERNAL_OES,
                            static_cast<GLuint>(st_tex_oes[i])));
#endif
    }
    GL_CALL(glActiveTexture(static_cast<GLenum>(st_tex)));
    // Restore vertex attrib arrays
    for (int i = 0; i < 4; i++) {
      if (st_va_enabled[i]) {
        GL_CALL(glEnableVertexAttribArray(static_cast<GLuint>(i)));
      } else {
        GL_CALL(glDisableVertexAttribArray(static_cast<GLuint>(i)));
      }
    }
    // Restore feature enables
    if (st_blend) { GL_CALL(glEnable(GL_BLEND)); } else { GL_CALL(glDisable(GL_BLEND)); }
    if (st_scissor) { GL_CALL(glEnable(GL_SCISSOR_TEST)); } else { GL_CALL(glDisable(GL_SCISSOR_TEST)); }
    if (st_depth) { GL_CALL(glEnable(GL_DEPTH_TEST)); } else { GL_CALL(glDisable(GL_DEPTH_TEST)); }
    if (st_cull) { GL_CALL(glEnable(GL_CULL_FACE)); } else { GL_CALL(glDisable(GL_CULL_FACE)); }
    GL_CALL(glColorMask(static_cast<GLboolean>(st_color_mask[0]),
                        static_cast<GLboolean>(st_color_mask[1]),
                        static_cast<GLboolean>(st_color_mask[2]),
                        static_cast<GLboolean>(st_color_mask[3])));
    // We restored an external program, so GPUPixel must not assume its own
    // shader cache still matches the actual GL state on the next frame.
    current_shader_program_ = nullptr;
    return;
  }
  LOG_TRACE("Running task on task queue");
  task_queue_->runTask([=]() {
    UseAsCurrent();
    task();
  });
#else
  LOG_TRACE("Running task on task queue");
  task_queue_->runTask([=]() {
    UseAsCurrent();
    task();
  });
#endif
}
}  // namespace gpupixel
