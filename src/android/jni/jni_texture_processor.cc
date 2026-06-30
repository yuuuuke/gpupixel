#include <jni.h>

#include <android/log.h>
#include <memory>
#include <vector>

#include "core/gpupixel_framebuffer.h"
#include "gpupixel/filter/beauty_face_filter.h"
#include "gpupixel/source/source_texture.h"

#define LOG_TAG "GPUPixel-TexProc"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

using namespace gpupixel;

namespace {
struct TextureProcessor {
  std::shared_ptr<SourceTexture> source;
  std::shared_ptr<BeautyFaceFilter> beauty;
  float smooth_level = 0.0f;
  float whiten_level = 0.0f;

  bool Init() {
    source = SourceTexture::Create();
    beauty = BeautyFaceFilter::Create();
    LOGI("Init: source=%p beauty=%p", source.get(), beauty.get());
    if (!source || !beauty) {
      LOGI("Init FAILED: a filter creation returned null");
      return false;
    }
    source->AddSink(beauty);
    LOGI("Init OK: pipeline SourceTexture->BeautyFace ready");
    return true;
  }

  void SetRotation(int rotation) {
    if (source) {
      source->SetRotation(static_cast<RotationMode>(rotation));
    }
  }

  void SetSmoothLevel(float level) {
    smooth_level = level;
    LOGI("SetSmoothLevel: %.4f", level);
    if (beauty) {
      beauty->SetBlurAlpha(level);
    }
  }

  void SetWhitenLevel(float level) {
    whiten_level = level;
    LOGI("SetWhitenLevel: %.4f", level);
    if (beauty) {
      beauty->SetWhite(level);
    }
  }

  void ProcessTexture(int texture_id,
                      int width,
                      int height,
                      int texture_target) {
    LOGI("ProcessTexture: tex=%d size=%dx%d target=%d", texture_id, width,
         height, texture_target);
    if (source) {
      source->ProcessTexture(static_cast<uint32_t>(texture_id), width, height,
                             texture_target);
    }
  }

  int GetOutputTexture() const {
    bool need_beauty = smooth_level > 0.0001f || whiten_level > 0.0001f;

    std::shared_ptr<GPUPixelFramebuffer> framebuffer;
    const char* stage = "source";
    if (need_beauty) {
      stage = "beauty";
      framebuffer = beauty ? beauty->GetFramebuffer() : nullptr;
    } else {
      stage = "source";
      framebuffer = source ? source->GetFramebuffer() : nullptr;
    }
    int tex = framebuffer ? static_cast<int>(framebuffer->GetTexture()) : 0;
    LOGI("GetOutputTexture[%s]: %d (fb=%p)", stage, tex, framebuffer.get());
    return tex;
  }

  int GetOutputWidth() const {
    return beauty ? beauty->GetRotatedFramebufferWidth() : 0;
  }

  int GetOutputHeight() const {
    return beauty ? beauty->GetRotatedFramebufferHeight() : 0;
  }
};
}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_pixpark_gpupixel_GPUPixelTextureProcessor_nativeCreate(JNIEnv* env,
                                                                jclass clazz) {
  auto* processor = new TextureProcessor();
  if (!processor->Init()) {
    delete processor;
    return 0;
  }
  return reinterpret_cast<jlong>(processor);
}

extern "C" JNIEXPORT void JNICALL
Java_com_pixpark_gpupixel_GPUPixelTextureProcessor_nativeDestroy(
    JNIEnv* env,
    jclass clazz,
    jlong native_obj) {
  auto* processor = reinterpret_cast<TextureProcessor*>(native_obj);
  delete processor;
}

extern "C" JNIEXPORT void JNICALL
Java_com_pixpark_gpupixel_GPUPixelTextureProcessor_nativeSetRotation(
    JNIEnv* env,
    jclass clazz,
    jlong native_obj,
    jint rotation) {
  auto* processor = reinterpret_cast<TextureProcessor*>(native_obj);
  if (processor != nullptr) {
    processor->SetRotation(rotation);
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_pixpark_gpupixel_GPUPixelTextureProcessor_nativeSetSmoothLevel(
    JNIEnv* env,
    jclass clazz,
    jlong native_obj,
    jfloat level) {
  auto* processor = reinterpret_cast<TextureProcessor*>(native_obj);
  if (processor != nullptr) {
    processor->SetSmoothLevel(level);
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_pixpark_gpupixel_GPUPixelTextureProcessor_nativeSetWhitenLevel(
    JNIEnv* env,
    jclass clazz,
    jlong native_obj,
    jfloat level) {
  auto* processor = reinterpret_cast<TextureProcessor*>(native_obj);
  if (processor != nullptr) {
    processor->SetWhitenLevel(level);
  }
}

// (nativeSetFaceSlimLevel, nativeSetEyeZoomLevel, nativeSetFaceLandmarks removed)

extern "C" JNIEXPORT void JNICALL
Java_com_pixpark_gpupixel_GPUPixelTextureProcessor_nativeProcessTexture(
    JNIEnv* env,
    jclass clazz,
    jlong native_obj,
    jint texture_id,
    jint width,
    jint height,
    jint texture_target) {
  auto* processor = reinterpret_cast<TextureProcessor*>(native_obj);
  if (processor != nullptr) {
    processor->ProcessTexture(texture_id, width, height, texture_target);
  }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_pixpark_gpupixel_GPUPixelTextureProcessor_nativeGetOutputTexture(
    JNIEnv* env,
    jclass clazz,
    jlong native_obj) {
  auto* processor = reinterpret_cast<TextureProcessor*>(native_obj);
  return processor != nullptr ? processor->GetOutputTexture() : 0;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_pixpark_gpupixel_GPUPixelTextureProcessor_nativeGetOutputWidth(
    JNIEnv* env,
    jclass clazz,
    jlong native_obj) {
  auto* processor = reinterpret_cast<TextureProcessor*>(native_obj);
  return processor != nullptr ? processor->GetOutputWidth() : 0;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_pixpark_gpupixel_GPUPixelTextureProcessor_nativeGetOutputHeight(
    JNIEnv* env,
    jclass clazz,
    jlong native_obj) {
  auto* processor = reinterpret_cast<TextureProcessor*>(native_obj);
  return processor != nullptr ? processor->GetOutputHeight() : 0;
}
