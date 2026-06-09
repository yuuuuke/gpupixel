#include <jni.h>

#include "gpupixel/source/source_texture.h"

using namespace gpupixel;

extern "C" JNIEXPORT jlong JNICALL
Java_com_pixpark_gpupixel_GPUPixelSourceTexture_nativeCreate(JNIEnv* env,
                                                             jclass clazz) {
  auto source_texture = SourceTexture::Create();
  if (!source_texture) {
    return 0;
  }
  auto* ptr = new std::shared_ptr<SourceTexture>(source_texture);
  return reinterpret_cast<jlong>(ptr);
}

extern "C" JNIEXPORT void JNICALL
Java_com_pixpark_gpupixel_GPUPixelSourceTexture_nativeDestroy(
    JNIEnv* env,
    jclass clazz,
    jlong native_obj) {
  auto* ptr = reinterpret_cast<std::shared_ptr<SourceTexture>*>(native_obj);
  delete ptr;
}

extern "C" JNIEXPORT void JNICALL
Java_com_pixpark_gpupixel_GPUPixelSourceTexture_nativeFinalize(
    JNIEnv* env,
    jclass clazz,
    jlong native_obj) {
  auto* ptr = reinterpret_cast<std::shared_ptr<SourceTexture>*>(native_obj);
  if (ptr && *ptr) {
    (*ptr)->ReleaseFramebuffer(false);
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_pixpark_gpupixel_GPUPixelSourceTexture_nativeProcessTexture(
    JNIEnv* env,
    jclass clazz,
    jlong native_obj,
    jint texture_id,
    jint width,
    jint height,
    jint texture_target) {
  auto* ptr = reinterpret_cast<std::shared_ptr<SourceTexture>*>(native_obj);
  if (ptr && *ptr) {
    (*ptr)->ProcessTexture(static_cast<uint32_t>(texture_id), width, height,
                           texture_target);
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_pixpark_gpupixel_GPUPixelSourceTexture_nativeSetRotation(
    JNIEnv* env,
    jclass clazz,
    jlong native_obj,
    jint rotation) {
  auto* ptr = reinterpret_cast<std::shared_ptr<SourceTexture>*>(native_obj);
  if (ptr && *ptr) {
    (*ptr)->SetRotation(static_cast<RotationMode>(rotation));
  }
}
