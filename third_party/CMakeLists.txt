# ---- libyuv configuration ----
# YUV image processing library for efficient color space conversion
add_subdirectory(libyuv EXCLUDE_FROM_ALL) # EXCLUDE_FROM_ALL means don't install
                                          # yuv target

add_library(libyuv::yuv ALIAS yuv)

target_include_directories(
  yuv PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/libyuv/include>)

# add -fPIC option to solve dynamic library linking issues
set_target_properties(yuv PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(${CMAKE_SYSTEM_NAME} MATCHES "Emscripten")
  install(
    TARGETS yuv
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib)
endif()

# ---- Desktop platform dependencies ----
# Libraries specific to desktop platforms (macOS, Windows, Linux)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin"
   OR ${CMAKE_SYSTEM_NAME} MATCHES "Windows"
   OR ${CMAKE_SYSTEM_NAME} MATCHES "Linux")
  # ---- glad configuration ----
  # OpenGL loader library
  add_library(glad STATIC ${CMAKE_CURRENT_SOURCE_DIR}/glad/src/glad.c)

  add_library(glad::glad ALIAS glad)

  # add -fPIC option to solve dynamic library linking issues
  set_target_properties(glad PROPERTIES POSITION_INDEPENDENT_CODE ON)

  target_include_directories(
    glad PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/glad/include>)

  # ---- glfw configuration ----
  # Cross-platform window and input management
  set(GLFW_BUILD_EXAMPLES
      OFF
      CACHE BOOL "Disable building GLFW examples")
  set(GLFW_BUILD_TESTS
      OFF
      CACHE BOOL "Disable building GLFW tests")
  set(GLFW_INSTALL
      OFF
      CACHE BOOL "Disable GLFW installation")
  add_subdirectory(glfw EXCLUDE_FROM_ALL)

  add_library(glfw::glfw ALIAS glfw)

  if(APPLE)
    # disable ARC for Objective-C and Objective-C++ files
    target_compile_options(glfw PRIVATE "-fno-objc-arc")
  endif()
endif()

# ---- stb image library configuration ----
# Header-only image loading/saving library
add_library(stb INTERFACE)

target_include_directories(
  stb INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/stb/include>)

add_library(stb::stb ALIAS stb)

# ---- ghc_filesystem configuration ----
# Header-only filesystem library
add_library(ghc_filesystem INTERFACE)

add_library(ghc::filesystem ALIAS ghc_filesystem)

target_include_directories(
  ghc_filesystem
  INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/ghc/include>)
