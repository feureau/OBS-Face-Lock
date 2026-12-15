cmake_minimum_required(VERSION 3.28...3.31)

option(FACE_LOCK_CORE_TESTS_ONLY "Build only platform-neutral core library and unit tests without OBS or NVIDIA SDK" OFF)
set(MAXINE_ROOT "" CACHE PATH "Optional path to Modern NVIDIA Maxine NGC SDK root directory")
set(MAXINE_MODERN_ROOT "" CACHE PATH "Optional alias for Modern NVIDIA Maxine NGC SDK root directory")

if(FACE_LOCK_CORE_TESTS_ONLY)
  project(obs-face-lock VERSION 0.2.0 LANGUAGES CXX)
else()
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/common/bootstrap.cmake" NO_POLICY_SCOPE)
  project(${_name} VERSION ${_version} LANGUAGES C CXX)
  option(ENABLE_FRONTEND_API "Use obs-frontend-api for UI functionality" OFF)
  option(ENABLE_QT "Use Qt functionality" OFF)
  include(compilerconfig)
  include(defaults)
  include(helpers)
endif()

# Auto-discover Legacy NVIDIA AR SDK headers from third_party/maxine
set(FACE_LOCK_LEGACY_MAXINE_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/maxine/nvar/include")
set(FACE_LOCK_HAS_LEGACY_MAXINE_HEADERS OFF)
if(EXISTS "${FACE_LOCK_LEGACY_MAXINE_INCLUDE}/nvAR.h" AND EXISTS "${FACE_LOCK_LEGACY_MAXINE_INCLUDE}/nvTransferD3D11.h")
  set(FACE_LOCK_HAS_LEGACY_MAXINE_HEADERS ON)
  message(STATUS "Found Legacy NVIDIA AR SDK headers: ${FACE_LOCK_LEGACY_MAXINE_INCLUDE}")
endif()

# Platform-neutral pure tracking, geometry, motion, and settings core
add_library(obs_face_lock_core STATIC
  src/filter/settings.hpp
  src/filter/settings.cpp
  src/filter/settings-registry.hpp
  src/filter/settings-registry.cpp
  src/presets/preset-json.hpp
  src/presets/preset-json.cpp
  src/presets/configuration-preset.hpp
  src/presets/configuration-preset.cpp
  src/tracking/types.hpp
  src/tracking/tracking-frame.hpp
  src/tracking/landmark-mapping.hpp
  src/tracking/landmark-mapping.cpp
  src/tracking/landmark-anchor.hpp
  src/tracking/landmark-anchor.cpp
  src/tracking/face-geometry.hpp
  src/tracking/face-geometry.cpp
  src/tracking/edge-solver.hpp
  src/tracking/edge-solver.cpp
  src/tracking/transform.hpp
  src/tracking/transform.cpp
  src/tracking/motion-filter.hpp
  src/tracking/motion-filter.cpp
  src/effects/effect-interface.hpp
  src/effects/effect-stack.hpp
  src/effects/effect-stack.cpp
  src/effects/deformation/eye-deformation.hpp
  src/effects/deformation/eye-deformation.cpp
  src/effects/deformation/nose-deformation.hpp
  src/effects/deformation/nose-deformation.cpp
  src/effects/deformation/face-width-deformation.hpp
  src/effects/deformation/face-width-deformation.cpp
  src/effects/deformation/mouth-deformation.hpp
  src/effects/deformation/mouth-deformation.cpp
  src/effects/masking/face-mask-geometry.hpp
  src/effects/masking/face-mask-geometry.cpp
  src/effects/beauty/beauty-effect.hpp
  src/effects/beauty/beauty-effect.cpp
)

target_compile_features(obs_face_lock_core PUBLIC cxx_std_20)
set_target_properties(obs_face_lock_core PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(obs_face_lock_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")

if(MSVC)
  target_compile_options(obs_face_lock_core PRIVATE /W4 /permissive- /EHsc)
else()
  target_compile_options(obs_face_lock_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Unit tests (always enabled)
include(CTest)
enable_testing()

add_executable(obs_face_lock_tests
  tests/test_main.cpp
)
target_link_libraries(obs_face_lock_tests PRIVATE obs_face_lock_core)
target_compile_features(obs_face_lock_tests PRIVATE cxx_std_20)
set_target_properties(obs_face_lock_tests PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
if(MSVC)
  target_compile_options(obs_face_lock_tests PRIVATE /W4 /permissive- /EHsc)
endif()
add_test(NAME obs_face_lock_core_tests COMMAND obs_face_lock_tests)

add_executable(obs_face_lock_preset_tests
  tests/test_configuration_presets.cpp
)
target_link_libraries(obs_face_lock_preset_tests PRIVATE obs_face_lock_core)
target_compile_features(obs_face_lock_preset_tests PRIVATE cxx_std_20)
set_target_properties(obs_face_lock_preset_tests PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)
if(MSVC)
  target_compile_options(obs_face_lock_preset_tests PRIVATE /W4 /permissive- /EHsc)
endif()
add_test(NAME obs_face_lock_preset_tests COMMAND obs_face_lock_preset_tests)

if(NOT FACE_LOCK_CORE_TESTS_ONLY)
  add_library(${CMAKE_PROJECT_NAME} MODULE)

  find_package(libobs REQUIRED)
  target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE OBS::libobs obs_face_lock_core)
  if(WIN32)
    target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE d3d11 dxgi d3dcompiler)
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  target_compile_features(${CMAKE_PROJECT_NAME} PRIVATE cxx_std_20)
  set_target_properties(${CMAKE_PROJECT_NAME} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
  )

  if(ENABLE_FRONTEND_API)
    find_package(obs-frontend-api REQUIRED)
    target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE OBS::obs-frontend-api)
  endif()

  if(ENABLE_QT)
    find_package(Qt6 COMPONENTS Widgets Core)
    target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE Qt6::Core Qt6::Widgets)
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE FACE_LOCK_ENABLE_QT_COMPACT_UI=1)
    target_sources(${CMAKE_PROJECT_NAME} PRIVATE
      src/ui/reset-icon.hpp
      src/ui/reset-icon.cpp
      src/ui/compact-reset-layout.hpp
      src/ui/compact-reset-layout.cpp
      src/ui/preset-file-dialogs.hpp
      src/ui/preset-file-dialogs.cpp
    )
    target_compile_options(
      ${CMAKE_PROJECT_NAME}
      PRIVATE $<$<C_COMPILER_ID:Clang,AppleClang>:-Wno-quoted-include-in-framework-header -Wno-comma>
    )
    set_target_properties(
      ${CMAKE_PROJECT_NAME}
      PROPERTIES AUTOMOC ON AUTOUIC ON AUTORCC ON
    )
  endif()

  if(FACE_LOCK_HAS_LEGACY_MAXINE_HEADERS)
    target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE "${FACE_LOCK_LEGACY_MAXINE_INCLUDE}")
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE FACE_LOCK_HAS_LEGACY_MAXINE_HEADERS=1)
  else()
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE FACE_LOCK_HAS_LEGACY_MAXINE_HEADERS=0)
  endif()

  if(MAXINE_ROOT OR MAXINE_MODERN_ROOT)
    set(_modern_root "${MAXINE_ROOT}")
    if(MAXINE_MODERN_ROOT)
      set(_modern_root "${MAXINE_MODERN_ROOT}")
    endif()
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE FACE_LOCK_MAXINE_MODERN_ROOT_HINT="${_modern_root}")
  endif()

  target_sources(${CMAKE_PROJECT_NAME} PRIVATE
    src/plugin-main.cpp
    src/filter/face-lock-filter.hpp
    src/filter/face-lock-filter.cpp
    src/ui/properties.hpp
    src/ui/properties.cpp
    src/maxine/sdk-loader.hpp
    src/maxine/sdk-loader.cpp
    src/maxine/landmark-tracker.hpp
    src/maxine/landmark-tracker.cpp
    src/gpu/d3d11-interop.hpp
    src/gpu/d3d11-interop.cpp
    src/gpu/gpu-compute-pipeline.hpp
    src/gpu/gpu-compute-pipeline.cpp
    src/gpu/face-mesh-mask-renderer.hpp
    src/gpu/face-mesh-mask-renderer.cpp
  )

  set_target_properties_plugin(${CMAKE_PROJECT_NAME} PROPERTIES OUTPUT_NAME ${_name})
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/shaders/face-lock-compute.hlsl")
    set_source_files_properties(
      "${CMAKE_CURRENT_SOURCE_DIR}/data/shaders/face-lock-compute.hlsl"
      PROPERTIES VS_TOOL_OVERRIDE "None"
    )
  endif()

  # Live Windows GPU + D3D11/CUDA + Maxine AR SDK integration test
  if(WIN32 AND FACE_LOCK_HAS_LEGACY_MAXINE_HEADERS)
    add_executable(obs_face_lock_gpu_test
      tests/test_maxine_gpu.cpp
      src/maxine/sdk-loader.hpp
      src/maxine/sdk-loader.cpp
      src/maxine/landmark-tracker.hpp
      src/maxine/landmark-tracker.cpp
      src/gpu/d3d11-interop.hpp
      src/gpu/d3d11-interop.cpp
      src/gpu/gpu-compute-pipeline.hpp
      src/gpu/gpu-compute-pipeline.cpp
      src/gpu/face-mesh-mask-renderer.hpp
      src/gpu/face-mesh-mask-renderer.cpp
    )
    target_link_libraries(obs_face_lock_gpu_test PRIVATE obs_face_lock_core d3d11 dxgi d3dcompiler windowscodecs ole32)
    target_include_directories(obs_face_lock_gpu_test PRIVATE "${FACE_LOCK_LEGACY_MAXINE_INCLUDE}")
    target_compile_definitions(obs_face_lock_gpu_test PRIVATE
      NOMINMAX
      WIN32_LEAN_AND_MEAN
      FACE_LOCK_HAS_LEGACY_MAXINE_HEADERS=1
      FACE_LOCK_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_compile_features(obs_face_lock_gpu_test PRIVATE cxx_std_20)
    set_target_properties(obs_face_lock_gpu_test PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF
    )
    if(MSVC)
      target_compile_options(obs_face_lock_gpu_test PRIVATE /W4 /permissive- /EHsc)
    endif()
    add_test(NAME obs_face_lock_gpu_integration COMMAND obs_face_lock_gpu_test)
  endif()

  if(ENABLE_QT)
    add_executable(obs_face_lock_ui_tests
      tests/test_compact_reset_ui.cpp
      src/ui/properties.hpp
      src/ui/properties.cpp
      src/ui/reset-icon.hpp
      src/ui/reset-icon.cpp
      src/ui/compact-reset-layout.hpp
      src/ui/compact-reset-layout.cpp
      src/ui/preset-file-dialogs.hpp
      src/ui/preset-file-dialogs.cpp
    )
    target_link_libraries(obs_face_lock_ui_tests PRIVATE OBS::libobs obs_face_lock_core Qt6::Core Qt6::Widgets)
    target_compile_definitions(obs_face_lock_ui_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN FACE_LOCK_ENABLE_QT_COMPACT_UI=1)
    target_compile_features(obs_face_lock_ui_tests PRIVATE cxx_std_20)
    set_target_properties(obs_face_lock_ui_tests PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF
    )
    if(MSVC)
      target_compile_options(obs_face_lock_ui_tests PRIVATE /W4 /permissive- /EHsc)
    endif()
    add_test(NAME obs_face_lock_ui_tests COMMAND obs_face_lock_ui_tests)
    if(WIN32)
      set_tests_properties(obs_face_lock_ui_tests PROPERTIES
        ENVIRONMENT_MODIFICATION
          "QT_QPA_PLATFORM=set:minimal;QT_PLUGIN_PATH=set:$<TARGET_FILE_DIR:Qt6::Core>/../plugins;PATH=path_list_prepend:$<TARGET_FILE_DIR:Qt6::Core>;PATH=path_list_prepend:$<TARGET_FILE_DIR:OBS::libobs>;PATH=path_list_prepend:${CMAKE_CURRENT_SOURCE_DIR}/.deps/obs-deps-2025-07-11-x64/bin"
      )
    else()
      set_tests_properties(obs_face_lock_ui_tests PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
    endif()
  endif()
endif()
