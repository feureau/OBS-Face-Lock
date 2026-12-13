#include "maxine/sdk-loader.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cstdio>
#include <filesystem>
#include <vector>

namespace face_lock {
namespace {

namespace fs = std::filesystem;

std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) return {};
  const int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
  if (len <= 0) return {};
  std::wstring out(static_cast<size_t>(len - 1), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), len);
  return out;
}

std::string wide_to_utf8(const std::wstring& s) {
  if (s.empty()) return {};
  const int len = WideCharToMultiByte(CP_UTF8, 0, s.c_str(), -1, nullptr, 0, nullptr, nullptr);
  if (len <= 0) return {};
  std::string out(static_cast<size_t>(len - 1), '\0');
  WideCharToMultiByte(CP_UTF8, 0, s.c_str(), -1, out.data(), len, nullptr, nullptr);
  return out;
}

std::wstring get_env_wide(const wchar_t* name) {
  const DWORD len = GetEnvironmentVariableW(name, nullptr, 0);
  if (len == 0) return {};
  std::wstring buf(len, L'\0');
  const DWORD written = GetEnvironmentVariableW(name, buf.data(), len);
  if (written == 0) return {};
  buf.resize(written);
  return buf;
}

template <typename Fn>
bool resolve_proc(HMODULE mod, const char* name, Fn& out_fn) {
  out_fn = reinterpret_cast<Fn>(GetProcAddress(mod, name));
  return out_fn != nullptr;
}

bool has_matching_file(const fs::path& dir, const std::string& prefix) {
  std::error_code ec;
  if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) {
    return false;
  }
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (!entry.is_regular_file(ec)) continue;
    const std::string fname = entry.path().filename().string();
    if (fname.rfind(prefix, 0) == 0) {
      return true;
    }
  }
  return false;
}

std::vector<fs::path> collect_candidate_dirs(const std::string& override_dir) {
  std::vector<fs::path> dirs;
  if (!override_dir.empty()) {
    dirs.emplace_back(utf8_to_wide(override_dir));
  }
  const std::wstring nv_ar_path = get_env_wide(L"NV_AR_SDK_PATH");
  if (!nv_ar_path.empty() && nv_ar_path != L"USE_APP_PATH") {
    dirs.emplace_back(nv_ar_path);
  }
  const std::wstring prog_files = get_env_wide(L"ProgramFiles");
  if (!prog_files.empty()) {
    dirs.emplace_back(fs::path(prog_files) / L"NVIDIA Corporation" / L"NVIDIA AR SDK");
  }
  return dirs;
}

} // namespace

MaxineSdkLoader& MaxineSdkLoader::instance() {
  static MaxineSdkLoader inst;
  return inst;
}

MaxineSdkLoader::~MaxineSdkLoader() {
  if (nvar_module_) {
    FreeLibrary(static_cast<HMODULE>(nvar_module_));
    nvar_module_ = nullptr;
  }
  if (nvcv_module_) {
    FreeLibrary(static_cast<HMODULE>(nvcv_module_));
    nvcv_module_ = nullptr;
  }
}

bool MaxineSdkLoader::initialize(const std::string& override_runtime_dir) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (caps_.available) {
    return true;
  }
  if (attempted_ && override_runtime_dir.empty()) {
    return false;
  }
  attempted_ = true;

  caps_ = MaxineCapabilities{};
  caps_.status_message = "NVIDIA AR SDK v0.8.7 not found";

  const auto candidates = collect_candidate_dirs(override_runtime_dir);
  for (const auto& dir : candidates) {
    std::error_code ec;
    const fs::path nvcv_path = dir / L"NVCVImage.dll";
    const fs::path nvar_path = dir / L"nvARPose.dll";
    if (!fs::exists(nvcv_path, ec) || !fs::exists(nvar_path, ec)) {
      continue;
    }

    // Load using LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR so dependent TensorRT/CUDA DLLs
    // in the SDK folder resolve cleanly without mutating OBS's global DLL search path.
    HMODULE nvcv_mod = LoadLibraryExW(
        nvcv_path.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!nvcv_mod) {
      caps_.status_message =
          "Found NVCVImage.dll at " + wide_to_utf8(dir.wstring()) + " but failed to load it";
      continue;
    }

    HMODULE nvar_mod = LoadLibraryExW(
        nvar_path.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!nvar_mod) {
      FreeLibrary(nvcv_mod);
      caps_.status_message =
          "Found nvARPose.dll at " + wide_to_utf8(dir.wstring()) + " but failed to load it";
      continue;
    }

    MaxineApi api{};
    const bool ok =
        resolve_proc(nvar_mod, "NvAR_GetVersion", api.GetVersion) &&
        resolve_proc(nvar_mod, "NvAR_Create", api.Create) &&
        resolve_proc(nvar_mod, "NvAR_Load", api.Load) &&
        resolve_proc(nvar_mod, "NvAR_Run", api.Run) &&
        resolve_proc(nvar_mod, "NvAR_Destroy", api.Destroy) &&
        resolve_proc(nvar_mod, "NvAR_CudaStreamCreate", api.CudaStreamCreate) &&
        resolve_proc(nvar_mod, "NvAR_CudaStreamDestroy", api.CudaStreamDestroy) &&
        resolve_proc(nvar_mod, "NvAR_SetU32", api.SetU32) &&
        resolve_proc(nvar_mod, "NvAR_SetS32", api.SetS32) &&
        resolve_proc(nvar_mod, "NvAR_SetF32", api.SetF32) &&
        resolve_proc(nvar_mod, "NvAR_SetObject", api.SetObject) &&
        resolve_proc(nvar_mod, "NvAR_SetString", api.SetString) &&
        resolve_proc(nvar_mod, "NvAR_SetCudaStream", api.SetCudaStream) &&
        resolve_proc(nvar_mod, "NvAR_SetF32Array", api.SetF32Array) &&
        resolve_proc(nvar_mod, "NvAR_GetU32", api.GetU32) &&
        resolve_proc(nvcv_mod, "NvCVImage_Alloc", api.ImageAlloc) &&
        resolve_proc(nvcv_mod, "NvCVImage_Realloc", api.ImageRealloc) &&
        resolve_proc(nvcv_mod, "NvCVImage_Dealloc", api.ImageDealloc) &&
        resolve_proc(nvcv_mod, "NvCVImage_InitView", api.ImageInitView) &&
        resolve_proc(nvcv_mod, "NvCVImage_Transfer", api.ImageTransfer) &&
        resolve_proc(nvcv_mod, "NvCVImage_TransferRect", api.ImageTransferRect) &&
        resolve_proc(nvcv_mod, "NvCVImage_MapResource", api.ImageMapResource) &&
        resolve_proc(nvcv_mod, "NvCVImage_UnmapResource", api.ImageUnmapResource) &&
        resolve_proc(nvcv_mod, "NvCVImage_InitFromD3D11Texture", api.ImageInitFromD3D11Texture) &&
        resolve_proc(nvcv_mod, "NvCV_GetErrorStringFromCode", api.GetErrorStringFromCode);

    if (!ok) {
      FreeLibrary(nvar_mod);
      FreeLibrary(nvcv_mod);
      caps_.status_message = "Missing expected exports in NVIDIA AR SDK DLLs";
      continue;
    }

    nvcv_module_ = nvcv_mod;
    nvar_module_ = nvar_mod;
    api_ = api;

    unsigned int ver_raw = 0;
    if (api_.GetVersion(&ver_raw) == NVCV_SUCCESS) {
      char ver_buf[32]{};
      std::snprintf(ver_buf, sizeof(ver_buf), "%u.%u.%u.%u",
                    (ver_raw >> 24) & 0xFFu,
                    (ver_raw >> 16) & 0xFFu,
                    (ver_raw >> 8) & 0xFFu,
                    ver_raw & 0xFFu);
      caps_.sdk_version = ver_buf;
    } else {
      caps_.sdk_version = "0.8.7";
    }

    caps_.backend = MaxineBackendKind::LegacyArSdk087;
    caps_.available = true;
    caps_.runtime_dir = wide_to_utf8(dir.wstring());
    const fs::path model_path = dir / L"models";
    caps_.model_dir = wide_to_utf8(model_path.wstring());
    caps_.has_landmarks_68 = has_matching_file(model_path, "faceland_fp16");
    caps_.has_landmarks_126 = has_matching_file(model_path, "faceland_126");
    caps_.has_face_box_detection = has_matching_file(model_path, "face_detection");
    caps_.has_active_speaker = false;
    caps_.status_message = "NVIDIA AR SDK " + caps_.sdk_version +
                           " ready (Legacy baseline; ASD requires optional Modern NGC SDK)";
    return true;
  }

  return false;
}

std::string MaxineSdkLoader::format_error(NvCV_Status status) const {
  if (api_.GetErrorStringFromCode) {
    const char* s = api_.GetErrorStringFromCode(status);
    if (s) return s;
  }
  return "NvCV_Status(" + std::to_string(static_cast<int>(status)) + ")";
}

} // namespace face_lock

// Thin C forwarders for NvCVImage inline C++ methods declared in nvCVImage.h.
// They route through MaxineSdkLoader without mutating global DLL search paths.
extern "C" {

NvCV_Status NvCV_API NvCVImage_Alloc(NvCVImage* im, unsigned width, unsigned height,
                                     NvCVImage_PixelFormat format, NvCVImage_ComponentType type,
                                     unsigned isPlanar, unsigned onGPU, unsigned alignment) {
  const auto& api = face_lock::MaxineSdkLoader::instance().api();
  if (!api.ImageAlloc) return NVCV_ERR_LIBRARY;
  return api.ImageAlloc(im, width, height, format, type, isPlanar, onGPU, alignment);
}

void NvCV_API NvCVImage_Dealloc(NvCVImage* im) {
  const auto& api = face_lock::MaxineSdkLoader::instance().api();
  if (api.ImageDealloc) api.ImageDealloc(im);
}

void NvCV_API NvCVImage_InitView(NvCVImage* subImg, NvCVImage* fullImg, int x, int y,
                                 unsigned width, unsigned height) {
  const auto& api = face_lock::MaxineSdkLoader::instance().api();
  if (api.ImageInitView) api.ImageInitView(subImg, fullImg, x, y, width, height);
}

NvCV_Status NvCV_API NvCVImage_Transfer(const NvCVImage* src, NvCVImage* dst, float scale,
                                        struct CUstream_st* stream, NvCVImage* tmp) {
  const auto& api = face_lock::MaxineSdkLoader::instance().api();
  if (!api.ImageTransfer) return NVCV_ERR_LIBRARY;
  return api.ImageTransfer(src, dst, scale, stream, tmp);
}

NvCV_Status NvCV_API NvCVImage_TransferRect(const NvCVImage* src, const NvCVRect2i* srcRect,
                                            NvCVImage* dst, const NvCVPoint2i* dstPt, float scale,
                                            struct CUstream_st* stream, NvCVImage* tmp) {
  const auto& api = face_lock::MaxineSdkLoader::instance().api();
  if (!api.ImageTransferRect) return NVCV_ERR_LIBRARY;
  return api.ImageTransferRect(src, srcRect, dst, dstPt, scale, stream, tmp);
}

} // extern "C"
