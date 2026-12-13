#pragma once

#include <d3d11.h>
#include <nvAR.h>
#include <nvCVImage.h>
#include <nvTransferD3D11.h>

#include <mutex>
#include <string>

namespace face_lock {

enum class MaxineBackendKind {
  Unavailable = 0,
  LegacyArSdk087 = 1,
  ModernNgcSdk = 2,
};

struct MaxineCapabilities {
  MaxineBackendKind backend = MaxineBackendKind::Unavailable;
  bool available = false;
  std::string sdk_version;
  std::string runtime_dir;
  std::string model_dir;
  bool has_landmarks_68 = false;
  bool has_landmarks_126 = false;
  bool has_face_box_detection = false;
  bool has_active_speaker = false;
  std::string status_message;
};

struct MaxineApi {
  // NvAR
  NvCV_Status(NvAR_API* GetVersion)(unsigned int* version) = nullptr;
  NvCV_Status(NvAR_API* Create)(NvAR_FeatureID featureID, NvAR_FeatureHandle* handle) = nullptr;
  NvCV_Status(NvAR_API* Load)(NvAR_FeatureHandle handle) = nullptr;
  NvCV_Status(NvAR_API* Run)(NvAR_FeatureHandle handle) = nullptr;
  NvCV_Status(NvAR_API* Destroy)(NvAR_FeatureHandle handle) = nullptr;
  NvCV_Status(NvAR_API* CudaStreamCreate)(CUstream* stream) = nullptr;
  NvCV_Status(NvAR_API* CudaStreamDestroy)(CUstream stream) = nullptr;
  NvCV_Status(NvAR_API* SetU32)(NvAR_FeatureHandle handle, const char* name, unsigned int val) = nullptr;
  NvCV_Status(NvAR_API* SetS32)(NvAR_FeatureHandle handle, const char* name, int val) = nullptr;
  NvCV_Status(NvAR_API* SetF32)(NvAR_FeatureHandle handle, const char* name, float val) = nullptr;
  NvCV_Status(NvAR_API* SetObject)(NvAR_FeatureHandle handle, const char* name, void* ptr, unsigned long typeSize) = nullptr;
  NvCV_Status(NvAR_API* SetString)(NvAR_FeatureHandle handle, const char* name, const char* str) = nullptr;
  NvCV_Status(NvAR_API* SetCudaStream)(NvAR_FeatureHandle handle, const char* name, CUstream stream) = nullptr;
  NvCV_Status(NvAR_API* SetF32Array)(NvAR_FeatureHandle handle, const char* name, float* vals, int count) = nullptr;
  NvCV_Status(NvAR_API* GetU32)(NvAR_FeatureHandle handle, const char* name, unsigned int* val) = nullptr;

  // NvCVImage
  NvCV_Status(NvCV_API* ImageAlloc)(NvCVImage* im, unsigned width, unsigned height,
                                    NvCVImage_PixelFormat format, NvCVImage_ComponentType type,
                                    unsigned isPlanar, unsigned onGPU, unsigned alignment) = nullptr;
  NvCV_Status(NvCV_API* ImageRealloc)(NvCVImage* im, unsigned width, unsigned height,
                                      NvCVImage_PixelFormat format, NvCVImage_ComponentType type,
                                      unsigned isPlanar, unsigned onGPU, unsigned alignment) = nullptr;
  void(NvCV_API* ImageDealloc)(NvCVImage* im) = nullptr;
  void(NvCV_API* ImageInitView)(NvCVImage* subImg, NvCVImage* fullImg, int x, int y,
                                unsigned width, unsigned height) = nullptr;
  NvCV_Status(NvCV_API* ImageTransfer)(const NvCVImage* src, NvCVImage* dst, float scale,
                                       struct CUstream_st* stream, NvCVImage* tmp) = nullptr;
  NvCV_Status(NvCV_API* ImageTransferRect)(const NvCVImage* src, const NvCVRect2i* srcRect,
                                           NvCVImage* dst, const NvCVPoint2i* dstPt, float scale,
                                           struct CUstream_st* stream, NvCVImage* tmp) = nullptr;
  NvCV_Status(NvCV_API* ImageMapResource)(NvCVImage* im, struct CUstream_st* stream) = nullptr;
  NvCV_Status(NvCV_API* ImageUnmapResource)(NvCVImage* im, struct CUstream_st* stream) = nullptr;
  NvCV_Status(NvCV_API* ImageInitFromD3D11Texture)(NvCVImage* im, struct ID3D11Texture2D* tx) = nullptr;
  const char*(__cdecl* GetErrorStringFromCode)(NvCV_Status code) = nullptr;
};

class MaxineSdkLoader {
public:
  static MaxineSdkLoader& instance();

  bool initialize(const std::string& override_runtime_dir = {});
  const MaxineCapabilities& capabilities() const { return caps_; }
  const MaxineApi& api() const { return api_; }

  std::string format_error(NvCV_Status status) const;

private:
  MaxineSdkLoader() = default;
  ~MaxineSdkLoader();
  MaxineSdkLoader(const MaxineSdkLoader&) = delete;
  MaxineSdkLoader& operator=(const MaxineSdkLoader&) = delete;

  mutable std::mutex mutex_;
  bool attempted_ = false;
  void* nvcv_module_ = nullptr;
  void* nvar_module_ = nullptr;
  MaxineApi api_{};
  MaxineCapabilities caps_{};
};

} // namespace face_lock
