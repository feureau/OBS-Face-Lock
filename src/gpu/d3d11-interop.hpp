#pragma once

#include "maxine/sdk-loader.hpp"

#include <d3d11.h>
#include <cstdint>
#include <string>

namespace face_lock {

class D3D11CudaInterop {
public:
  D3D11CudaInterop() = default;
  ~D3D11CudaInterop();

  D3D11CudaInterop(const D3D11CudaInterop&) = delete;
  D3D11CudaInterop& operator=(const D3D11CudaInterop&) = delete;

  bool transfer_texture_to_bgr(const MaxineSdkLoader& loader,
                               ID3D11Texture2D* tex,
                               uint32_t width,
                               uint32_t height,
                               CUstream stream,
                               std::string* error_out = nullptr);

  NvCVImage* bgr_image() { return bgr_allocated_ ? &bgr_gpu_ : nullptr; }
  DXGI_FORMAT last_dxgi_format() const { return last_dxgi_format_; }
  NvCV_Status last_nvcv_status() const { return last_nvcv_status_; }
  const std::string& adapter_name() const { return adapter_name_; }
  const std::string& last_error() const { return last_error_; }
  void release();

private:
  const MaxineSdkLoader* loader_ = nullptr;
  ID3D11Texture2D* registered_tex_ = nullptr;
  uint32_t registered_w_ = 0;
  uint32_t registered_h_ = 0;
  bool d3d_initialized_ = false;
  bool bgr_allocated_ = false;

  DXGI_FORMAT last_dxgi_format_ = DXGI_FORMAT_UNKNOWN;
  NvCV_Status last_nvcv_status_ = NVCV_SUCCESS;
  std::string adapter_name_;
  std::string last_error_;

  NvCVImage d3d_img_{};
  NvCVImage bgr_gpu_{};
  NvCVImage tmp_gpu_{};
};

} // namespace face_lock
