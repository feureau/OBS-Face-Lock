#include "gpu/d3d11-interop.hpp"

#include <dxgi.h>
#include <wrl/client.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace face_lock {
namespace {

bool is_typeless_dxgi_format(DXGI_FORMAT fmt) {
  return fmt == DXGI_FORMAT_B8G8R8A8_TYPELESS || fmt == DXGI_FORMAT_R8G8B8A8_TYPELESS ||
         fmt == DXGI_FORMAT_B8G8R8X8_TYPELESS || fmt == DXGI_FORMAT_R16G16B16A16_TYPELESS ||
         fmt == DXGI_FORMAT_R32G32B32A32_TYPELESS;
}

std::string query_adapter_name(ID3D11Texture2D* tex) {
  Microsoft::WRL::ComPtr<ID3D11Device> dev;
  tex->GetDevice(&dev);
  if (!dev) return {};
  Microsoft::WRL::ComPtr<IDXGIDevice> dxgi_dev;
  if (FAILED(dev.As(&dxgi_dev)) || !dxgi_dev) return {};
  Microsoft::WRL::ComPtr<IDXGIAdapter> adapter;
  if (FAILED(dxgi_dev->GetAdapter(&adapter)) || !adapter) return {};
  DXGI_ADAPTER_DESC desc{};
  if (FAILED(adapter->GetDesc(&desc))) return {};
  const int len = WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, nullptr, 0, nullptr, nullptr);
  if (len <= 0) return {};
  std::string out(static_cast<size_t>(len - 1), '\0');
  WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, out.data(), len, nullptr, nullptr);
  return out;
}

} // namespace

D3D11CudaInterop::~D3D11CudaInterop() {
  release();
}

void D3D11CudaInterop::release() {
  if (loader_ && loader_->capabilities().available) {
    const auto& api = loader_->api();
    if (d3d_initialized_ && api.ImageDealloc) {
      api.ImageDealloc(&d3d_img_);
    }
    if (bgr_allocated_ && api.ImageDealloc) {
      api.ImageDealloc(&bgr_gpu_);
    }
    if (tmp_gpu_.pixels && api.ImageDealloc) {
      api.ImageDealloc(&tmp_gpu_);
    }
  }
  d3d_img_ = {};
  bgr_gpu_ = {};
  tmp_gpu_ = {};
  registered_tex_ = nullptr;
  registered_w_ = 0;
  registered_h_ = 0;
  d3d_initialized_ = false;
  bgr_allocated_ = false;
  last_dxgi_format_ = DXGI_FORMAT_UNKNOWN;
  last_nvcv_status_ = NVCV_SUCCESS;
  last_error_.clear();
  loader_ = nullptr;
}

bool D3D11CudaInterop::transfer_texture_to_bgr(const MaxineSdkLoader& loader,
                                               ID3D11Texture2D* tex,
                                               uint32_t width,
                                               uint32_t height,
                                               CUstream stream,
                                               std::string* error_out) {
  if (!loader.capabilities().available || !tex || width == 0 || height == 0) {
    last_nvcv_status_ = NVCV_ERR_PARAMETER;
    last_error_ = "Invalid interop arguments or SDK unavailable";
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_TEXTURE2D_DESC desc{};
  tex->GetDesc(&desc);
  last_dxgi_format_ = desc.Format;
  if (adapter_name_.empty()) {
    adapter_name_ = query_adapter_name(tex);
  }

  if (is_typeless_dxgi_format(desc.Format)) {
    last_nvcv_status_ = NVCV_ERR_PIXELFORMAT;
    last_error_ = "D3D11 texture has _TYPELESS DXGI_FORMAT (" +
                  std::to_string(static_cast<int>(desc.Format)) +
                  "); use non-typeless GS_BGRA_UNORM";
    if (error_out) *error_out = last_error_;
    return false;
  }

  loader_ = &loader;
  const auto& api = loader.api();

  if (!d3d_initialized_ || registered_tex_ != tex || registered_w_ != width ||
      registered_h_ != height) {
    if (d3d_initialized_) {
      api.ImageDealloc(&d3d_img_);
      d3d_img_ = {};
      d3d_initialized_ = false;
    }
    const NvCV_Status st = api.ImageInitFromD3D11Texture(&d3d_img_, tex);
    last_nvcv_status_ = st;
    if (st != NVCV_SUCCESS) {
      last_error_ = "NvCVImage_InitFromD3D11Texture (DXGI_FORMAT=" +
                    std::to_string(static_cast<int>(desc.Format)) + ") failed [" +
                    std::to_string(static_cast<int>(st)) + "]: " + loader.format_error(st);
      if (error_out) *error_out = last_error_;
      registered_tex_ = nullptr;
      return false;
    }
    registered_tex_ = tex;
    registered_w_ = width;
    registered_h_ = height;
    d3d_initialized_ = true;
  }

  if (!bgr_allocated_ || bgr_gpu_.width != width || bgr_gpu_.height != height) {
    const NvCV_Status st =
        bgr_allocated_
            ? api.ImageRealloc(&bgr_gpu_, width, height, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1)
            : api.ImageAlloc(&bgr_gpu_, width, height, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1);
    last_nvcv_status_ = st;
    if (st != NVCV_SUCCESS) {
      last_error_ = "NvCVImage_Alloc(BGR GPU) failed [" +
                    std::to_string(static_cast<int>(st)) + "]: " + loader.format_error(st);
      if (error_out) *error_out = last_error_;
      return false;
    }
    bgr_allocated_ = true;
  }

  NvCV_Status st = api.ImageMapResource(&d3d_img_, stream);
  last_nvcv_status_ = st;
  if (st != NVCV_SUCCESS) {
    last_error_ = "NvCVImage_MapResource failed [" + std::to_string(static_cast<int>(st)) +
                  "]: " + loader.format_error(st);
    if (error_out) *error_out = last_error_;
    return false;
  }

  const NvCV_Status xfer_st = api.ImageTransfer(&d3d_img_, &bgr_gpu_, 1.0f, stream, &tmp_gpu_);
  const NvCV_Status unmap_st = api.ImageUnmapResource(&d3d_img_, stream);

  if (xfer_st != NVCV_SUCCESS) {
    last_nvcv_status_ = xfer_st;
    last_error_ = "NvCVImage_Transfer failed [" + std::to_string(static_cast<int>(xfer_st)) +
                  "]: " + loader.format_error(xfer_st);
    if (error_out) *error_out = last_error_;
    return false;
  }
  if (unmap_st != NVCV_SUCCESS) {
    last_nvcv_status_ = unmap_st;
    last_error_ = "NvCVImage_UnmapResource failed [" + std::to_string(static_cast<int>(unmap_st)) +
                  "]: " + loader.format_error(unmap_st);
    if (error_out) *error_out = last_error_;
    return false;
  }

  last_nvcv_status_ = NVCV_SUCCESS;
  last_error_.clear();
  return true;
}

} // namespace face_lock
