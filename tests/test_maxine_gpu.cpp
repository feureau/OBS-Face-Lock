#include "effects/effect-stack.hpp"
#include "filter/settings.hpp"
#include "gpu/d3d11-interop.hpp"
#include "maxine/landmark-tracker.hpp"
#include "maxine/sdk-loader.hpp"
#include "tracking/landmark-anchor.hpp"
#include "tracking/landmark-mapping.hpp"
#include "tracking/motion-filter.hpp"
#include "tracking/tracking-frame.hpp"
#include "tracking/transform.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
using namespace face_lock;

namespace {

bool load_png_bgra(const std::wstring& path,
                   uint32_t& out_w,
                   uint32_t& out_h,
                   std::vector<uint8_t>& out_pixels) {
  ComPtr<IWICImagingFactory> factory;
  HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(&factory));
  if (FAILED(hr)) return false;

  ComPtr<IWICBitmapDecoder> decoder;
  hr = factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                          WICDecodeMetadataCacheOnDemand, &decoder);
  if (FAILED(hr)) return false;

  ComPtr<IWICBitmapFrameDecode> frame;
  hr = decoder->GetFrame(0, &frame);
  if (FAILED(hr)) return false;

  ComPtr<IWICFormatConverter> conv;
  hr = factory->CreateFormatConverter(&conv);
  if (FAILED(hr)) return false;

  hr = conv->Initialize(frame.Get(), GUID_WICPixelFormat32bppBGRA, WICBitmapDitherTypeNone,
                        nullptr, 0.0f, WICBitmapPaletteTypeCustom);
  if (FAILED(hr)) return false;

  UINT w = 0, h = 0;
  conv->GetSize(&w, &h);
  out_w = w;
  out_h = h;
  out_pixels.resize(static_cast<size_t>(w) * h * 4);
  hr = conv->CopyPixels(nullptr, w * 4, static_cast<UINT>(out_pixels.size()), out_pixels.data());
  return SUCCEEDED(hr);
}

ComPtr<IDXGIAdapter1> find_nvidia_adapter() {
  ComPtr<IDXGIFactory1> factory;
  if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return nullptr;

  ComPtr<IDXGIAdapter1> adapter;
  for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
    DXGI_ADAPTER_DESC1 desc{};
    if (SUCCEEDED(adapter->GetDesc1(&desc)) && desc.VendorId == 0x10DE) {
      std::wcout << L"[GPU] Using adapter: " << desc.Description << L"\n";
      return adapter;
    }
    adapter.Reset();
  }
  return nullptr;
}

struct ShaderCB {
  float source_size[2];
  float output_size[2];
  float inv_row0[2];
  float inv_row1[2];
  float inv_offset[2];
  float border_alpha;
  float multiplier;
};

// Tests the exact OBS sRGB shader pipeline:
//   Source DXGI_FORMAT_R8G8B8A8_TYPELESS -> SRV (_UNORM_SRGB)
//   -> PSStabilize (linear_clamp_sampler + multiplier)
//   -> Output DXGI_FORMAT_R8G8B8A8_TYPELESS -> RTV (_UNORM_SRGB)
bool run_srgb_shader_preservation_tests(ID3D11Device* device, ID3D11DeviceContext* ctx) {
  const char* hlsl = R"(
    Texture2D image : register(t0);
    SamplerState linear_clamp_sampler : register(s0);
    cbuffer Params : register(b0) {
      float2 source_size;
      float2 output_size;
      float2 inv_row0;
      float2 inv_row1;
      float2 inv_offset;
      float border_alpha;
      float multiplier;
    };
    struct VSOut {
      float4 pos : SV_Position;
      float2 uv : TEXCOORD0;
    };
    VSOut VSMain(uint id : SV_VertexID) {
      VSOut o;
      float2 uv = float2((id << 1) & 2, id & 2);
      o.uv = uv;
      o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
      return o;
    }
    float4 PSMain(VSOut v_in) : SV_Target {
      float2 out_px = v_in.uv * output_size;
      float2 src_px = float2(dot(inv_row0, out_px), dot(inv_row1, out_px)) + inv_offset;
      float2 uv = src_px / source_size;
      if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0)
        return float4(0.0, 0.0, 0.0, border_alpha);
      float4 rgba = image.Sample(linear_clamp_sampler, uv);
      return float4(rgba.rgb * multiplier, rgba.a);
    }
  )";

  ComPtr<ID3DBlob> vs_blob, ps_blob, err_blob;
  if (FAILED(D3DCompile(hlsl, std::strlen(hlsl), nullptr, nullptr, nullptr, "VSMain", "vs_5_0", 0, 0, &vs_blob, &err_blob))) {
    std::cerr << "[FAIL] VS compile failed\n";
    return false;
  }
  if (FAILED(D3DCompile(hlsl, std::strlen(hlsl), nullptr, nullptr, nullptr, "PSMain", "ps_5_0", 0, 0, &ps_blob, &err_blob))) {
    std::cerr << "[FAIL] PS compile failed\n";
    return false;
  }

  ComPtr<ID3D11VertexShader> vs;
  ComPtr<ID3D11PixelShader> ps;
  device->CreateVertexShader(vs_blob->GetBufferPointer(), vs_blob->GetBufferSize(), nullptr, &vs);
  device->CreatePixelShader(ps_blob->GetBufferPointer(), ps_blob->GetBufferSize(), nullptr, &ps);

  D3D11_SAMPLER_DESC samp_desc{};
  samp_desc.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
  samp_desc.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
  samp_desc.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
  samp_desc.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
  ComPtr<ID3D11SamplerState> sampler;
  device->CreateSamplerState(&samp_desc, &sampler);

  D3D11_BUFFER_DESC cb_desc{};
  cb_desc.ByteWidth = sizeof(ShaderCB);
  cb_desc.Usage = D3D11_USAGE_DEFAULT;
  cb_desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
  ComPtr<ID3D11Buffer> cb;
  device->CreateBuffer(&cb_desc, nullptr, &cb);

  const uint32_t W = 512, H = 64;
  std::vector<uint8_t> src_pixels(W * H * 4);
  for (uint32_t y = 0; y < H; ++y) {
    for (uint32_t x = 0; x < W; ++x) {
      const size_t idx = (static_cast<size_t>(y) * W + x) * 4;
      if (y < 16) {
        // Grayscale ramp 0..255
        const uint8_t g = static_cast<uint8_t>((x * 255) / (W - 1));
        src_pixels[idx + 0] = g;
        src_pixels[idx + 1] = g;
        src_pixels[idx + 2] = g;
        src_pixels[idx + 3] = 255;
      } else if (y < 32) {
        // RGB color chart bars
        const uint32_t bar = (x * 6) / W;
        src_pixels[idx + 0] = (bar == 0 || bar == 3 || bar == 5) ? 220 : 20;
        src_pixels[idx + 1] = (bar == 1 || bar == 3 || bar == 4) ? 200 : 20;
        src_pixels[idx + 2] = (bar == 2 || bar == 4 || bar == 5) ? 240 : 20;
        src_pixels[idx + 3] = 255;
      } else {
        // Alpha pattern (0, 64, 128, 192, 255)
        const uint8_t a_vals[5] = {0, 64, 128, 192, 255};
        src_pixels[idx + 0] = 180;
        src_pixels[idx + 1] = 120;
        src_pixels[idx + 2] = 60;
        src_pixels[idx + 3] = a_vals[(x * 5) / W];
      }
    }
  }

  D3D11_TEXTURE2D_DESC tdesc{};
  tdesc.Width = W;
  tdesc.Height = H;
  tdesc.MipLevels = 1;
  tdesc.ArraySize = 1;
  tdesc.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS;
  tdesc.SampleDesc.Count = 1;
  tdesc.Usage = D3D11_USAGE_DEFAULT;
  tdesc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;

  D3D11_SUBRESOURCE_DATA sdata{src_pixels.data(), W * 4, 0};
  ComPtr<ID3D11Texture2D> src_tex, dst_tex;
  device->CreateTexture2D(&tdesc, &sdata, &src_tex);
  device->CreateTexture2D(&tdesc, nullptr, &dst_tex);

  D3D11_SHADER_RESOURCE_VIEW_DESC srv_desc{};
  srv_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
  srv_desc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
  srv_desc.Texture2D.MipLevels = 1;
  ComPtr<ID3D11ShaderResourceView> srv;
  device->CreateShaderResourceView(src_tex.Get(), &srv_desc, &srv);

  D3D11_RENDER_TARGET_VIEW_DESC rtv_desc{};
  rtv_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
  rtv_desc.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
  ComPtr<ID3D11RenderTargetView> rtv;
  device->CreateRenderTargetView(dst_tex.Get(), &rtv_desc, &rtv);

  D3D11_TEXTURE2D_DESC stag_desc = tdesc;
  stag_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  stag_desc.Usage = D3D11_USAGE_STAGING;
  stag_desc.BindFlags = 0;
  stag_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  ComPtr<ID3D11Texture2D> staging;
  device->CreateTexture2D(&stag_desc, nullptr, &staging);

  auto render_and_readback = [&](const ShaderCB& params, std::vector<uint8_t>& out) {
    ctx->UpdateSubresource(cb.Get(), 0, nullptr, &params, 0, 0);
    D3D11_VIEWPORT vp{0, 0, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f};
    ctx->RSSetViewports(1, &vp);
    ctx->OMSetRenderTargets(1, rtv.GetAddressOf(), nullptr);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->VSSetShader(vs.Get(), nullptr, 0);
    ctx->PSSetShader(ps.Get(), nullptr, 0);
    ctx->PSSetShaderResources(0, 1, srv.GetAddressOf());
    ctx->PSSetSamplers(0, 1, sampler.GetAddressOf());
    ctx->PSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ctx->Draw(3, 0);
    ctx->CopyResource(staging.Get(), dst_tex.Get());

    D3D11_MAPPED_SUBRESOURCE mapped{};
    ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped);
    out.resize(W * H * 4);
    for (uint32_t y = 0; y < H; ++y) {
      std::memcpy(&out[y * W * 4], static_cast<const uint8_t*>(mapped.pData) + y * mapped.RowPitch, W * 4);
    }
    ctx->Unmap(staging.Get(), 0);
  };

  // 1. Identity sRGB preservation (grayscale ramp + RGB chart + alpha)
  ShaderCB id_cb{{static_cast<float>(W), static_cast<float>(H)},
                 {static_cast<float>(W), static_cast<float>(H)},
                 {1.0f, 0.0f}, {0.0f, 1.0f}, {0.0f, 0.0f}, 0.0f, 1.0f};
  std::vector<uint8_t> out_id;
  render_and_readback(id_cb, out_id);

  int max_diff = 0;
  for (size_t i = 0; i < out_id.size(); ++i) {
    max_diff = std::max(max_diff, std::abs(static_cast<int>(out_id[i]) - static_cast<int>(src_pixels[i])));
  }
  std::cout << "[INFO] sRGB identity max channel diff: " << max_diff << " LSB\n";
  if (max_diff > 1) {
    std::cerr << "[FAIL] sRGB identity color/alpha mismatch > 1 LSB\n";
    return false;
  }

  // 2. Forced +200 px horizontal shift (Transparent border)
  ShaderCB shift_cb{{static_cast<float>(W), static_cast<float>(H)},
                    {static_cast<float>(W), static_cast<float>(H)},
                    {1.0f, 0.0f}, {0.0f, 1.0f}, {-200.0f, 0.0f}, 0.0f, 1.0f};
  std::vector<uint8_t> out_shift;
  render_and_readback(shift_cb, out_shift);
  for (uint32_t x = 0; x < 199; ++x) {
    const size_t idx = (10 * W + x) * 4;
    if (out_shift[idx + 3] != 0) {
      std::cerr << "[FAIL] Expected transparent border at x=" << x << "\n";
      return false;
    }
  }
  const size_t src_idx = (10 * W + 50) * 4;
  const size_t dst_idx = (10 * W + 250) * 4;
  if (std::abs(static_cast<int>(out_shift[dst_idx]) - static_cast<int>(src_pixels[src_idx])) > 1) {
    std::cerr << "[FAIL] Shifted pixel mismatch at x=250\n";
    return false;
  }

  // 3. Horizontal mirroring of asymmetric ramp + color bars + alpha (1x identity around center)
  FilterSettings s_mir{};
  s_mir.lock_position = false;
  s_mir.mirror_horizontal = true;
  const Transform t_mir = compute_baseline_transform(W, H, W, H, s_mir);
  ShaderCB mir_cb{{static_cast<float>(W), static_cast<float>(H)},
                  {static_cast<float>(W), static_cast<float>(H)},
                  {t_mir.inv_linear.m00, t_mir.inv_linear.m01},
                  {t_mir.inv_linear.m10, t_mir.inv_linear.m11},
                  {t_mir.inv_offset.x, t_mir.inv_offset.y},
                  0.0f, 1.0f};
  std::vector<uint8_t> out_mir;
  render_and_readback(mir_cb, out_mir);
  int mir_max_diff = 0;
  for (uint32_t y = 0; y < H; ++y) {
    for (uint32_t x = 0; x < W; ++x) {
      const size_t dst_i = (static_cast<size_t>(y) * W + x) * 4;
      const size_t src_i = (static_cast<size_t>(y) * W + (W - 1 - x)) * 4;
      for (int c = 0; c < 4; ++c) {
        mir_max_diff = std::max(mir_max_diff,
                                std::abs(static_cast<int>(out_mir[dst_i + c]) -
                                         static_cast<int>(src_pixels[src_i + c])));
      }
    }
  }
  if (mir_max_diff > 2) {
    std::cerr << "[FAIL] Mirrored asymmetric color/alpha mismatch: " << mir_max_diff << " LSB\n";
    return false;
  }

  std::cout << "[PASS] sRGB grayscale/RGB/alpha preservation, +200px shift & horizontal mirror (max diff="
            << mir_max_diff << " LSB)\n";
  return true;
}

bool run_typeless_rejection_test(ID3D11Device* device, const MaxineSdkLoader& loader) {
  D3D11_TEXTURE2D_DESC desc{};
  desc.Width = 640;
  desc.Height = 360;
  desc.MipLevels = 1;
  desc.ArraySize = 1;
  desc.Format = DXGI_FORMAT_B8G8R8A8_TYPELESS;
  desc.SampleDesc.Count = 1;
  desc.Usage = D3D11_USAGE_DEFAULT;
  desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;

  ComPtr<ID3D11Texture2D> typeless_tex;
  if (FAILED(device->CreateTexture2D(&desc, nullptr, &typeless_tex))) return false;

  D3D11CudaInterop interop;
  LandmarkTracker tracker;
  std::string err;
  if (!tracker.ensure_initialized(loader, 68, false, &err)) return false;

  const bool ok = interop.transfer_texture_to_bgr(loader, typeless_tex.Get(), 640, 360, tracker.stream(), &err);
  if (ok) {
    std::cerr << "[FAIL] Expected _TYPELESS texture to be rejected\n";
    return false;
  }
  std::cout << "[PASS] _TYPELESS texture cleanly rejected: " << err << "\n";
  return true;
}

bool run_landmark_test(const MaxineSdkLoader& loader,
                       ID3D11Texture2D* tex,
                       uint32_t det_w,
                       uint32_t det_h,
                       uint32_t src_w,
                       uint32_t src_h,
                       int landmark_count) {
  D3D11CudaInterop interop;
  LandmarkTracker tracker;
  std::string err;

  if (!tracker.ensure_initialized(loader, landmark_count, false, &err)) {
    std::cerr << "[FAIL] LandmarkTracker(" << landmark_count << ") init failed: " << err << "\n";
    return false;
  }

  for (int iter = 0; iter < 2; ++iter) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!interop.transfer_texture_to_bgr(loader, tex, det_w, det_h, tracker.stream(), &err)) {
      std::cerr << "[FAIL] D3D11CudaInterop failed: " << err << "\n";
      return false;
    }

    FaceSample sample{};
    const FrameKey fk{1, static_cast<uint64_t>(iter + 1), src_w, src_h};
    if (!tracker.run(interop.bgr_image(), src_w, src_h, fk, iter * 16'666'667LL, sample, &err)) {
      std::cerr << "[FAIL] LandmarkTracker run failed: " << err << "\n";
      return false;
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (iter == 1) {
      std::cout << "[INFO] " << landmark_count << "-pt (" << det_w << "x" << det_h << " -> "
                << src_w << "x" << src_h << "): " << ms << " ms, valid=" << sample.valid
                << ", faces=" << sample.detected_faces << ", quality=" << sample.quality << "\n";

      if (!sample.valid || sample.landmarks_px.size() != static_cast<size_t>(landmark_count)) {
        std::cerr << "[FAIL] Invalid sample or landmark count mismatch\n";
        return false;
      }

      const Geometry geom = extract_face_geometry(sample, TrackingAnchor::WeightedLandmarks, 0.15f);
      if (!geom.valid || !geom.position_valid || !geom.scale_valid || !geom.rotation_valid ||
          !std::isfinite(geom.anchor_px.x) || !std::isfinite(geom.anchor_px.y)) {
        std::cerr << "[FAIL] Geometry extraction failed\n";
        return false;
      }

      constexpr float kRadToDeg = 180.0f / 3.14159265f;
      std::cout << "[INFO] " << landmark_count << "-pt pose ypr=("
                << (geom.yaw_rad * kRadToDeg) << "," << (geom.pitch_rad * kRadToDeg) << ","
                << (geom.roll_rad * kRadToDeg) << ") deg, residual=" << geom.fitting_residual
                << ", size_px=" << geom.size_px << "\n";

      FilterSettings s{};
      const Transform xform = compute_transform(src_w, src_h, src_w, src_h, s, geom.anchor_px, true,
                                                1.0f, false, 0.0f, false);
      if (!xform.valid) return false;

      const float mapped_x = xform.linear.m00 * geom.anchor_px.x +
                             xform.linear.m01 * geom.anchor_px.y + xform.translation.x;
      const float mapped_y = xform.linear.m10 * geom.anchor_px.x +
                             xform.linear.m11 * geom.anchor_px.y + xform.translation.y;
      if (std::abs(mapped_x - 0.5f * src_w) > 0.05f || std::abs(mapped_y - 0.5f * src_h) > 0.05f) {
        std::cerr << "[FAIL] Anchor not centered\n";
        return false;
      }
      std::cout << "[PASS] " << landmark_count << "-pt anchor=(" << geom.anchor_px.x << ","
                << geom.anchor_px.y << ") anchor_conf=" << geom.anchor_confidence
                << " -> centered=(" << mapped_x << "," << mapped_y << ")\n";

      // Verify mirrored transform keeps anchor pinned to centered and off-center targets
      FilterSettings s_mir{};
      s_mir.mirror_horizontal = true;
      s_mir.target_x = 0.30f;
      s_mir.target_y = 0.60f;
      const Transform xform_mir = compute_transform(src_w, src_h, src_w, src_h, s_mir,
                                                    geom.anchor_px, true, 1.0f, false, 0.0f, false);
      const float mx = xform_mir.linear.m00 * geom.anchor_px.x +
                       xform_mir.linear.m01 * geom.anchor_px.y + xform_mir.translation.x;
      const float my = xform_mir.linear.m10 * geom.anchor_px.x +
                       xform_mir.linear.m11 * geom.anchor_px.y + xform_mir.translation.y;
      if (std::abs(mx - 0.30f * src_w) > 0.05f || std::abs(my - 0.60f * src_h) > 0.05f) {
        std::cerr << "[FAIL] Mirrored off-center anchor mismatch\n";
        return false;
      }
    }
  }
  return true;
}

bool run_blank_frame_failure_test(ID3D11Device* device, const MaxineSdkLoader& loader) {
  const uint32_t w = 640, h = 360;
  std::vector<uint8_t> zeros(w * h * 4, 0);
  D3D11_TEXTURE2D_DESC desc{};
  desc.Width = w;
  desc.Height = h;
  desc.MipLevels = 1;
  desc.ArraySize = 1;
  desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
  desc.SampleDesc.Count = 1;
  desc.Usage = D3D11_USAGE_DEFAULT;
  desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
  D3D11_SUBRESOURCE_DATA init{zeros.data(), w * 4, 0};

  ComPtr<ID3D11Texture2D> blank_tex;
  if (FAILED(device->CreateTexture2D(&desc, &init, &blank_tex))) return false;

  D3D11CudaInterop interop;
  LandmarkTracker tracker;
  std::string err;
  if (!tracker.ensure_initialized(loader, 68, false, &err)) return false;
  if (!interop.transfer_texture_to_bgr(loader, blank_tex.Get(), w, h, tracker.stream(), &err)) return false;

  FaceSample sample{};
  if (!tracker.run(interop.bgr_image(), 1920, 1080, {1, 1, 1920, 1080}, 0, sample, &err)) {
    std::cerr << "[FAIL] Blank frame NvAR_Run crashed/errored: " << err << "\n";
    return false;
  }
  if (sample.valid) {
    std::cerr << "[FAIL] Blank frame unexpectedly reported valid face\n";
    return false;
  }
  std::cout << "[PASS] Blank frame gracefully reported no valid face (quality=" << sample.quality << ")\n";
  return true;
}

bool run_landmark_model_switch_test(const MaxineSdkLoader& loader,
                                    ID3D11Texture2D* tex,
                                    uint32_t w,
                                    uint32_t h) {
  D3D11CudaInterop interop;
  LandmarkTracker tracker;
  std::string err;

  const int sequence[3] = {68, 126, 68};
  Vec2 first_anchor{};
  for (int step = 0; step < 3; ++step) {
    const int req_lm = sequence[step];
    if (!tracker.ensure_initialized(loader, req_lm, false, &err)) {
      std::cerr << "[FAIL] Model switch step " << step << " (" << req_lm
                << "-pt) init failed: " << err << "\n";
      return false;
    }
    if (!interop.transfer_texture_to_bgr(loader, tex, w, h, tracker.stream(), &err)) {
      std::cerr << "[FAIL] Model switch step " << step << " interop failed: " << err << "\n";
      return false;
    }
    FaceSample sample{};
    const FrameKey fk{static_cast<uint64_t>(step + 1), 1, w, h};
    if (!tracker.run(interop.bgr_image(), w, h, fk, step * 16'666'667LL, sample, &err)) {
      std::cerr << "[FAIL] Model switch step " << step << " run failed: " << err << "\n";
      return false;
    }
    if (!sample.valid || sample.landmarks_px.size() != static_cast<size_t>(req_lm)) {
      std::cerr << "[FAIL] Model switch step " << step << " expected " << req_lm
                << " landmarks, got " << sample.landmarks_px.size() << "\n";
      return false;
    }
    const Geometry geom = extract_face_geometry(sample, TrackingAnchor::WeightedLandmarks, 0.15f);
    if (!geom.valid || !geom.position_valid || !std::isfinite(geom.anchor_px.x) ||
        !std::isfinite(geom.anchor_px.y) || !std::isfinite(geom.size_px) ||
        !std::isfinite(geom.roll_rad)) {
      std::cerr << "[FAIL] Model switch step " << step << " invalid geometry\n";
      return false;
    }
    if (step == 0) {
      first_anchor = geom.anchor_px;
    } else if (step == 1) {
      const float dx = std::abs(geom.anchor_px.x - first_anchor.x);
      const float dy = std::abs(geom.anchor_px.y - first_anchor.y);
      if (dx > 12.0f || dy > 12.0f) {
        std::cerr << "[FAIL] Model switch 68->126 anchor diverged by (" << dx << "," << dy << ") px\n";
        return false;
      }
    }
  }
  tracker.release();
  std::cout << "[PASS] Live single-tracker model switch 68 -> 126 -> 68 succeeded\n";
  return true;
}

bool run_fx_gpu_render_and_benchmark(ID3D11Device* device,
                                     ID3D11DeviceContext* ctx,
                                     const MaxineSdkLoader& loader,
                                     ID3D11Texture2D* sample_tex,
                                     uint32_t sample_w,
                                     uint32_t sample_h) {
  struct alignas(16) ReshapeCB {
    float source_size[2];
    float output_size[2];
    float inv_row0[2];
    float inv_row1[2];
    float inv_offset[2];
    float border_alpha;
    float multiplier;
    float fx_flags[4];
    float fx_eye_r_cr[4];
    float fx_eye_r_ax[4];
    float fx_eye_l_cr[4];
    float fx_eye_l_ax[4];
    float fx_nose_cr[4];
    float fx_nose_ax[4];
    float fx_nose_v[4];
    float fx_c0_cr[4];
    float fx_c0_du[4];
    float fx_c1_cr[4];
    float fx_c1_du[4];
    float fx_c2_cr[4];
    float fx_c2_du[4];
    float fx_c3_cr[4];
    float fx_c3_du[4];
    float fx_contour_v[4];
  };

  const char* hlsl = R"(
    Texture2D image : register(t0);
    SamplerState linear_clamp_sampler : register(s0);
    cbuffer Params : register(b0) {
      float2 source_size;
      float2 output_size;
      float2 inv_row0;
      float2 inv_row1;
      float2 inv_offset;
      float border_alpha;
      float multiplier;
      float4 fx_flags;
      float4 fx_eye_r_cr;
      float4 fx_eye_r_ax;
      float4 fx_eye_l_cr;
      float4 fx_eye_l_ax;
      float4 fx_nose_cr;
      float4 fx_nose_ax;
      float4 fx_nose_v;
      float4 fx_c0_cr;
      float4 fx_c0_du;
      float4 fx_c1_cr;
      float4 fx_c1_du;
      float4 fx_c2_cr;
      float4 fx_c2_du;
      float4 fx_c3_cr;
      float4 fx_c3_du;
      float4 fx_contour_v;
    };
    struct VSOut {
      float4 pos : SV_Position;
      float2 uv : TEXCOORD0;
    };
    VSOut VSMain(uint id : SV_VertexID) {
      VSOut o;
      float2 uv = float2((id << 1) & 2, id & 2);
      o.uv = uv;
      o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
      return o;
    }
    float2 ApplyEyeInverse(float2 p, float4 cr, float4 ax) {
      if (abs(ax.z) <= 0.001) return p;
      float2 d = p - cr.xy;
      float2 u = ax.xy;
      float2 v = float2(-u.y, u.x);
      float lx = dot(d, u), ly = dot(d, v);
      float nx = lx / max(cr.z, 1.0), ny = ly / max(cr.w, 1.0);
      float r2 = nx * nx + ny * ny;
      if (r2 >= 1.0) return p;
      float t = 1.0 - r2;
      float s = exp(-ax.z * (t * t));
      return cr.xy + u * (lx * s) + v * (ly * s);
    }
    float2 ApplyNoseInverse(float2 p, float4 cr, float4 ax, float2 v) {
      float2 d = p - cr.xy;
      float2 u = ax.xy;
      float lx = dot(d, u), ly = dot(d, v);
      float nx = lx / max(cr.z, 1.0), ny = ly / max(cr.w, 1.0);
      float r2 = nx * nx + ny * ny;
      if (r2 >= 1.0) return p;
      float t = 1.0 - r2;
      float w = t * t;
      return cr.xy + u * (lx * exp(-ax.z * w)) + v * (ly * exp(-ax.w * w));
    }
    float2 ApplyContourInverse(float2 p, float4 cr, float4 du, float2 v) {
      if (dot(du.xy, du.xy) <= 0.0001) return p;
      float2 d = p - cr.xy;
      float2 u = du.zw;
      float lx = dot(d, u), ly = dot(d, v);
      float nx = lx / max(cr.z, 1.0), ny = ly / max(cr.w, 1.0);
      float r2 = nx * nx + ny * ny;
      if (r2 >= 1.0) return p;
      float t = 1.0 - r2;
      return p + du.xy * (t * t);
    }
    float4 PSBase(VSOut v_in) : SV_Target {
      float2 out_px = v_in.uv * output_size;
      float2 src_px = float2(dot(inv_row0, out_px), dot(inv_row1, out_px)) + inv_offset;
      float2 uv = src_px / source_size;
      if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0)
        return float4(0.0, 0.0, 0.0, border_alpha);
      float4 rgba = image.Sample(linear_clamp_sampler, uv);
      return float4(rgba.rgb * multiplier, rgba.a);
    }
    float4 PSReshape(VSOut v_in) : SV_Target {
      float2 out_px = v_in.uv * output_size;
      float2 src_px = float2(dot(inv_row0, out_px), dot(inv_row1, out_px)) + inv_offset;
      if (src_px.x < 0.0 || src_px.x > source_size.x || src_px.y < 0.0 || src_px.y > source_size.y)
        return float4(0.0, 0.0, 0.0, border_alpha);
      if (fx_flags.z > 0.5) {
        float2 cv = fx_contour_v.xy;
        src_px = ApplyContourInverse(src_px, fx_c0_cr, fx_c0_du, cv);
        src_px = ApplyContourInverse(src_px, fx_c1_cr, fx_c1_du, cv);
        src_px = ApplyContourInverse(src_px, fx_c2_cr, fx_c2_du, cv);
        src_px = ApplyContourInverse(src_px, fx_c3_cr, fx_c3_du, cv);
      }
      if (fx_flags.y > 0.5)
        src_px = ApplyNoseInverse(src_px, fx_nose_cr, fx_nose_ax, fx_nose_v.xy);
      if (fx_flags.x > 0.5) {
        src_px = ApplyEyeInverse(src_px, fx_eye_r_cr, fx_eye_r_ax);
        src_px = ApplyEyeInverse(src_px, fx_eye_l_cr, fx_eye_l_ax);
      }
      float2 uv = src_px / source_size;
      if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0)
        return float4(0.0, 0.0, 0.0, border_alpha);
      float4 rgba = image.Sample(linear_clamp_sampler, uv);
      return float4(rgba.rgb * multiplier, rgba.a);
    }
  )";

  ComPtr<ID3DBlob> vs_blob, ps_base_blob, ps_resh_blob, err_blob;
  if (FAILED(D3DCompile(hlsl, std::strlen(hlsl), nullptr, nullptr, nullptr, "VSMain", "vs_5_0", 0, 0, &vs_blob, &err_blob)) ||
      FAILED(D3DCompile(hlsl, std::strlen(hlsl), nullptr, nullptr, nullptr, "PSBase", "ps_5_0", 0, 0, &ps_base_blob, &err_blob)) ||
      FAILED(D3DCompile(hlsl, std::strlen(hlsl), nullptr, nullptr, nullptr, "PSReshape", "ps_5_0", 0, 0, &ps_resh_blob, &err_blob))) {
    std::cerr << "[FAIL] FX shader compile failed\n";
    return false;
  }

  ComPtr<ID3D11VertexShader> vs;
  ComPtr<ID3D11PixelShader> ps_base, ps_resh;
  device->CreateVertexShader(vs_blob->GetBufferPointer(), vs_blob->GetBufferSize(), nullptr, &vs);
  device->CreatePixelShader(ps_base_blob->GetBufferPointer(), ps_base_blob->GetBufferSize(), nullptr, &ps_base);
  device->CreatePixelShader(ps_resh_blob->GetBufferPointer(), ps_resh_blob->GetBufferSize(), nullptr, &ps_resh);

  D3D11_SAMPLER_DESC samp_desc{};
  samp_desc.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
  samp_desc.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
  samp_desc.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
  samp_desc.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
  ComPtr<ID3D11SamplerState> sampler;
  device->CreateSamplerState(&samp_desc, &sampler);

  D3D11_BUFFER_DESC cb_desc{};
  cb_desc.ByteWidth = sizeof(ReshapeCB);
  cb_desc.Usage = D3D11_USAGE_DEFAULT;
  cb_desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
  ComPtr<ID3D11Buffer> cb;
  device->CreateBuffer(&cb_desc, nullptr, &cb);

  D3D11CudaInterop interop;
  LandmarkTracker tracker;
  std::string err;
  if (!tracker.ensure_initialized(loader, 68, false, &err)) return false;
  if (!interop.transfer_texture_to_bgr(loader, sample_tex, sample_w, sample_h, tracker.stream(), &err)) return false;
  FaceSample real_sample{};
  if (!tracker.run(interop.bgr_image(), sample_w, sample_h, {1, 1, sample_w, sample_h}, 0, real_sample, &err)) return false;
  const auto t_inf0 = std::chrono::steady_clock::now();
  if (!tracker.run(interop.bgr_image(), sample_w, sample_h, {1, 2, sample_w, sample_h}, 16'666'667LL, real_sample, &err)) return false;
  const double warm_infer_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_inf0).count();

  const uint32_t W = 1920, H = 1080;
  FaceSample sample_1080 = real_sample;
  const float sx_1080 = static_cast<float>(W) / static_cast<float>(sample_w);
  const float sy_1080 = static_cast<float>(H) / static_cast<float>(sample_h);
  for (auto& pt : sample_1080.landmarks_px) {
    pt.x *= sx_1080;
    pt.y *= sy_1080;
  }
  sample_1080.box_px.x *= sx_1080;
  sample_1080.box_px.y *= sy_1080;
  sample_1080.box_px.width *= sx_1080;
  sample_1080.box_px.height *= sy_1080;

  std::vector<uint8_t> src_px(static_cast<size_t>(W) * H * 4);
  for (uint32_t y = 0; y < H; ++y) {
    for (uint32_t x = 0; x < W; ++x) {
      const size_t i = (static_cast<size_t>(y) * W + x) * 4;
      const bool chk = (((x / 32) + (y / 32)) % 2) == 0;
      src_px[i + 0] = chk ? 210 : 40;
      src_px[i + 1] = static_cast<uint8_t>((x * 255) / (W - 1));
      src_px[i + 2] = static_cast<uint8_t>((y * 255) / (H - 1));
      src_px[i + 3] = 255;
    }
  }

  D3D11_TEXTURE2D_DESC tdesc{};
  tdesc.Width = W;
  tdesc.Height = H;
  tdesc.MipLevels = 1;
  tdesc.ArraySize = 1;
  tdesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
  tdesc.SampleDesc.Count = 1;
  tdesc.Usage = D3D11_USAGE_DEFAULT;
  tdesc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
  D3D11_SUBRESOURCE_DATA sdata{src_px.data(), W * 4, 0};
  ComPtr<ID3D11Texture2D> src_tex, dst_tex;
  device->CreateTexture2D(&tdesc, &sdata, &src_tex);
  device->CreateTexture2D(&tdesc, nullptr, &dst_tex);

  D3D11_SHADER_RESOURCE_VIEW_DESC srv_d{};
  srv_d.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
  srv_d.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
  srv_d.Texture2D.MipLevels = 1;
  ComPtr<ID3D11ShaderResourceView> srv;
  device->CreateShaderResourceView(src_tex.Get(), &srv_d, &srv);

  D3D11_RENDER_TARGET_VIEW_DESC rtv_d{};
  rtv_d.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
  rtv_d.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
  ComPtr<ID3D11RenderTargetView> rtv;
  device->CreateRenderTargetView(dst_tex.Get(), &rtv_d, &rtv);

  D3D11_TEXTURE2D_DESC stag_d = tdesc;
  stag_d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  stag_d.Usage = D3D11_USAGE_STAGING;
  stag_d.BindFlags = 0;
  stag_d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  ComPtr<ID3D11Texture2D> staging;
  device->CreateTexture2D(&stag_d, nullptr, &staging);

  D3D11_QUERY_DESC q_disj{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
  D3D11_QUERY_DESC q_ts{D3D11_QUERY_TIMESTAMP, 0};
  ComPtr<ID3D11Query> qd, qt0, qt1;
  device->CreateQuery(&q_disj, &qd);
  device->CreateQuery(&q_ts, &qt0);
  device->CreateQuery(&q_ts, &qt1);

  FaceTrackingFrame tf{};
  tf.frame_id = 1;
  tf.source_width = W;
  tf.source_height = H;
  tf.faces.resize(1);
  tf.faces[0].sample = &sample_1080;
  tf.faces[0].geometry = extract_face_geometry(sample_1080, TrackingAnchor::WeightedLandmarks);
  tf.faces[0].semantic = extract_semantic_landmarks(sample_1080);
  tf.faces[0].landmarks_valid = tf.faces[0].semantic.valid;
  tf.faces[0].pose_valid = sample_1080.pose.has_value();

  auto fill_cb = [&](const ReshapeShaderParams& rp, const Transform& xf) {
    ReshapeCB p{};
    p.source_size[0] = static_cast<float>(W);
    p.source_size[1] = static_cast<float>(H);
    p.output_size[0] = static_cast<float>(W);
    p.output_size[1] = static_cast<float>(H);
    p.inv_row0[0] = xf.inv_linear.m00; p.inv_row0[1] = xf.inv_linear.m01;
    p.inv_row1[0] = xf.inv_linear.m10; p.inv_row1[1] = xf.inv_linear.m11;
    p.inv_offset[0] = xf.inv_offset.x; p.inv_offset[1] = xf.inv_offset.y;
    p.border_alpha = 0.0f;
    p.multiplier = 1.0f;
    p.fx_flags[0] = rp.eyes_active ? 1.0f : 0.0f;
    p.fx_flags[1] = rp.nose_active ? 1.0f : 0.0f;
    p.fx_flags[2] = rp.face_width_active ? 1.0f : 0.0f;
    p.fx_eye_r_cr[0] = rp.right_eye.center_px.x; p.fx_eye_r_cr[1] = rp.right_eye.center_px.y;
    p.fx_eye_r_cr[2] = rp.right_eye.radius_x; p.fx_eye_r_cr[3] = rp.right_eye.radius_y;
    p.fx_eye_r_ax[0] = rp.right_eye.u_axis.x; p.fx_eye_r_ax[1] = rp.right_eye.u_axis.y;
    p.fx_eye_r_ax[2] = rp.right_eye.active ? rp.right_eye.log_gain : 0.0f;
    p.fx_eye_l_cr[0] = rp.left_eye.center_px.x; p.fx_eye_l_cr[1] = rp.left_eye.center_px.y;
    p.fx_eye_l_cr[2] = rp.left_eye.radius_x; p.fx_eye_l_cr[3] = rp.left_eye.radius_y;
    p.fx_eye_l_ax[0] = rp.left_eye.u_axis.x; p.fx_eye_l_ax[1] = rp.left_eye.u_axis.y;
    p.fx_eye_l_ax[2] = rp.left_eye.active ? rp.left_eye.log_gain : 0.0f;
    p.fx_nose_cr[0] = rp.nose.center_px.x; p.fx_nose_cr[1] = rp.nose.center_px.y;
    p.fx_nose_cr[2] = rp.nose.radius_x; p.fx_nose_cr[3] = rp.nose.radius_y;
    p.fx_nose_ax[0] = rp.nose.u_axis.x; p.fx_nose_ax[1] = rp.nose.u_axis.y;
    p.fx_nose_ax[2] = rp.nose.active ? rp.nose.log_gain_x : 0.0f;
    p.fx_nose_ax[3] = rp.nose.active ? rp.nose.log_gain_y : 0.0f;
    p.fx_nose_v[0] = rp.nose.v_axis.x; p.fx_nose_v[1] = rp.nose.v_axis.y;
    auto copy_cz = [](float* cr_dst, float* du_dst, const ContourWarpZone& z) {
      cr_dst[0] = z.center_px.x; cr_dst[1] = z.center_px.y; cr_dst[2] = z.radius_x; cr_dst[3] = z.radius_y;
      du_dst[0] = z.active ? z.inv_disp_px.x : 0.0f;
      du_dst[1] = z.active ? z.inv_disp_px.y : 0.0f;
      du_dst[2] = z.u_axis.x; du_dst[3] = z.u_axis.y;
    };
    copy_cz(p.fx_c0_cr, p.fx_c0_du, rp.contour_zones[0]);
    copy_cz(p.fx_c1_cr, p.fx_c1_du, rp.contour_zones[1]);
    copy_cz(p.fx_c2_cr, p.fx_c2_du, rp.contour_zones[2]);
    copy_cz(p.fx_c3_cr, p.fx_c3_du, rp.contour_zones[3]);
    p.fx_contour_v[0] = rp.contour_zones[0].v_axis.x;
    p.fx_contour_v[1] = rp.contour_zones[0].v_axis.y;
    return p;
  };

  auto render_timed = [&](ID3D11PixelShader* ps_use, const ReshapeCB& p, double& out_gpu_ms, std::vector<uint8_t>* out_rb) {
    ctx->UpdateSubresource(cb.Get(), 0, nullptr, &p, 0, 0);
    D3D11_VIEWPORT vp{0, 0, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f};
    ctx->RSSetViewports(1, &vp);
    ctx->OMSetRenderTargets(1, rtv.GetAddressOf(), nullptr);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->VSSetShader(vs.Get(), nullptr, 0);
    ctx->PSSetShader(ps_use, nullptr, 0);
    ctx->PSSetShaderResources(0, 1, srv.GetAddressOf());
    ctx->PSSetSamplers(0, 1, sampler.GetAddressOf());
    ctx->PSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ctx->Draw(3, 0);
    ctx->Flush();

    double sum_ms = 0.0;
    constexpr int kIters = 10;
    for (int it = 0; it < kIters; ++it) {
      ctx->Begin(qd.Get());
      ctx->End(qt0.Get());
      ctx->Draw(3, 0);
      ctx->End(qt1.Get());
      ctx->End(qd.Get());
      D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disj{};
      while (ctx->GetData(qd.Get(), &disj, sizeof(disj), 0) == S_FALSE) {}
      UINT64 t0 = 0, t1 = 0;
      while (ctx->GetData(qt0.Get(), &t0, sizeof(t0), 0) == S_FALSE) {}
      while (ctx->GetData(qt1.Get(), &t1, sizeof(t1), 0) == S_FALSE) {}
      if (!disj.Disjoint && disj.Frequency > 0) {
        sum_ms += static_cast<double>(t1 - t0) * 1000.0 / static_cast<double>(disj.Frequency);
      }
    }
    out_gpu_ms = sum_ms / kIters;

    if (out_rb) {
      ctx->CopyResource(staging.Get(), dst_tex.Get());
      D3D11_MAPPED_SUBRESOURCE mapped{};
      ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped);
      out_rb->resize(static_cast<size_t>(W) * H * 4);
      for (uint32_t y = 0; y < H; ++y) {
        std::memcpy(&(*out_rb)[static_cast<size_t>(y) * W * 4],
                    static_cast<const uint8_t*>(mapped.pData) + static_cast<size_t>(y) * mapped.RowPitch,
                    W * 4);
      }
      ctx->Unmap(staging.Get(), 0);
    }
  };

  EffectStack stack;
  FilterSettings s_neut{};
  s_neut.fx_reshape_enabled = true;
  stack.update(tf, {16'666'667LL, 1.0f / 60.0f, 1, 1}, s_neut);
  const Transform xf_id = compute_baseline_transform(W, H, W, H, s_neut);
  double ms_base = 0.0, ms_neut = 0.0;
  std::vector<uint8_t> rb_base, rb_neut;
  render_timed(ps_base.Get(), fill_cb(stack.reshape_params(), xf_id), ms_base, &rb_base);
  render_timed(ps_resh.Get(), fill_cb(stack.reshape_params(), xf_id), ms_neut, &rb_neut);
  int neut_diff = 0;
  for (size_t i = 0; i < rb_base.size(); ++i) {
    neut_diff = std::max(neut_diff, std::abs(static_cast<int>(rb_base[i]) - static_cast<int>(rb_neut[i])));
  }
  if (neut_diff > 0) {
    std::cerr << "[FAIL] FX neutral output differs from baseline by " << neut_diff << " LSB\n";
    return false;
  }

  struct BenchCfg {
    const char* name;
    float eye, nose, face;
    bool stab;
  };
  constexpr std::array<BenchCfg, 6> kCfgs = {{
      {"Effects Disabled (Draw)", 0.0f, 0.0f, 0.0f, false},
      {"Eye Deformation (FX1)", 0.80f, 0.0f, 0.0f, false},
      {"Nose Deformation (FX2)", 0.0f, -0.75f, 0.0f, false},
      {"Face Slimming (FX3)", 0.0f, 0.0f, -0.85f, false},
      {"All Three Effects (FX1-FX3)", 0.80f, -0.75f, -0.85f, false},
      {"All Effects + Stabilization", 0.80f, -0.75f, -0.85f, true},
  }};

  std::cout << "\n[FX_BENCH] === 1080p GPU Rendering & Inference Comparison (RTX 4070 SUPER) ===\n";
  std::cout << "[FX_BENCH] Maxine 68-pt warm inference=" << warm_infer_ms << " ms\n";
  for (const auto& c : kCfgs) {
    FilterSettings sc{};
    sc.fx_reshape_enabled = (c.eye != 0.0f || c.nose != 0.0f || c.face != 0.0f);
    sc.fx_eye_size = c.eye;
    sc.fx_nose_size = c.nose;
    sc.fx_face_width = c.face;
    stack.reset();
    stack.update(tf, {16'666'667LL, 1.0f / 60.0f, 1, 1}, sc);
    const Transform xf = c.stab
                             ? compute_transform(W, H, W, H, sc, tf.faces[0].geometry.anchor_px,
                                                 true, 1.05f, false, 0.05f, false)
                             : xf_id;
    double gpu_ms = 0.0;
    std::vector<uint8_t> rb;
    ID3D11PixelShader* ps_use = stack.reshape_params().active ? ps_resh.Get() : ps_base.Get();
    render_timed(ps_use, fill_cb(stack.reshape_params(), xf), gpu_ms, &rb);

    if (!c.stab && stack.reshape_params().active) {
      int bg_diff = 0;
      for (uint32_t y = 0; y < 64; ++y) {
        for (uint32_t x = 0; x < 64; ++x) {
          const size_t i = (static_cast<size_t>(y) * W + x) * 4;
          for (int ch = 0; ch < 4; ++ch) {
            bg_diff = std::max(bg_diff, std::abs(static_cast<int>(rb[i + ch]) - static_cast<int>(rb_base[i + ch])));
          }
        }
      }
      if (bg_diff > 0) {
        std::cerr << "[FAIL] " << c.name << " disturbed top-left background by " << bg_diff << " LSB\n";
        return false;
      }
    }
    std::cout << "[FX_BENCH] " << c.name << " | infer=" << warm_infer_ms
              << " ms | effect_cpu=" << stack.diagnostics().update_ms
              << " ms | gpu_shader=" << gpu_ms << " ms\n";
  }

  std::cout << "[PASS] FX1-FX3 GPU shader neutral=0 LSB, background preserved, all modes verified\n";
  tracker.release();
  return true;
}

bool run_all_sample_images_geometry_benchmark(ID3D11Device* device, const MaxineSdkLoader& loader) {
  const std::filesystem::path res_dir =
      std::filesystem::path(FACE_LOCK_SOURCE_DIR) / "third_party" / "maxine" / "resources";
  constexpr std::array<const char*, 7> kImages = {
      "ar_001.png", "ar_002.png", "ar_003.png", "ar_004.png", "ar_005.png", "ar_006.png", "ar_007.png"};
  constexpr std::array<StabilizationGeometry, 4> kModes = {
      StabilizationGeometry::Rigid10,
      StabilizationGeometry::ExtendedRigid,
      StabilizationGeometry::AdaptiveFullFace,
      StabilizationGeometry::FullFaceExperimental,
  };

  std::cout << "\n[GPU_BENCH] === Real Image Geometry Benchmark (ar_001..ar_007, 68-pt & 126-pt) ===\n";
  for (int lm : {68, 126}) {
    LandmarkTracker tracker;
    D3D11CudaInterop interop;
    std::string err;
    if (!tracker.ensure_initialized(loader, lm, false, &err)) {
      std::cerr << "[FAIL] Benchmark init(" << lm << ") failed: " << err << "\n";
      return false;
    }

    uint64_t tick = 1;
    for (const char* name : kImages) {
      const auto img_path = res_dir / name;
      uint32_t iw = 0, ih = 0;
      std::vector<uint8_t> px;
      if (!load_png_bgra(img_path.wstring(), iw, ih, px)) continue;

      D3D11_TEXTURE2D_DESC desc{};
      desc.Width = iw;
      desc.Height = ih;
      desc.MipLevels = 1;
      desc.ArraySize = 1;
      desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
      desc.SampleDesc.Count = 1;
      desc.Usage = D3D11_USAGE_DEFAULT;
      desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
      D3D11_SUBRESOURCE_DATA init_data{px.data(), iw * 4, 0};
      ComPtr<ID3D11Texture2D> itex;
      if (FAILED(device->CreateTexture2D(&desc, &init_data, &itex))) continue;
      if (!interop.transfer_texture_to_bgr(loader, itex.Get(), iw, ih, tracker.stream(), &err)) continue;

      const auto t0 = std::chrono::steady_clock::now();
      FaceSample sample{};
      if (!tracker.run(interop.bgr_image(), iw, ih, {1, tick++, iw, ih}, 0, sample, &err) ||
          !sample.valid) {
        std::cout << "[GPU_BENCH] " << lm << "-pt " << name << ": no face detected\n";
        continue;
      }
      const double infer_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

      float rigid_size = 0.0f;
      Vec2 rigid_anchor{};
      for (auto mode : kModes) {
        const Geometry g = extract_face_geometry(sample, TrackingAnchor::WeightedLandmarks, 0.15f, mode);
        if (!g.valid) {
          std::cerr << "[FAIL] " << lm << "-pt " << name << " mode=" << to_string(mode) << " invalid\n";
          return false;
        }
        if (mode == StabilizationGeometry::Rigid10) {
          rigid_size = g.size_px;
          rigid_anchor = g.anchor_px;
        }
        const float scl_diff_pct =
            (rigid_size > 1.0f) ? (std::abs(g.size_px - rigid_size) / rigid_size * 100.0f) : 0.0f;
        const float anc_diff_px = std::hypot(g.anchor_px.x - rigid_anchor.x, g.anchor_px.y - rigid_anchor.y);
        std::cout << "[GPU_BENCH] " << lm << "-pt " << name << " " << to_string(mode)
                  << " infer=" << infer_ms << "ms geom=" << (g.geometry_ms * 1000.0) << "us"
                  << " val=" << g.valid_landmarks << " eff=" << g.effective_landmarks
                  << " rej=" << g.rejected_landmarks
                  << " res=" << g.fitting_residual
                  << " scl_diff=" << scl_diff_pct << "% anc_diff=" << anc_diff_px << "px\n";
      }
    }
    tracker.release();
  }
  return true;
}

} // namespace

int main() {
  CoInitializeEx(nullptr, COINIT_MULTITHREADED);

  auto& loader = MaxineSdkLoader::instance();
  if (!loader.initialize()) {
    std::cerr << "[FAIL] MaxineSdkLoader::initialize failed: "
              << loader.capabilities().status_message << "\n";
    CoUninitialize();
    return 1;
  }

  const auto& caps = loader.capabilities();
  std::cout << "[INFO] SDK Version: " << caps.sdk_version << "\n";

  const std::filesystem::path img_path =
      std::filesystem::path(FACE_LOCK_SOURCE_DIR) / "third_party" / "maxine" / "resources" / "ar_001.png";
  uint32_t w = 0, h = 0;
  std::vector<uint8_t> pixels;
  if (!load_png_bgra(img_path.wstring(), w, h, pixels)) {
    std::cerr << "[FAIL] Could not load test image\n";
    CoUninitialize();
    return 1;
  }

  ComPtr<IDXGIAdapter1> adapter = find_nvidia_adapter();
  if (!adapter) {
    std::cerr << "[FAIL] No NVIDIA DXGI adapter found\n";
    CoUninitialize();
    return 1;
  }

  ComPtr<ID3D11Device> device;
  ComPtr<ID3D11DeviceContext> ctx;
  const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
  if (FAILED(D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0,
                               levels, 2, D3D11_SDK_VERSION, &device, nullptr, &ctx))) {
    std::cerr << "[FAIL] D3D11CreateDevice failed\n";
    CoUninitialize();
    return 1;
  }

  D3D11_TEXTURE2D_DESC desc{};
  desc.Width = w;
  desc.Height = h;
  desc.MipLevels = 1;
  desc.ArraySize = 1;
  desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
  desc.SampleDesc.Count = 1;
  desc.Usage = D3D11_USAGE_DEFAULT;
  desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
  D3D11_SUBRESOURCE_DATA init_data{pixels.data(), w * 4, 0};

  ComPtr<ID3D11Texture2D> tex;
  if (FAILED(device->CreateTexture2D(&desc, &init_data, &tex))) {
    std::cerr << "[FAIL] CreateTexture2D failed\n";
    CoUninitialize();
    return 1;
  }

  const bool ok_srgb = run_srgb_shader_preservation_tests(device.Get(), ctx.Get());
  const bool ok_typeless = run_typeless_rejection_test(device.Get(), loader);
  const bool ok68 = run_landmark_test(loader, tex.Get(), w, h, w, h, 68);
  const bool ok126 = run_landmark_test(loader, tex.Get(), w, h, w, h, 126);
  const bool ok_switch = run_landmark_model_switch_test(loader, tex.Get(), w, h);
  const bool ok_fx = run_fx_gpu_render_and_benchmark(device.Get(), ctx.Get(), loader, tex.Get(), w, h);
  const bool ok_bench = run_all_sample_images_geometry_benchmark(device.Get(), loader);
  const bool ok_blank = run_blank_frame_failure_test(device.Get(), loader);

  tex.Reset();
  ctx.Reset();
  device.Reset();
  CoUninitialize();

  if (!ok_srgb || !ok_typeless || !ok68 || !ok126 || !ok_switch || !ok_fx || !ok_bench || !ok_blank) {
    return 1;
  }
  std::cout << "ALL GPU REGRESSION TESTS PASSED.\n";
  return 0;
}
