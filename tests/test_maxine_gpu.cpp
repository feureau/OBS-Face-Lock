#include "effects/effect-stack.hpp"
#include "filter/settings.hpp"
#include "filter/settings-registry.hpp"
#include "presets/configuration-preset.hpp"
#include "gpu/d3d11-interop.hpp"
#include "gpu/face-mesh-mask-renderer.hpp"
#include "gpu/gpu-compute-pipeline.hpp"
#include "maxine/landmark-tracker.hpp"
#include "maxine/sdk-loader.hpp"
#include "tracking/face-geometry.hpp"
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
    p.fx_eye_r_ax[2] = rp.right_eye.active ? rp.right_eye.log_gain_x : 0.0f;
    p.fx_eye_l_cr[0] = rp.left_eye.center_px.x; p.fx_eye_l_cr[1] = rp.left_eye.center_px.y;
    p.fx_eye_l_cr[2] = rp.left_eye.radius_x; p.fx_eye_l_cr[3] = rp.left_eye.radius_y;
    p.fx_eye_l_ax[0] = rp.left_eye.u_axis.x; p.fx_eye_l_ax[1] = rp.left_eye.u_axis.y;
    p.fx_eye_l_ax[2] = rp.left_eye.active ? rp.left_eye.log_gain_x : 0.0f;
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

bool run_fx4_fx5_gpu_benchmark(ID3D11Device* device,
                                ID3D11DeviceContext* ctx,
                                const MaxineSdkLoader& loader,
                                ID3D11Texture2D* sample_tex,
                                uint32_t sample_w,
                                uint32_t sample_h) {
  struct alignas(16) BeautyPassCB {
    float roi_uv_rect[4];
    float filter_params[4];
  };
  struct alignas(16) FinalCB {
    float source_size[2];
    float output_size[2];
    float inv_row0[2];
    float inv_row1[2];
    float inv_offset[2];
    float border_alpha;
    float multiplier;
    float fx_flags[4];
    float fx_flags2[4];
    float fx_eye_r_cr[4];
    float fx_eye_r_ax[4];
    float fx_eye_r_st[4];
    float fx_eye_l_cr[4];
    float fx_eye_l_ax[4];
    float fx_eye_l_st[4];
    float fx_nose_cr[4];
    float fx_nose_ax[4];
    float fx_nose_v[4];
    float fx_mouth_cr[4];
    float fx_mouth_ax[4];
    float fx_chin_cr[4];
    float fx_chin_ax[4];
    float fx_chin_sv[4];
    float fx_c0_cr[4];
    float fx_c0_du[4];
    float fx_c1_cr[4];
    float fx_c1_du[4];
    float fx_c2_cr[4];
    float fx_c2_du[4];
    float fx_c3_cr[4];
    float fx_c3_du[4];
    float fx_contour_v[4];
    float b_flags[4];
    float b_roi_px[4];
    float b_face_cr[4];
    float b_face_uv[4];
    float b_tex_p[4];
    float b_col_p[4];
    float b_ret_p[4];
    float b_ex_reye_cr[4];
    float b_ex_reye_ax[4];
    float b_ex_leye_cr[4];
    float b_ex_leye_ax[4];
    float b_ex_rbrow_cr[4];
    float b_ex_lbrow_cr[4];
    float b_ex_mouth_cr[4];
    float b_ex_nostr_cr[4];
    float b_ue_r_cr[4];
    float b_ue_l_cr[4];
    float b_eb_r_cr[4];
    float b_eb_l_cr[4];
    float b_teeth_cr[4];
    float b_teeth_st[4];
  };

  const char* beauty_hlsl = R"(
    Texture2D image : register(t0);
    SamplerState samp : register(s0);
    cbuffer Params : register(b0) {
      float4 roi_uv_rect;
      float4 filter_params;
    };
    struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    VSOut VSMain(uint id : SV_VertexID) {
      VSOut o;
      float2 uv = float2((id << 1) & 2, id & 2);
      o.uv = uv;
      o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
      return o;
    }
    float4 PSBilateral(VSOut v_in) : SV_Target {
      float2 center_uv = roi_uv_rect.xy + v_in.uv * roi_uv_rect.zw;
      float4 c0 = image.Sample(samp, center_uv);
      float3 sum_rgb = c0.rgb;
      float sum_w = 1.0;
      float su = filter_params.x, sv = filter_params.y, inv_sq = filter_params.z;
      float2 offsets[8] = {
        float2(-su,0), float2(su,0), float2(0,-sv), float2(0,sv),
        float2(-su,-sv), float2(su,-sv), float2(-su,sv), float2(su,sv)
      };
      float sw[8] = {0.78,0.78,0.78,0.78,0.60,0.60,0.60,0.60};
      for (int i = 0; i < 8; ++i) {
        float2 suv = clamp(center_uv + offsets[i], roi_uv_rect.xy, roi_uv_rect.xy + roi_uv_rect.zw);
        float4 cs = image.Sample(samp, suv);
        float3 dc = cs.rgb - c0.rgb;
        float w = sw[i] * exp(-dot(dc, dc) * inv_sq) * cs.a;
        sum_rgb += cs.rgb * w;
        sum_w += w;
      }
      return float4(sum_rgb / max(sum_w, 0.0001), c0.a);
    }
  )";

  const char* final_hlsl = R"(
    Texture2D image : register(t0);
    Texture2D beauty_fine_image : register(t1);
    Texture2D beauty_coarse_image : register(t2);
    SamplerState linear_clamp_sampler : register(s0);
    cbuffer Params : register(b0) {
      float2 source_size; float2 output_size; float2 inv_row0; float2 inv_row1;
      float2 inv_offset; float border_alpha; float multiplier;
      float4 fx_flags; float4 fx_flags2;
      float4 fx_eye_r_cr; float4 fx_eye_r_ax; float4 fx_eye_r_st;
      float4 fx_eye_l_cr; float4 fx_eye_l_ax; float4 fx_eye_l_st;
      float4 fx_nose_cr; float4 fx_nose_ax; float4 fx_nose_v;
      float4 fx_mouth_cr; float4 fx_mouth_ax;
      float4 fx_chin_cr; float4 fx_chin_ax; float4 fx_chin_sv;
      float4 fx_c0_cr; float4 fx_c0_du; float4 fx_c1_cr; float4 fx_c1_du;
      float4 fx_c2_cr; float4 fx_c2_du; float4 fx_c3_cr; float4 fx_c3_du;
      float4 fx_contour_v;
      float4 b_flags; float4 b_roi_px; float4 b_face_cr; float4 b_face_uv;
      float4 b_tex_p; float4 b_col_p; float4 b_ret_p;
      float4 b_ex_reye_cr; float4 b_ex_reye_ax; float4 b_ex_leye_cr; float4 b_ex_leye_ax;
      float4 b_ex_rbrow_cr; float4 b_ex_lbrow_cr; float4 b_ex_mouth_cr; float4 b_ex_nostr_cr;
      float4 b_ue_r_cr; float4 b_ue_l_cr; float4 b_eb_r_cr; float4 b_eb_l_cr;
      float4 b_teeth_cr; float4 b_teeth_st;
    };
    struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    VSOut VSMain(uint id : SV_VertexID) {
      VSOut o;
      float2 uv = float2((id << 1) & 2, id & 2);
      o.uv = uv;
      o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
      return o;
    }
    float EllipseMask(float2 p, float4 cr, float2 u, float2 v, float fs) {
      float2 d = p - cr.xy;
      float nx = dot(d, u) / max(cr.z, 1.0);
      float ny = dot(d, v) / max(cr.w, 1.0);
      return 1.0 - smoothstep(fs, 1.0, sqrt(nx * nx + ny * ny));
    }
    float ComputeSkinMask(float2 p) {
      float2 fu = b_face_uv.xy, fv = b_face_uv.zw;
      float outer = EllipseMask(p, b_face_cr, fu, fv, 0.55);
      if (outer <= 0.001) return 0.0;
      float er = EllipseMask(p, b_ex_reye_cr, b_ex_reye_ax.xy, float2(-b_ex_reye_ax.y, b_ex_reye_ax.x), 0.45) * b_ex_reye_ax.z;
      float el = EllipseMask(p, b_ex_leye_cr, b_ex_leye_ax.xy, float2(-b_ex_leye_ax.y, b_ex_leye_ax.x), 0.45) * b_ex_leye_ax.z;
      float eb1 = EllipseMask(p, b_ex_rbrow_cr, fu, fv, 0.45);
      float eb2 = EllipseMask(p, b_ex_lbrow_cr, fu, fv, 0.45);
      float em = EllipseMask(p, b_ex_mouth_cr, fu, fv, 0.50);
      float en = EllipseMask(p, b_ex_nostr_cr, fu, fv, 0.40) * 0.90;
      return saturate(outer * (1-er) * (1-el) * (1-eb1) * (1-eb2) * (1-em) * (1-en));
    }
    float2 ApplyEye(float2 p, float4 cr, float4 ax, float4 st) {
      if (abs(ax.z) <= 0.001 && abs(ax.w) <= 0.001 && dot(st.xy, st.xy) <= 0.001 && abs(st.z) <= 0.001) return p;
      float2 d = p - cr.xy, u = ax.xy, v = float2(-u.y, u.x);
      float lx = dot(d, u), ly = dot(d, v);
      float nx = lx / max(cr.z, 1.0), ny = ly / max(cr.w, 1.0);
      float r2 = nx * nx + ny * ny;
      if (r2 >= 1.0) return p;
      float w = (1.0 - r2) * (1.0 - r2);
      float sx = lx * exp(-ax.z * w), sy = ly * exp(-ax.w * w);
      if (abs(st.z) > 0.001) {
        float c = cos(-st.z * w), s = sin(-st.z * w);
        float rx = sx * c - sy * s, ry = sx * s + sy * c;
        sx = rx; sy = ry;
      }
      return cr.xy + u * sx + v * sy + st.xy * w;
    }
    float4 PSFinal(VSOut v_in) : SV_Target {
      float2 out_px = v_in.uv * output_size;
      float2 src_px = float2(dot(inv_row0, out_px), dot(inv_row1, out_px)) + inv_offset;
      if (fx_flags.x > 0.5) {
        src_px = ApplyEye(src_px, fx_eye_r_cr, fx_eye_r_ax, fx_eye_r_st);
        src_px = ApplyEye(src_px, fx_eye_l_cr, fx_eye_l_ax, fx_eye_l_st);
      }
      float2 uv = src_px / source_size;
      if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0)
        return float4(0.0, 0.0, 0.0, border_alpha);
      float4 orig = image.Sample(linear_clamp_sampler, uv);
      float3 rgb = orig.rgb;
      float skin_m = ComputeSkinMask(src_px);
      if (b_flags.x > 0.5 && skin_m > 0.005) {
        float2 roi_uv = clamp((src_px - b_roi_px.xy) / max(b_roi_px.zw, float2(1.0, 1.0)), 0.0, 1.0);
        float3 fine_b = beauty_fine_image.Sample(linear_clamp_sampler, roi_uv).rgb;
        float3 coarse_b = beauty_coarse_image.Sample(linear_clamp_sampler, roi_uv).rgb;
        float3 ret = coarse_b + saturate(1.0 - max(b_tex_p.x * 0.70, b_tex_p.z * 0.90)) * (fine_b - coarse_b) +
                     lerp(1.0 - b_tex_p.x * 0.85, 1.0, b_tex_p.y) * (rgb - fine_b);
        rgb = lerp(rgb, max(ret, 0.0), saturate(skin_m * max(b_tex_p.x, b_tex_p.z)));
      }
      if (b_flags.y > 0.5 && skin_m > 0.005) {
        rgb = lerp(rgb, max(rgb + rgb * (b_col_p.x * 0.28), 0.0), skin_m);
      }
      return float4(saturate(rgb) * multiplier, orig.a);
    }
  )";

  ComPtr<ID3DBlob> vsb, psb, psf, errb;
  if (FAILED(D3DCompile(beauty_hlsl, std::strlen(beauty_hlsl), nullptr, nullptr, nullptr, "VSMain", "vs_5_0", 0, 0, &vsb, &errb)) ||
      FAILED(D3DCompile(beauty_hlsl, std::strlen(beauty_hlsl), nullptr, nullptr, nullptr, "PSBilateral", "ps_5_0", 0, 0, &psb, &errb)) ||
      FAILED(D3DCompile(final_hlsl, std::strlen(final_hlsl), nullptr, nullptr, nullptr, "PSFinal", "ps_5_0", 0, 0, &psf, &errb))) {
    std::cerr << "[FAIL] FX4/FX5 shader compile failed\n";
    return false;
  }

  ComPtr<ID3D11VertexShader> vs;
  ComPtr<ID3D11PixelShader> ps_bilat, ps_final;
  device->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs);
  device->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &ps_bilat);
  device->CreatePixelShader(psf->GetBufferPointer(), psf->GetBufferSize(), nullptr, &ps_final);

  D3D11_SAMPLER_DESC sd{};
  sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
  sd.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
  sd.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
  sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
  ComPtr<ID3D11SamplerState> samp;
  device->CreateSamplerState(&sd, &samp);

  D3D11_BUFFER_DESC bcb_d{sizeof(BeautyPassCB), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
  D3D11_BUFFER_DESC fcb_d{sizeof(FinalCB), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
  ComPtr<ID3D11Buffer> bcb, fcb;
  device->CreateBuffer(&bcb_d, nullptr, &bcb);
  device->CreateBuffer(&fcb_d, nullptr, &fcb);

  D3D11CudaInterop interop;
  LandmarkTracker tracker;
  std::string err;
  if (!tracker.ensure_initialized(loader, 68, false, &err)) return false;
  if (!interop.transfer_texture_to_bgr(loader, sample_tex, sample_w, sample_h, tracker.stream(), &err)) return false;
  FaceSample real_s{};
  if (!tracker.run(interop.bgr_image(), sample_w, sample_h, {1, 1, sample_w, sample_h}, 0, real_s, &err)) return false;
  const auto ti0 = std::chrono::steady_clock::now();
  if (!tracker.run(interop.bgr_image(), sample_w, sample_h, {1, 2, sample_w, sample_h}, 16'666'667LL, real_s, &err)) return false;
  const double infer_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();

  const uint32_t W = 1920, H = 1080;
  FaceSample s1080 = real_s;
  const float sx = static_cast<float>(W) / sample_w, sy = static_cast<float>(H) / sample_h;
  for (auto& pt : s1080.landmarks_px) { pt.x *= sx; pt.y *= sy; }

  std::vector<uint8_t> src_px(static_cast<size_t>(W) * H * 4);
  for (uint32_t y = 0; y < H; ++y) {
    for (uint32_t x = 0; x < W; ++x) {
      const size_t i = (static_cast<size_t>(y) * W + x) * 4;
      const bool chk = (((x / 16) + (y / 16)) % 2) == 0;
      src_px[i + 0] = chk ? 180 : 140;
      src_px[i + 1] = chk ? 150 : 115;
      src_px[i + 2] = chk ? 130 : 95;
      src_px[i + 3] = 255;
    }
  }

  auto make_tex = [&](uint32_t tw, uint32_t th, DXGI_FORMAT fmt, const void* init_p,
                      ComPtr<ID3D11Texture2D>& tex, ComPtr<ID3D11ShaderResourceView>& srv,
                      ComPtr<ID3D11RenderTargetView>& rtv) {
    D3D11_TEXTURE2D_DESC td{tw, th, 1, 1, fmt, {1, 0}, D3D11_USAGE_DEFAULT,
                            D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, 0, 0};
    D3D11_SUBRESOURCE_DATA sd_i{init_p, tw * 4, 0};
    device->CreateTexture2D(&td, init_p ? &sd_i : nullptr, &tex);
    D3D11_SHADER_RESOURCE_VIEW_DESC srvd{fmt, D3D11_SRV_DIMENSION_TEXTURE2D, {0, 1}};
    D3D11_RENDER_TARGET_VIEW_DESC rtvd{fmt, D3D11_RTV_DIMENSION_TEXTURE2D, {0}};
    device->CreateShaderResourceView(tex.Get(), &srvd, &srv);
    device->CreateRenderTargetView(tex.Get(), &rtvd, &rtv);
  };

  ComPtr<ID3D11Texture2D> src_t, dst_t, fine_t, coarse_t;
  ComPtr<ID3D11ShaderResourceView> src_srv, dst_srv, fine_srv, coarse_srv;
  ComPtr<ID3D11RenderTargetView> src_rtv, dst_rtv, fine_rtv, coarse_rtv;
  make_tex(W, H, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, src_px.data(), src_t, src_srv, src_rtv);
  make_tex(W, H, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, nullptr, dst_t, dst_srv, dst_rtv);
  make_tex(384, 384, DXGI_FORMAT_R16G16B16A16_FLOAT, nullptr, fine_t, fine_srv, fine_rtv);
  make_tex(384, 384, DXGI_FORMAT_R16G16B16A16_FLOAT, nullptr, coarse_t, coarse_srv, coarse_rtv);

  D3D11_QUERY_DESC qd_d{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
  D3D11_QUERY_DESC qt_d{D3D11_QUERY_TIMESTAMP, 0};
  ComPtr<ID3D11Query> qd, qt0, qt1;
  device->CreateQuery(&qd_d, &qd);
  device->CreateQuery(&qt_d, &qt0);
  device->CreateQuery(&qt_d, &qt1);

  FaceTrackingFrame tf{};
  tf.frame_id = 1; tf.source_width = W; tf.source_height = H;
  tf.faces.resize(1);
  tf.faces[0].sample = &s1080;
  tf.faces[0].geometry = extract_face_geometry(s1080, TrackingAnchor::WeightedLandmarks);
  tf.faces[0].semantic = extract_semantic_landmarks(s1080);
  tf.faces[0].tracking_confidence = s1080.quality;
  tf.faces[0].landmarks_valid = tf.faces[0].semantic.valid;
  tf.faces[0].pose_valid = s1080.pose.has_value();

  auto measure_gpu = [&](auto&& fn) -> double {
    fn();
    ctx->Flush();
    double sum = 0.0;
    for (int i = 0; i < 8; ++i) {
      ctx->Begin(qd.Get()); ctx->End(qt0.Get());
      fn();
      ctx->End(qt1.Get()); ctx->End(qd.Get());
      D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
      while (ctx->GetData(qd.Get(), &dj, sizeof(dj), 0) == S_FALSE) {}
      UINT64 t0 = 0, t1 = 0;
      while (ctx->GetData(qt0.Get(), &t0, sizeof(t0), 0) == S_FALSE) {}
      while (ctx->GetData(qt1.Get(), &t1, sizeof(t1), 0) == S_FALSE) {}
      if (!dj.Disjoint && dj.Frequency > 0) sum += double(t1 - t0) * 1000.0 / double(dj.Frequency);
    }
    return sum / 8.0;
  };

  struct Cfg { const char* name; bool fx4; bool smooth; bool all_b; bool stab; BeautyQuality q; };
  constexpr std::array<Cfg, 8> kCfgs = {{
      {"Updated, New Effects Disabled", false, false, false, false, BeautyQuality::Balanced},
      {"Advanced Reshaping (FX4)", true, false, false, false, BeautyQuality::Balanced},
      {"Skin Smoothing (Balanced 384)", false, true, false, false, BeautyQuality::Balanced},
      {"Skin Smoothing (Performance 256)", false, true, false, false, BeautyQuality::Performance},
      {"Skin Smoothing (High 512)", false, true, false, false, BeautyQuality::High},
      {"All Beauty Effects (Balanced)", false, true, true, false, BeautyQuality::Balanced},
      {"All Reshaping + Beauty", true, true, true, false, BeautyQuality::Balanced},
      {"All Effects + Stabilization", true, true, true, true, BeautyQuality::Balanced},
  }};

  std::cout << "\n[FX4_FX5_BENCH] === 1080p FX4 & FX5 GPU Benchmark (RTX 4070 SUPER) ===\n";
  EffectStack stack;
  for (const auto& c : kCfgs) {
    FilterSettings sc{};
    sc.fx_reshape_enabled = c.fx4;
    if (c.fx4) {
      sc.fx_eye_size = 0.50f; sc.fx_eye_spacing = 0.40f; sc.fx_nose_size = -0.40f;
      sc.fx_face_width = -0.50f; sc.fx_chin_length = 0.40f; sc.fx_lip_size = 0.50f;
    }
    sc.beauty_enabled = (c.smooth || c.all_b);
    sc.beauty_quality = c.q;
    if (c.smooth) { sc.beauty_skin_smoothing = 0.50f; sc.beauty_detail_preservation = 0.70f; }
    if (c.all_b) {
      sc.beauty_blemish_softening = 0.30f; sc.beauty_skin_brightness = 0.15f;
      sc.beauty_under_eye = 0.35f; sc.beauty_shine_reduction = 0.25f;
    }
    stack.reset();
    stack.update(tf, {16'666'667LL, 1.0f / 60.0f, 1, 1}, sc);
    const auto& rp = stack.reshape_params();
    const auto& bp = stack.beauty_params();
    const Transform xf = c.stab ? compute_transform(W, H, W, H, sc, tf.faces[0].geometry.anchor_px, true, 1.04f, false, 0.04f, false)
                                : compute_baseline_transform(W, H, W, H, sc);

    double beauty_gpu_ms = 0.0;
    if (bp.smoothing_active) {
      const uint32_t dim = (c.q == BeautyQuality::Performance) ? 256u : (c.q == BeautyQuality::High ? 512u : 384u);
      BeautyPassCB b1{{float(bp.masks.roi.x) / W, float(bp.masks.roi.y) / H,
                       float(bp.masks.roi.width) / W, float(bp.masks.roi.height) / H},
                      {float(bp.masks.roi.width) / W * 2.0f / dim,
                       float(bp.masks.roi.height) / H * 2.0f / dim, 69.2f, 0.0f}};
      BeautyPassCB b2{{0, 0, 1, 1}, {5.0f / dim, 5.0f / dim, 25.5f, 0.0f}};
      beauty_gpu_ms = measure_gpu([&]() {
        D3D11_VIEWPORT vp{0, 0, float(dim), float(dim), 0, 1};
        ctx->RSSetViewports(1, &vp);
        ctx->OMSetRenderTargets(1, fine_rtv.GetAddressOf(), nullptr);
        ctx->UpdateSubresource(bcb.Get(), 0, nullptr, &b1, 0, 0);
        ctx->PSSetShader(ps_bilat.Get(), nullptr, 0);
        ctx->PSSetShaderResources(0, 1, src_srv.GetAddressOf());
        ctx->PSSetSamplers(0, 1, samp.GetAddressOf());
        ctx->PSSetConstantBuffers(0, 1, bcb.GetAddressOf());
        ctx->VSSetShader(vs.Get(), nullptr, 0);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->Draw(3, 0);
        ctx->OMSetRenderTargets(1, coarse_rtv.GetAddressOf(), nullptr);
        ctx->UpdateSubresource(bcb.Get(), 0, nullptr, &b2, 0, 0);
        ctx->PSSetShaderResources(0, 1, fine_srv.GetAddressOf());
        ctx->Draw(3, 0);
      });
    }

    FinalCB fcb_v{};
    fcb_v.source_size[0] = float(W); fcb_v.source_size[1] = float(H);
    fcb_v.output_size[0] = float(W); fcb_v.output_size[1] = float(H);
    fcb_v.inv_row0[0] = xf.inv_linear.m00; fcb_v.inv_row0[1] = xf.inv_linear.m01;
    fcb_v.inv_row1[0] = xf.inv_linear.m10; fcb_v.inv_row1[1] = xf.inv_linear.m11;
    fcb_v.inv_offset[0] = xf.inv_offset.x; fcb_v.inv_offset[1] = xf.inv_offset.y;
    fcb_v.multiplier = 1.0f;
    fcb_v.fx_flags[0] = rp.eyes_active ? 1.0f : 0.0f;
    fcb_v.b_flags[0] = bp.smoothing_active ? 1.0f : 0.0f;
    fcb_v.b_flags[1] = bp.color_active ? 1.0f : 0.0f;
    fcb_v.b_face_cr[0] = bp.masks.face_center_px.x; fcb_v.b_face_cr[1] = bp.masks.face_center_px.y;
    fcb_v.b_face_cr[2] = bp.masks.face_rx; fcb_v.b_face_cr[3] = bp.masks.face_ry;
    fcb_v.b_face_uv[0] = bp.masks.u_axis.x; fcb_v.b_face_uv[1] = bp.masks.u_axis.y;
    fcb_v.b_face_uv[2] = bp.masks.v_axis.x; fcb_v.b_face_uv[3] = bp.masks.v_axis.y;
    fcb_v.b_roi_px[0] = float(bp.masks.roi.x); fcb_v.b_roi_px[1] = float(bp.masks.roi.y);
    fcb_v.b_roi_px[2] = float(bp.masks.roi.width); fcb_v.b_roi_px[3] = float(bp.masks.roi.height);
    fcb_v.b_tex_p[0] = bp.skin_smoothing; fcb_v.b_tex_p[1] = bp.detail_preservation;
    fcb_v.b_col_p[0] = bp.skin_brightness;
    const double final_gpu_ms = measure_gpu([&]() {
      D3D11_VIEWPORT vp{0, 0, float(W), float(H), 0, 1};
      ctx->RSSetViewports(1, &vp);
      ctx->OMSetRenderTargets(1, dst_rtv.GetAddressOf(), nullptr);
      ctx->UpdateSubresource(fcb.Get(), 0, nullptr, &fcb_v, 0, 0);
      ctx->PSSetShader(ps_final.Get(), nullptr, 0);
      ID3D11ShaderResourceView* srvs[3] = {src_srv.Get(), fine_srv.Get(), coarse_srv.Get()};
      ctx->PSSetShaderResources(0, 3, srvs);
      ctx->PSSetSamplers(0, 1, samp.GetAddressOf());
      ctx->PSSetConstantBuffers(0, 1, fcb.GetAddressOf());
      ctx->VSSetShader(vs.Get(), nullptr, 0);
      ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
      ctx->Draw(3, 0);
    });

    std::cout << "[FX4_FX5_BENCH] " << c.name
              << " | infer=" << infer_ms << "ms"
              << " | eff_cpu=" << stack.diagnostics().update_ms << "ms"
              << " | beauty_gpu=" << beauty_gpu_ms << "ms"
              << " | final_gpu=" << final_gpu_ms << "ms"
              << " | total=" << (infer_ms + stack.diagnostics().update_ms + beauty_gpu_ms + final_gpu_ms) << "ms\n";
  }

  tracker.release();
  std::cout << "[PASS] FX4 & FX5 GPU render & quality benchmarks passed\n";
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

bool run_gpu_compute_parity_and_fallback_tests(ID3D11Device* device,
                                               ID3D11DeviceContext* ctx,
                                               const MaxineSdkLoader& loader,
                                               ID3D11Texture2D* tex,
                                               uint32_t w,
                                               uint32_t h) {
  const std::string shader_path =
      (std::filesystem::path(FACE_LOCK_SOURCE_DIR) / "data" / "shaders" / "face-lock-compute.hlsl").string();

  // 1. Automatic fallback test: invalid shader path must fail cleanly and report error
  {
    GpuComputePipeline bad_pipe;
    std::string err;
    if (bad_pipe.ensure_initialized(device, "Z:\\nonexistent\\missing.hlsl", &err)) {
      std::cerr << "[FAIL] Invalid shader path unexpectedly succeeded\n";
      return false;
    }
    if (err.empty() || bad_pipe.last_error().empty()) {
      std::cerr << "[FAIL] Missing error message on GPU compute failure\n";
      return false;
    }
    std::cout << "[PASS] GPU compute failure & fallback error reporting: " << err << "\n";
  }

  // 2. Real Maxine 68-pt & 126-pt detection + multi-frame CPU/GPU parity
  D3D11CudaInterop interop;
  LandmarkTracker tracker;
  for (int lm_count : {68, 126}) {
    std::string err;
    if (!tracker.ensure_initialized(loader, lm_count, false, &err) ||
        !interop.transfer_texture_to_bgr(loader, tex, w, h, tracker.stream(), &err)) {
      std::cerr << "[FAIL] GPU parity tracker init failed: " << err << "\n";
      return false;
    }
    FaceSample base_sample{};
    if (!tracker.run(interop.bgr_image(), w, h, {1, 1, w, h}, 100'000'000LL, base_sample, &err) ||
        !base_sample.valid) {
      std::cerr << "[FAIL] GPU parity tracker run failed: " << err << "\n";
      return false;
    }

    for (StabilizationGeometry gmode : {StabilizationGeometry::Rigid10,
                                        StabilizationGeometry::ExtendedRigid,
                                        StabilizationGeometry::AdaptiveFullFace,
                                        StabilizationGeometry::FullFaceExperimental}) {
      GpuComputePipeline gpu;
      if (!gpu.ensure_initialized(device, shader_path, &err)) {
        std::cerr << "[FAIL] GpuComputePipeline init failed: " << err << "\n";
        return false;
      }

      FilterSettings s{};
      s.geometry_backend = GeometryBackend::GpuCompute;
      s.stabilization_geometry = gmode;
      s.stabilization_preset = StabilizationPreset::BalancedLock;
      s.smoothing_algorithm = SmoothingAlgorithm::OneEuro;
      s.adaptive_smoothing = true;
      s.position_smoothing = 0.20f;
      s.scale_smoothing = 0.65f;
      s.rotation_smoothing = 0.60f;
      s.motion_responsiveness = 0.85f;
      s.lock_position = true;
      s.lock_scale = true;
      s.lock_rotation = true;
      s.mirror_horizontal = (lm_count == 126);
      s.edge_handling = (gmode == StabilizationGeometry::ExtendedRigid) ? EdgeHandling::Clamp : EdgeHandling::Transparent;
      s.fx_reshape_enabled = true;
      s.fx_eye_size = 0.25f;
      s.fx_nose_width = -0.20f;
      s.fx_face_width = -0.18f;
      s.fx_lip_size = 0.15f;
      s.fx_chin_length = 0.12f;
      s.beauty_enabled = true;
      s.beauty_skin_smoothing = 0.45f;
      s.beauty_under_eye = 0.25f;

      ScaleLockController cpu_scale;
      RollLockController cpu_roll;
      MotionController cpu_motion;
      EffectStack cpu_fx;
      const uint32_t out_w = 1920u, out_h = 1080u;
      const float base_sc = compute_base_scale(w, h, out_w, out_h);

      double max_anc_err = 0.0, max_sc_err = 0.0, max_rot_err = 0.0, max_off_err = 0.0, max_roi_err = 0.0;
      for (int f = 0; f < 10; ++f) {
        FaceSample fs = base_sample;
        const float dx = static_cast<float>(f) * 3.5f;
        const float dy = static_cast<float>(f) * -1.8f;
        for (auto& pt : fs.landmarks_px) {
          pt.x += dx;
          pt.y += dy;
        }
        fs.box_px.x += dx;
        fs.box_px.y += dy;
        const int64_t ts_ns = 100'000'000LL + static_cast<int64_t>(f) * 16'666'667LL;
        const float dt_sec = (f == 0) ? 0.0f : 0.016666667f;

        // CPU reference
        const Geometry cpu_g = extract_face_geometry(fs, s.tracking_anchor, 0.15f, gmode, false);
        const auto sr = cpu_scale.update(cpu_g, s, base_sc, out_h);
        const auto rr = cpu_roll.update(cpu_g, s);
        const MotionOutput mo = cpu_motion.update(
            1, ts_ns, w, h, cpu_g.valid && cpu_g.position_valid, cpu_g.anchor_px,
            sr.valid || sr.held, sr.correction, rr.valid || rr.held, rr.theta_rad, s,
            cpu_g.position_confidence);
        FaceTrackingFrame tf_frame{};
        tf_frame.frame_id = static_cast<uint64_t>(f + 1);
        tf_frame.timestamp_ns = ts_ns;
        tf_frame.source_width = w;
        tf_frame.source_height = h;
        tf_frame.faces.resize(1);
        tf_frame.faces[0].sample = &fs;
        tf_frame.faces[0].geometry = cpu_g;
        tf_frame.faces[0].semantic = extract_semantic_landmarks(fs);
        tf_frame.faces[0].tracking_confidence = fs.quality;
        tf_frame.faces[0].landmarks_valid = tf_frame.faces[0].semantic.valid;
        tf_frame.faces[0].pose_valid = fs.pose.has_value();
        cpu_fx.update(tf_frame, {ts_ns, dt_sec, 1, tf_frame.frame_id}, s);
        const Transform cpu_xform = compute_transform(
            w, h, out_w, out_h, s, mo.anchor_px, mo.has_valid_pose,
            mo.scale_correction, sr.saturated, mo.theta_rad, rr.saturated);

        // GPU Compute
        const GpuFrameConfig cfg = build_gpu_frame_config(
            s, fs, w, h, out_w, out_h, dt_sec, 1, f == 0, false, false);
        if (!gpu.execute(ctx, cfg, fs, nullptr, &err)) {
          std::cerr << "[FAIL] gpu.execute failed: " << err << "\n";
          return false;
        }
        std::array<float, 64 * 4> p{};
        if (!gpu.readback_params_for_test(ctx, p, &err)) {
          std::cerr << "[FAIL] gpu.readback_params_for_test failed: " << err << "\n";
          return false;
        }

        const float gpu_anc_x = p[49 * 4 + 0];
        const float gpu_anc_y = p[49 * 4 + 1];
        const float gpu_sc = p[50 * 4 + 1];
        const float gpu_th = p[50 * 4 + 3];
        const float gpu_off_x = p[1 * 4 + 0];
        const float gpu_off_y = p[1 * 4 + 1];
        const float gpu_roi_x = p[28 * 4 + 0];
        const float gpu_roi_y = p[28 * 4 + 1];

        max_anc_err = std::max<double>(max_anc_err, std::hypot(gpu_anc_x - cpu_g.anchor_px.x, gpu_anc_y - cpu_g.anchor_px.y));
        max_sc_err = std::max<double>(max_sc_err, std::abs(gpu_sc - mo.scale_correction) / std::max(mo.scale_correction, 0.01f));
        max_rot_err = std::max<double>(max_rot_err, std::abs(gpu_th - mo.theta_rad) * (180.0 / 3.14159265));
        max_off_err = std::max<double>(max_off_err, std::hypot(gpu_off_x - cpu_xform.inv_offset.x, gpu_off_y - cpu_xform.inv_offset.y));
        max_roi_err = std::max<double>(max_roi_err, std::hypot(gpu_roi_x - cpu_fx.beauty_params().masks.roi.x,
                                                               gpu_roi_y - cpu_fx.beauty_params().masks.roi.y));

        // Verify FX1-FX5 parameter parity on last frame
        if (f == 9) {
          const auto& rp = cpu_fx.reshape_params();
          const auto& bp = cpu_fx.beauty_params();
          const float eye_err = std::hypot(p[4 * 4 + 0] - rp.right_eye.center_px.x, p[4 * 4 + 1] - rp.right_eye.center_px.y);
          const float nose_err = std::hypot(p[10 * 4 + 0] - rp.nose.center_px.x, p[10 * 4 + 1] - rp.nose.center_px.y);
          const float mouth_err = std::hypot(p[13 * 4 + 0] - rp.mouth.center_px.x, p[13 * 4 + 1] - rp.mouth.center_px.y);
          const float chin_err = std::hypot(p[15 * 4 + 0] - rp.chin.center_px.x, p[15 * 4 + 1] - rp.chin.center_px.y);
          const float c0_err = std::hypot(p[18 * 4 + 0] - rp.contour_zones[0].center_px.x, p[18 * 4 + 1] - rp.contour_zones[0].center_px.y);
          const float b_sm_err = std::abs(p[31 * 4 + 0] - bp.skin_smoothing);
          if (eye_err > 0.5f || nose_err > 0.5f || mouth_err > 0.5f || chin_err > 0.5f || c0_err > 0.5f || b_sm_err > 0.01f) {
            std::cerr << "[FAIL] FX1-FX5 param parity mismatch lm=" << lm_count
                      << " eye=" << eye_err << " nose=" << nose_err << " mouth=" << mouth_err
                      << " chin=" << chin_err << " c0=" << c0_err << " b_sm=" << b_sm_err << "\n";
            return false;
          }
        }
      }

      if (max_anc_err > 0.25 || max_sc_err > 0.005 || max_rot_err > 0.15 || max_off_err > 0.5 || max_roi_err > 1.5) {
        std::cerr << "[FAIL] CPU/GPU parity mismatch lm=" << lm_count << " mode=" << to_string(gmode)
                  << " anc=" << max_anc_err << "px sc=" << (max_sc_err * 100.0) << "% rot=" << max_rot_err
                  << "deg off=" << max_off_err << "px roi=" << max_roi_err << "px\n";
        return false;
      }
      std::cout << "[PASS] CPU/GPU parity lm=" << lm_count << " mode=" << to_string(gmode)
                << " anc_err=" << max_anc_err << "px sc_err=" << (max_sc_err * 100.0)
                << "% rot_err=" << max_rot_err << "deg off_err=" << max_off_err << "px\n";
    }
  }
  return true;
}

bool run_gpu0_to_gpu4_benchmarks(ID3D11Device* device,
                                 ID3D11DeviceContext* ctx,
                                 const MaxineSdkLoader& loader,
                                 ID3D11Texture2D* tex,
                                 uint32_t w,
                                 uint32_t h) {
  const std::string shader_path =
      (std::filesystem::path(FACE_LOCK_SOURCE_DIR) / "data" / "shaders" / "face-lock-compute.hlsl").string();
  GpuComputePipeline gpu;
  std::string err;
  if (!gpu.ensure_initialized(device, shader_path, &err)) {
    std::cerr << "[FAIL] Benchmark GpuComputePipeline init failed: " << err << "\n";
    return false;
  }

  D3D11CudaInterop interop;
  LandmarkTracker tracker;
  if (!tracker.ensure_initialized(loader, 68, false, &err) ||
      !interop.transfer_texture_to_bgr(loader, tex, w, h, tracker.stream(), &err)) {
    return false;
  }
  FaceSample sample{};
  if (!tracker.run(interop.bgr_image(), w, h, {1, 1, w, h}, 100'000'000LL, sample, &err) || !sample.valid) {
    return false;
  }

  // Create timestamp queries with disjoint check
  D3D11_QUERY_DESC qd_disjoint{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
  D3D11_QUERY_DESC qd_ts{D3D11_QUERY_TIMESTAMP, 0};
  ComPtr<ID3D11Query> q_disjoint, q_t0, q_t1;
  device->CreateQuery(&qd_disjoint, &q_disjoint);
  device->CreateQuery(&qd_ts, &q_t0);
  device->CreateQuery(&qd_ts, &q_t1);

  auto measure_gpu_ms = [&](auto&& fn) -> std::pair<double, double> {
    for (int i = 0; i < 10; ++i) fn();
    ctx->Flush();
    std::vector<double> samples_ms;
    samples_ms.reserve(50);
    for (int i = 0; i < 50; ++i) {
      ctx->Begin(q_disjoint.Get());
      ctx->End(q_t0.Get());
      fn();
      ctx->End(q_t1.Get());
      ctx->End(q_disjoint.Get());
      D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disj{};
      while (ctx->GetData(q_disjoint.Get(), &disj, sizeof(disj), 0) == S_FALSE) {}
      UINT64 t0 = 0, t1 = 0;
      while (ctx->GetData(q_t0.Get(), &t0, sizeof(t0), 0) == S_FALSE) {}
      while (ctx->GetData(q_t1.Get(), &t1, sizeof(t1), 0) == S_FALSE) {}
      if (!disj.Disjoint && disj.Frequency > 0 && t1 >= t0) {
        samples_ms.push_back(static_cast<double>(t1 - t0) * 1000.0 / static_cast<double>(disj.Frequency));
      }
    }
    if (samples_ms.empty()) return {0.0, 0.0};
    std::sort(samples_ms.begin(), samples_ms.end());
    return {samples_ms[samples_ms.size() / 2], samples_ms[(samples_ms.size() * 95) / 100]};
  };

  FilterSettings s{};
  s.stabilization_preset = StabilizationPreset::BalancedLock;
  s.smoothing_algorithm = SmoothingAlgorithm::OneEuro;
  s.adaptive_smoothing = true;
  s.lock_position = true;
  s.lock_scale = true;
  s.lock_rotation = true;
  s.fx_reshape_enabled = true;
  s.fx_eye_size = 0.25f;
  s.fx_nose_width = -0.20f;
  s.fx_face_width = -0.18f;
  s.beauty_enabled = true;
  s.beauty_skin_smoothing = 0.45f;

  // CPU geometry+motion+fx timing
  ScaleLockController cpu_scale;
  RollLockController cpu_roll;
  MotionController cpu_motion;
  EffectStack cpu_fx;
  const float base_sc = compute_base_scale(w, h, 1920u, 1080u);
  for (int i = 0; i < 10; ++i) {
    const Geometry g = extract_face_geometry(sample, s.tracking_anchor, 0.15f, s.stabilization_geometry, false);
    const auto sr = cpu_scale.update(g, s, base_sc, 1080u);
    const auto rr = cpu_roll.update(g, s);
    cpu_motion.update(1, 100'000'000LL + i * 16'666'667LL, w, h, true, g.anchor_px, true, sr.correction, true, rr.theta_rad, s, g.position_confidence);
  }
  const auto c0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 50; ++i) {
    const Geometry g = extract_face_geometry(sample, s.tracking_anchor, 0.15f, s.stabilization_geometry, false);
    const auto sr = cpu_scale.update(g, s, base_sc, 1080u);
    const auto rr = cpu_roll.update(g, s);
    const MotionOutput mo = cpu_motion.update(1, 200'000'000LL + i * 16'666'667LL, w, h, true, g.anchor_px, true, sr.correction, true, rr.theta_rad, s, g.position_confidence);
    FaceTrackingFrame tff{};
    tff.frame_id = static_cast<uint64_t>(i + 1);
    tff.source_width = w; tff.source_height = h;
    tff.faces.resize(1);
    tff.faces[0].sample = &sample;
    tff.faces[0].geometry = g;
    tff.faces[0].semantic = extract_semantic_landmarks(sample);
    tff.faces[0].landmarks_valid = tff.faces[0].semantic.valid;
    cpu_fx.update(tff, {tff.timestamp_ns, 0.01666f, 1, tff.frame_id}, s);
    compute_transform(w, h, 1920u, 1080u, s, mo.anchor_px, true, mo.scale_correction, false, mo.theta_rad, false);
  }
  const double cpu_avg_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count() / 50.0;

  // GPU Compute dispatch timing
  D3D11_TEXTURE2D_DESC pdesc{};
  pdesc.Width = 64; pdesc.Height = 1; pdesc.MipLevels = 1; pdesc.ArraySize = 1;
  pdesc.Format = DXGI_FORMAT_R32G32B32A32_FLOAT; pdesc.SampleDesc.Count = 1;
  pdesc.Usage = D3D11_USAGE_DEFAULT; pdesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  ComPtr<ID3D11Texture2D> obs_param_copy;
  device->CreateTexture2D(&pdesc, nullptr, &obs_param_copy);

  const GpuFrameConfig cfg = build_gpu_frame_config(s, sample, w, h, 1920u, 1080u, 0.01666f, 1, false, false, false);
  const auto [gpu_cs_med, gpu_cs_p95] = measure_gpu_ms([&]() {
    gpu.execute(ctx, cfg, sample, obs_param_copy.Get(), nullptr);
  });

  std::cout << "[BENCH] CPU geometry+motion+fx avg=" << cpu_avg_ms << "ms | "
            << "GPU Compute dispatch+copy median=" << gpu_cs_med << "ms p95=" << gpu_cs_p95 << "ms\n";
  return true;
}

bool run_active_effect_gpu_compute_rendering_tests(ID3D11Device* device,
                                                   ID3D11DeviceContext* ctx,
                                                   const MaxineSdkLoader& loader,
                                                   ID3D11Texture2D* tex,
                                                   uint32_t w,
                                                   uint32_t h) {
  const std::string cs_path =
      (std::filesystem::path(FACE_LOCK_SOURCE_DIR) / "data" / "shaders" / "face-lock-compute.hlsl").string();
  GpuComputePipeline gpu;
  std::string err;
  if (!gpu.ensure_initialized(device, cs_path, &err)) {
    std::cerr << "[FAIL] Active-effect render test GpuComputePipeline init failed: " << err << "\n";
    return false;
  }

  D3D11CudaInterop interop;
  LandmarkTracker tracker;
  if (!tracker.ensure_initialized(loader, 68, false, &err) ||
      !interop.transfer_texture_to_bgr(loader, tex, w, h, tracker.stream(), &err)) {
    return false;
  }
  FaceSample sample{};
  if (!tracker.run(interop.bgr_image(), w, h, {1, 1, w, h}, 100'000'000LL, sample, &err) || !sample.valid) {
    return false;
  }

  const char* render_hlsl = R"(
    Texture2D image : register(t0);
    Texture2D gpu_params : register(t1);
    SamplerState linear_clamp : register(s0);
    SamplerState point_clamp : register(s1);
    cbuffer RenderCB : register(b0) {
      float4 sizes; // (src_w, src_h, out_w, out_h)
      float4 flags; // (use_reshape, use_beauty, 0, 0)
    };
    struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    VSOut VSMain(uint id : SV_VertexID) {
      VSOut o;
      float2 uv = float2((id << 1) & 2, id & 2);
      o.uv = uv;
      o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
      return o;
    }
    float4 LoadP(float idx) {
      return gpu_params.Sample(point_clamp, float2((idx + 0.5) / 64.0, 0.5));
    }
    float2 ApplyEye(float2 p, float4 cr, float4 ax, float4 st) {
      if (abs(ax.z) <= 0.001 && abs(ax.w) <= 0.001 && dot(st.xy, st.xy) <= 0.001 && abs(st.z) <= 0.001) return p;
      float2 d = p - cr.xy, u = ax.xy, v = float2(-u.y, u.x);
      float lx = dot(d, u), ly = dot(d, v);
      float r2 = (lx / max(cr.z, 1.0)) * (lx / max(cr.z, 1.0)) + (ly / max(cr.w, 1.0)) * (ly / max(cr.w, 1.0));
      if (r2 >= 1.0) return p;
      float t = 1.0 - r2; float w = t * t;
      return cr.xy + u * (lx * exp(-ax.z * w)) + v * (ly * exp(-ax.w * w)) + st.xy * w;
    }
    float EllipseMask(float2 p, float4 cr, float2 u, float2 v, float fs) {
      float2 d = p - cr.xy;
      float nx = dot(d, u) / max(cr.z, 1.0);
      float ny = dot(d, v) / max(cr.w, 1.0);
      return 1.0 - smoothstep(fs, 1.0, sqrt(nx * nx + ny * ny));
    }
    float4 PSMain(VSOut v_in) : SV_Target {
      float4 t0 = LoadP(0.0);
      float4 t1 = LoadP(1.0);
      float2 out_px = v_in.uv * sizes.zw;
      float2 src_px = float2(dot(t0.xy, out_px), dot(t0.zw, out_px)) + t1.xy;
      if (flags.x > 0.5 && LoadP(2.0).x > 0.5) {
        src_px = ApplyEye(src_px, LoadP(4.0), LoadP(5.0), LoadP(6.0));
        src_px = ApplyEye(src_px, LoadP(7.0), LoadP(8.0), LoadP(9.0));
      }
      float2 uv = src_px / sizes.xy;
      if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return float4(0, 0, 0, 0);
      float4 orig = image.Sample(linear_clamp, uv);
      float3 rgb = orig.rgb;
      if (flags.y > 0.5) {
        float4 bf = LoadP(27.0);
        float4 bcol = LoadP(32.0);
        float4 btex = LoadP(31.0);
        float4 fcr = LoadP(29.0);
        float4 fuv = LoadP(30.0);
        float skin = EllipseMask(src_px, fcr, fuv.xy, fuv.zw, 0.55);
        if (bf.x > 0.5 && skin > 0.005) {
          float2 step_uv = float2(2.0 / sizes.x, 2.0 / sizes.y);
          float3 blur = (image.Sample(linear_clamp, uv + float2(step_uv.x, 0)).rgb +
                         image.Sample(linear_clamp, uv - float2(step_uv.x, 0)).rgb +
                         image.Sample(linear_clamp, uv + float2(0, step_uv.y)).rgb +
                         image.Sample(linear_clamp, uv - float2(0, step_uv.y)).rgb) * 0.25;
          rgb = lerp(rgb, lerp(rgb, blur, 1.0 - btex.y * 0.5), saturate(skin * btex.x));
        }
        if (bf.y > 0.5 && skin > 0.005) {
          float luma = dot(rgb, float3(0.2126, 0.7152, 0.0722));
          float roll = 1.0 - smoothstep(0.65, 1.0, luma);
          rgb = lerp(rgb, max(rgb + rgb * (bcol.x * 0.28 * roll) + bcol.x * 0.03 * roll, 0.0), skin);
        }
      }
      return float4(saturate(rgb), orig.a);
    }
  )";

  ComPtr<ID3DBlob> vs_b, ps_b, err_b;
  if (FAILED(D3DCompile(render_hlsl, std::strlen(render_hlsl), nullptr, nullptr, nullptr, "VSMain", "vs_5_0", 0, 0, &vs_b, &err_b)) ||
      FAILED(D3DCompile(render_hlsl, std::strlen(render_hlsl), nullptr, nullptr, nullptr, "PSMain", "ps_5_0", 0, 0, &ps_b, &err_b))) {
    std::cerr << "[FAIL] Active-effect test shader compile failed\n";
    return false;
  }
  ComPtr<ID3D11VertexShader> vs;
  ComPtr<ID3D11PixelShader> ps;
  device->CreateVertexShader(vs_b->GetBufferPointer(), vs_b->GetBufferSize(), nullptr, &vs);
  device->CreatePixelShader(ps_b->GetBufferPointer(), ps_b->GetBufferSize(), nullptr, &ps);

  D3D11_TEXTURE2D_DESC pdesc{};
  pdesc.Width = 64; pdesc.Height = 1; pdesc.MipLevels = 1; pdesc.ArraySize = 1;
  pdesc.Format = DXGI_FORMAT_R32G32B32A32_FLOAT; pdesc.SampleDesc.Count = 1;
  pdesc.Usage = D3D11_USAGE_DEFAULT; pdesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  ComPtr<ID3D11Texture2D> gpu_params_srv_tex;
  ComPtr<ID3D11ShaderResourceView> gpu_params_srv, src_srv;
  device->CreateTexture2D(&pdesc, nullptr, &gpu_params_srv_tex);
  device->CreateShaderResourceView(gpu_params_srv_tex.Get(), nullptr, &gpu_params_srv);
  device->CreateShaderResourceView(tex, nullptr, &src_srv);

  D3D11_TEXTURE2D_DESC odesc{};
  odesc.Width = w; odesc.Height = h; odesc.MipLevels = 1; odesc.ArraySize = 1;
  odesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM; odesc.SampleDesc.Count = 1;
  odesc.Usage = D3D11_USAGE_DEFAULT; odesc.BindFlags = D3D11_BIND_RENDER_TARGET;
  ComPtr<ID3D11Texture2D> out_tex, stg_tex;
  ComPtr<ID3D11RenderTargetView> out_rtv;
  device->CreateTexture2D(&odesc, nullptr, &out_tex);
  device->CreateRenderTargetView(out_tex.Get(), nullptr, &out_rtv);
  odesc.Usage = D3D11_USAGE_STAGING; odesc.BindFlags = 0; odesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  device->CreateTexture2D(&odesc, nullptr, &stg_tex);

  struct CB { float sizes[4]; float flags[4]; };
  D3D11_BUFFER_DESC cbd{sizeof(CB), D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0};
  ComPtr<ID3D11Buffer> cb;
  device->CreateBuffer(&cbd, nullptr, &cb);

  D3D11_SAMPLER_DESC sd{};
  sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
  sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
  ComPtr<ID3D11SamplerState> samp_lin, samp_pt;
  device->CreateSamplerState(&sd, &samp_lin);
  sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
  device->CreateSamplerState(&sd, &samp_pt);

  auto render_case = [&](const FilterSettings& s, bool reset, bool use_r, bool use_b, std::vector<uint8_t>& out_px) -> bool {
    const GpuFrameConfig cfg = build_gpu_frame_config(s, sample, w, h, w, h, 0.01666f, 1, reset, false, false);
    std::string gerr;
    if (!gpu.execute(ctx, cfg, sample, gpu_params_srv_tex.Get(), &gerr)) return false;

    D3D11_MAPPED_SUBRESOURCE m{};
    ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m);
    CB cdata{{static_cast<float>(w), static_cast<float>(h), static_cast<float>(w), static_cast<float>(h)},
             {use_r ? 1.0f : 0.0f, use_b ? 1.0f : 0.0f, 0.0f, 0.0f}};
    std::memcpy(m.pData, &cdata, sizeof(CB));
    ctx->Unmap(cb.Get(), 0);

    D3D11_VIEWPORT vp{0, 0, static_cast<float>(w), static_cast<float>(h), 0, 1};
    ID3D11RenderTargetView* rtv = out_rtv.Get();
    ID3D11ShaderResourceView* srvs[2] = {src_srv.Get(), gpu_params_srv.Get()};
    ID3D11SamplerState* samps[2] = {samp_lin.Get(), samp_pt.Get()};
    ID3D11Buffer* cbs[1] = {cb.Get()};
    ctx->OMSetRenderTargets(1, &rtv, nullptr);
    ctx->RSSetViewports(1, &vp);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->IASetInputLayout(nullptr);
    ctx->VSSetShader(vs.Get(), nullptr, 0);
    ctx->PSSetShader(ps.Get(), nullptr, 0);
    ctx->PSSetConstantBuffers(0, 1, cbs);
    ctx->PSSetShaderResources(0, 2, srvs);
    ctx->PSSetSamplers(0, 2, samps);
    ctx->Draw(3, 0);
    ID3D11ShaderResourceView* null_srvs[2] = {nullptr, nullptr};
    ctx->PSSetShaderResources(0, 2, null_srvs);

    ctx->CopyResource(stg_tex.Get(), out_tex.Get());
    ctx->Map(stg_tex.Get(), 0, D3D11_MAP_READ, 0, &m);
    out_px.resize(static_cast<size_t>(w) * h * 4);
    for (uint32_t y = 0; y < h; ++y) {
      std::memcpy(out_px.data() + y * w * 4, static_cast<const uint8_t*>(m.pData) + y * m.RowPitch, w * 4);
    }
    ctx->Unmap(stg_tex.Get(), 0);
    return true;
  };

  auto check_stats = [&](const char* name, const std::vector<uint8_t>& px, const std::vector<uint8_t>& ref,
                         bool expect_diff, bool allow_transparent_borders = false) -> bool {
    uint64_t luma_sum = 0;
    uint32_t min_a = 255, max_a = 0, opaque_cnt = 0, diff_cnt = 0;
    for (size_t i = 0; i < px.size(); i += 4) {
      luma_sum += px[i] + px[i + 1] + px[i + 2];
      min_a = std::min<uint32_t>(min_a, px[i + 3]);
      max_a = std::max<uint32_t>(max_a, px[i + 3]);
      if (px[i + 3] >= 250) ++opaque_cnt;
      if (std::abs(int(px[i]) - int(ref[i])) > 2 ||
          std::abs(int(px[i + 1]) - int(ref[i + 1])) > 2 ||
          std::abs(int(px[i + 2]) - int(ref[i + 2])) > 2) {
        ++diff_cnt;
      }
    }
    const bool alpha_ok = allow_transparent_borders ? (max_a >= 250 && opaque_cnt > (px.size() / 8)) : (min_a >= 250);
    if (luma_sum == 0 || !alpha_ok) {
      std::cerr << "[FAIL] " << name << " invisible/transparent! luma_sum=" << luma_sum
                << " min_a=" << min_a << " max_a=" << max_a << " opaque=" << opaque_cnt << "\n";
      return false;
    }
    if (expect_diff && diff_cnt < 50) {
      std::cerr << "[FAIL] " << name << " produced no measurable effect (diff_cnt=" << diff_cnt << ")\n";
      return false;
    }
    if (!expect_diff && diff_cnt > 0) {
      std::cerr << "[FAIL] " << name << " neutral mismatch (diff_cnt=" << diff_cnt << ")\n";
      return false;
    }
    std::cout << "[PASS] " << name << ": non-black opaque output (min_a=" << min_a
              << ", max_a=" << max_a << ", diff_px=" << diff_cnt << ")\n";
    return true;
  };

  std::vector<uint8_t> px_a, px_b, px_c, px_d, px_e, px_back;
  FilterSettings base{};
  base.geometry_backend = GeometryBackend::GpuCompute;
  base.lock_position = false;
  base.lock_scale = false;
  base.lock_rotation = false;
  base.fx_reshape_enabled = true;
  base.beauty_enabled = true;
  if (!render_case(base, true, true, true, px_a)) return false;

  // Test A: Neutral -> matches source pixels
  std::vector<uint8_t> src_ref(static_cast<size_t>(w) * h * 4);
  {
    D3D11_MAPPED_SUBRESOURCE m{};
    ctx->CopyResource(stg_tex.Get(), tex);
    ctx->Map(stg_tex.Get(), 0, D3D11_MAP_READ, 0, &m);
    for (uint32_t y = 0; y < h; ++y) {
      std::memcpy(src_ref.data() + y * w * 4, static_cast<const uint8_t*>(m.pData) + y * m.RowPitch, w * 4);
    }
    ctx->Unmap(stg_tex.Get(), 0);
  }
  if (!check_stats("Test A (Neutral)", px_a, src_ref, false)) return false;

  // Test B: Reshaping only (Eye Size = +30%)
  FilterSettings sb = base;
  sb.beauty_enabled = false;
  sb.fx_eye_size = 0.30f;
  if (!render_case(sb, false, true, false, px_b) || !check_stats("Test B (Reshaping Eye +30%)", px_b, src_ref, true)) return false;

  // Test C: Beauty color only (Skin Brightness = +30%)
  FilterSettings sc = base;
  sc.fx_reshape_enabled = false;
  sc.beauty_skin_brightness = 0.30f;
  if (!render_case(sc, false, false, true, px_c) || !check_stats("Test C (Beauty Brightness +30%)", px_c, src_ref, true)) return false;

  // Test D: Beauty smoothing only (Skin Smoothing = 50%, Detail = 50%)
  FilterSettings sd_set = base;
  sd_set.fx_reshape_enabled = false;
  sd_set.beauty_skin_smoothing = 0.50f;
  sd_set.beauty_detail_preservation = 0.50f;
  if (!render_case(sd_set, false, false, true, px_d) || !check_stats("Test D (Beauty Smoothing 50%)", px_d, src_ref, true)) return false;

  // Test E: Combined (Eye +30%, Skin Smoothing 50%, Position Lock)
  FilterSettings se = base;
  se.lock_position = true;
  se.fx_eye_size = 0.30f;
  se.beauty_skin_smoothing = 0.50f;
  if (!render_case(se, false, true, true, px_e) ||
      !check_stats("Test E (Combined + Pos Lock)", px_e, src_ref, true, true)) return false;

  // Transition back to Neutral
  if (!render_case(base, false, true, true, px_back) || !check_stats("Transition Active->Neutral", px_back, src_ref, false)) return false;

  // Test F: New Factory Defaults (126-pt, ExtendedRigid, all 3 locks enabled, Hard Lock, GPU Compute)
  {
    FilterSettings def_s{};
    std::vector<uint8_t> px_def;
    if (!render_case(def_s, true, false, false, px_def) ||
        !check_stats("Test F (Factory Defaults: 126pt ExtendedRigid AllLocks)", px_def, src_ref, true, true)) {
      return false;
    }

    // Reset nonzero reshaping & beauty parameters, then reset groups & all
    FilterSettings mod = def_s;
    mod.fx_reshape_enabled = true;
    mod.fx_eye_size = 0.30f;
    mod.beauty_enabled = true;
    mod.beauty_skin_brightness = 0.30f;
    std::vector<uint8_t> px_mod, px_reset_fx, px_reset_bt, px_reset_all;
    if (!render_case(mod, false, true, true, px_mod) ||
        !check_stats("Reset Flow Active FX+Beauty", px_mod, src_ref, true, true)) {
      return false;
    }
    reset_group(mod, SettingGroup::FacialReshaping);
    if (!render_case(mod, false, false, true, px_reset_fx) ||
        !check_stats("Reset Group FacialReshaping", px_reset_fx, src_ref, true, true)) {
      return false;
    }
    reset_group(mod, SettingGroup::Beauty);
    if (!render_case(mod, false, false, false, px_reset_bt) ||
        !check_stats("Reset Group Beauty", px_reset_bt, src_ref, true, true)) {
      return false;
    }
    reset_all_settings(mod);
    if (!render_case(mod, true, false, false, px_reset_all) ||
        !check_stats("Reset All Settings", px_reset_all, src_ref, true, true)) {
      return false;
    }

    // Portable JSON preset import round-trip into GPU Compute rendering
    FilterSettings fx_preset = def_s;
    fx_preset.fx_reshape_enabled = true;
    fx_preset.fx_eye_size = 0.30f;
    fx_preset.beauty_enabled = true;
    fx_preset.beauty_skin_brightness = 0.30f;
    const std::string json = export_configuration_preset_json(fx_preset, {"GPU Preset Test"}, "0.1.0");
    const PresetImportResult imp = import_configuration_preset_json(json, &def_s);
    if (!imp.ok) {
      std::cerr << "[FAIL] JSON preset import in GPU test failed: " << imp.error << "\n";
      return false;
    }
    std::vector<uint8_t> px_imp;
    if (!render_case(imp.settings, true, true, true, px_imp) ||
        !check_stats("JSON Preset Import (126pt + FX + Beauty)", px_imp, src_ref, true, true)) {
      return false;
    }
  }

  return true;
}

bool run_beauty_slider_effectiveness_tests(ID3D11Device* device,
                                           ID3D11DeviceContext* ctx,
                                           const MaxineSdkLoader& loader,
                                           ID3D11Texture2D* tex,
                                           uint32_t w,
                                           uint32_t h) {
  const std::string cs_path =
      (std::filesystem::path(FACE_LOCK_SOURCE_DIR) / "data" / "shaders" / "face-lock-compute.hlsl").string();
  GpuComputePipeline gpu;
  std::string err;
  if (!gpu.ensure_initialized(device, cs_path, &err)) {
    std::cerr << "[FAIL] Beauty test GpuComputePipeline init failed: " << err << "\n";
    return false;
  }

  D3D11CudaInterop interop;
  LandmarkTracker tracker;
  if (!tracker.ensure_initialized(loader, 68, false, &err) ||
      !interop.transfer_texture_to_bgr(loader, tex, w, h, tracker.stream(), &err)) {
    return false;
  }
  FaceSample sample{};
  if (!tracker.run(interop.bgr_image(), w, h, {1, 1, w, h}, 100'000'000LL, sample, &err) || !sample.valid) {
    return false;
  }

  // 1. Verify b_flags.w == 0.0 in GPU Compute output and updated mask geometry / smile teeth threshold
  D3D11_TEXTURE2D_DESC pdesc{};
  pdesc.Width = 64; pdesc.Height = 1; pdesc.MipLevels = 1; pdesc.ArraySize = 1;
  pdesc.Format = DXGI_FORMAT_R32G32B32A32_FLOAT; pdesc.SampleDesc.Count = 1;
  pdesc.Usage = D3D11_USAGE_DEFAULT; pdesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  ComPtr<ID3D11Texture2D> gpu_params_srv_tex, gpu_params_stg;
  ComPtr<ID3D11ShaderResourceView> gpu_params_srv;
  device->CreateTexture2D(&pdesc, nullptr, &gpu_params_srv_tex);
  device->CreateShaderResourceView(gpu_params_srv_tex.Get(), nullptr, &gpu_params_srv);
  pdesc.Usage = D3D11_USAGE_STAGING; pdesc.BindFlags = 0; pdesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  device->CreateTexture2D(&pdesc, nullptr, &gpu_params_stg);

  // Create a smile variant with mouth_open ~ 0.16 (above new 0.12 threshold)
  FaceSample smile_sample = sample;
  if (smile_sample.landmarks_px.size() >= 68) {
    const float mouth_w = std::hypot(smile_sample.landmarks_px[54].x - smile_sample.landmarks_px[48].x,
                                     smile_sample.landmarks_px[54].y - smile_sample.landmarks_px[48].y);
    const Vec2 mc = {
        0.5f * (smile_sample.landmarks_px[62].x + smile_sample.landmarks_px[66].x),
        0.5f * (smile_sample.landmarks_px[62].y + smile_sample.landmarks_px[66].y)};
    smile_sample.landmarks_px[62] = {mc.x, mc.y - 0.08f * mouth_w};
    smile_sample.landmarks_px[66] = {mc.x, mc.y + 0.08f * mouth_w};
  }

  FilterSettings bt_s{};
  bt_s.geometry_backend = GeometryBackend::GpuCompute;
  bt_s.beauty_enabled = true;
  bt_s.beauty_skin_smoothing = 0.80f;
  bt_s.beauty_detail_preservation = 1.0f; // Factory default
  bt_s.beauty_teeth_whitening = 0.80f;
  const GpuFrameConfig bt_cfg = build_gpu_frame_config(bt_s, smile_sample, w, h, w, h, 0.01666f, 1, true, false, false);
  if (!gpu.execute(ctx, bt_cfg, smile_sample, gpu_params_srv_tex.Get(), &err)) {
    std::cerr << "[FAIL] Beauty test gpu.execute failed: " << err << "\n";
    return false;
  }

  std::array<float, 64 * 4> gp{};
  {
    D3D11_MAPPED_SUBRESOURCE m{};
    ctx->CopyResource(gpu_params_stg.Get(), gpu_params_srv_tex.Get());
    ctx->Map(gpu_params_stg.Get(), 0, D3D11_MAP_READ, 0, &m);
    std::memcpy(gp.data(), m.pData, sizeof(gp));
    ctx->Unmap(gpu_params_stg.Get(), 0);
  }
  const float bf_w = gp[27 * 4 + 3];
  const float teeth_ow = gp[47 * 4 + 0];
  if (bf_w > 0.5f) {
    std::cerr << "[FAIL] b_flags.w must be 0.0 in GPU Compute output (got " << bf_w << ")\n";
    return false;
  }
  if (teeth_ow < 0.30f) {
    std::cerr << "[FAIL] Smile teeth_ow too low at mouth_open=0.10 (got " << teeth_ow << ")\n";
    return false;
  }

  // Verify CPU FaceMaskTracker parity for smile teeth_region & eye_bright radii
  FaceTrackingFrame tf{};
  tf.source_width = w;
  tf.source_height = h;
  tf.faces.resize(1);
  tf.faces[0].sample = &smile_sample;
  tf.faces[0].geometry = extract_face_geometry(smile_sample, TrackingAnchor::WeightedLandmarks, 0.15f);
  tf.faces[0].semantic = extract_semantic_landmarks(smile_sample);
  tf.faces[0].landmarks_valid = tf.faces[0].semantic.valid;
  tf.faces[0].tracking_confidence = smile_sample.quality;
  FaceMaskTracker cpu_mask_tracker;
  const BeautyMaskParams cpu_masks = cpu_mask_tracker.update(tf, {100'000'000LL, 0.01666f, 1, 1});
  if (!cpu_masks.valid || !cpu_masks.teeth_region.active || cpu_masks.teeth_region.strength < 0.30f) {
    std::cerr << "[FAIL] CPU FaceMaskTracker teeth_region inactive at mouth_open=0.10\n";
    return false;
  }

  // 2. Render & verify actual pixel deltas for each fixed beauty slider in linear sRGB space
  const char* beauty_hlsl = R"(
    Texture2D image : register(t0);
    Texture2D gpu_params : register(t1);
    SamplerState linear_clamp : register(s0);
    SamplerState point_clamp : register(s1);
    cbuffer CB : register(b0) { float4 sizes; float4 flags; };
    struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    VSOut VSMain(uint id : SV_VertexID) {
      VSOut o;
      float2 uv = float2((id << 1) & 2, id & 2);
      o.uv = uv;
      o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
      return o;
    }
    float4 LoadGpuParam(float idx) {
      return gpu_params.Sample(point_clamp, float2((idx + 0.5) / 64.0, 0.5));
    }
    float EllipseMask(float2 p, float4 cr, float2 u, float2 v, float fs) {
      float2 d = p - cr.xy;
      float nx = dot(d, u) / max(cr.z, 1.0);
      float ny = dot(d, v) / max(cr.w, 1.0);
      return 1.0 - smoothstep(fs, 1.0, sqrt(nx * nx + ny * ny));
    }
    float ComputeSkinMaskParams(float2 p, float4 fcr, float4 fuv,
        float4 re_cr, float4 re_ax, float4 le_cr, float4 le_ax,
        float4 rb_cr, float4 lb_cr, float4 mo_cr, float4 no_cr) {
      float2 fu = fuv.xy, fv = fuv.zw;
      float outer = EllipseMask(p, fcr, fu, fv, 0.55);
      if (outer <= 0.001) return 0.0;
      float prot = (1.0 - EllipseMask(p, re_cr, re_ax.xy, float2(-re_ax.y, re_ax.x), 0.45) * re_ax.z) *
                   (1.0 - EllipseMask(p, le_cr, le_ax.xy, float2(-le_ax.y, le_ax.x), 0.45) * le_ax.z) *
                   (1.0 - EllipseMask(p, rb_cr, fu, fv, 0.45)) *
                   (1.0 - EllipseMask(p, lb_cr, fu, fv, 0.45)) *
                   (1.0 - EllipseMask(p, mo_cr, fu, fv, 0.50)) *
                   (1.0 - EllipseMask(p, no_cr, fu, fv, 0.40) * 0.90);
      return saturate(outer * prot);
    }
    float4 PSMain(VSOut v_in) : SV_Target {
      float2 src_px = v_in.uv * sizes.xy;
      float4 orig = image.Sample(linear_clamp, v_in.uv);
      float3 rgb = orig.rgb;
      float4 bf = LoadGpuParam(27.0);
      float4 bfuv = LoadGpuParam(30.0);
      float4 btex = LoadGpuParam(31.0);
      float4 bcol = LoadGpuParam(32.0);
      float4 bret = LoadGpuParam(33.0);
      float4 re_cr = LoadGpuParam(34.0), re_ax = LoadGpuParam(35.0);
      float4 le_cr = LoadGpuParam(36.0), le_ax = LoadGpuParam(37.0);
      float4 fcr = LoadGpuParam(29.0);
      float4 rb_cr = LoadGpuParam(38.0), lb_cr = LoadGpuParam(39.0);
      float4 mo_cr = LoadGpuParam(40.0), no_cr = LoadGpuParam(41.0);
      float4 ue_r_cr = LoadGpuParam(42.0), ue_l_cr = LoadGpuParam(43.0);
      float4 eb_r_cr = LoadGpuParam(44.0), eb_l_cr = LoadGpuParam(45.0);
      float4 t_cr = LoadGpuParam(46.0), t_st = LoadGpuParam(47.0);
      float skin_m = ComputeSkinMaskParams(src_px, fcr, bfuv, re_cr, re_ax, le_cr, le_ax, rb_cr, lb_cr, mo_cr, no_cr);
      if (bf.x > 0.5 && skin_m > 0.005) {
        float2 s1 = float2(2.5 / sizes.x, 2.5 / sizes.y);
        float2 s2 = float2(10.0 / sizes.x, 10.0 / sizes.y);
        float3 fine_b = (image.Sample(linear_clamp, v_in.uv + float2(s1.x, 0)).rgb +
                         image.Sample(linear_clamp, v_in.uv - float2(s1.x, 0)).rgb +
                         image.Sample(linear_clamp, v_in.uv + float2(0, s1.y)).rgb +
                         image.Sample(linear_clamp, v_in.uv - float2(0, s1.y)).rgb) * 0.25;
        float3 coarse_b = (image.Sample(linear_clamp, v_in.uv + float2(s2.x, 0)).rgb +
                           image.Sample(linear_clamp, v_in.uv - float2(s2.x, 0)).rgb +
                           image.Sample(linear_clamp, v_in.uv + float2(0, s2.y)).rgb +
                           image.Sample(linear_clamp, v_in.uv - float2(0, s2.y)).rgb) * 0.25;
        float3 fine_detail = rgb - fine_b;
        float3 med_detail = fine_b - coarse_b;
        float med_keep = saturate(1.0 - max(btex.x * 0.92, btex.z * 0.95));
        float fine_cut = max(btex.x * lerp(0.92, 0.35, btex.y), btex.z * 0.30);
        float fine_keep = saturate(1.0 - fine_cut);
        float3 retouched = coarse_b + med_keep * med_detail + fine_keep * fine_detail;
        if (btex.w > 0.005) {
          float luma_c = dot(coarse_b, float3(0.2126, 0.7152, 0.0722));
          float luma_r = dot(retouched, float3(0.2126, 0.7152, 0.0722));
          float3 luma_even = retouched * (lerp(luma_r, luma_c, 0.65 * btex.w) / max(luma_r, 0.001));
          float3 color_even = coarse_b + fine_detail * 0.85;
          retouched = lerp(luma_even, color_even, 0.55 * btex.w);
        }
        rgb = lerp(rgb, max(retouched, 0.0), skin_m);
      }
      if (bf.y > 0.5 && skin_m > 0.005) {
        float3 c = rgb;
        if (bcol.w > 0.005) {
          float luma = dot(c, float3(0.2126, 0.7152, 0.0722));
          float luma_srgb = pow(max(luma, 0.0), 1.0 / 2.2);
          float hi = smoothstep(0.52, 0.88, luma_srgb);
          c = c * (1.0 - 0.55 * bcol.w * hi);
        }
        rgb = lerp(rgb, c, skin_m);
      }
      if (bf.z > 0.5) {
        if (bret.x > 0.005) {
          float ue_r = EllipseMask(src_px, ue_r_cr, re_ax.xy, float2(-re_ax.y, re_ax.x), 0.25);
          float ue_l = EllipseMask(src_px, ue_l_cr, le_ax.xy, float2(-le_ax.y, le_ax.x), 0.25);
          float ue = saturate(max(ue_r, ue_l) * (1.0 - EllipseMask(src_px, re_cr, re_ax.xy, float2(-re_ax.y, re_ax.x), 0.45)) *
                              (1.0 - EllipseMask(src_px, le_cr, le_ax.xy, float2(-le_ax.y, le_ax.x), 0.45)));
          float lift = bret.x * 0.42 * ue;
          rgb = rgb + rgb * lift + lift * 0.045;
        }
        if (bret.y > 0.005) {
          float eb = max(EllipseMask(src_px, eb_r_cr, re_ax.xy, float2(-re_ax.y, re_ax.x), 0.35),
                         EllipseMask(src_px, eb_l_cr, le_ax.xy, float2(-le_ax.y, le_ax.x), 0.35));
          float luma = dot(rgb, float3(0.2126, 0.7152, 0.0722));
          float luma_srgb = pow(max(luma, 0.0), 1.0 / 2.2);
          float sclera_lik = smoothstep(0.28, 0.62, luma_srgb);
          rgb = rgb + rgb * (bret.y * 0.55 * eb * sclera_lik) + (bret.y * 0.025 * eb * sclera_lik);
        }
        if (bret.z > 0.005 && t_st.x > 0.01) {
          float tm = EllipseMask(src_px, t_cr, bfuv.xy, bfuv.zw, 0.30) * t_st.x;
          float3 rgb_srgb = pow(max(rgb, 0.0), 1.0 / 2.2);
          float chroma_s = max(rgb_srgb.r, max(rgb_srgb.g, rgb_srgb.b)) - min(rgb_srgb.r, min(rgb_srgb.g, rgb_srgb.b));
          float luma_s = dot(rgb_srgb, float3(0.2126, 0.7152, 0.0722));
          float tooth_lik = smoothstep(0.32, 0.65, luma_s) * (1.0 - smoothstep(0.18, 0.42, chroma_s));
          float tw = saturate(tm * tooth_lik * bret.z);
          float luma = dot(rgb, float3(0.2126, 0.7152, 0.0722));
          float3 whitened = lerp(rgb, float3(luma, luma, luma) * 1.35 + 0.03, 0.75);
          rgb = lerp(rgb, min(whitened, float3(0.98, 0.98, 0.98)), tw);
        }
      }
      return float4(saturate(rgb), orig.a);
    }
  )";

  ComPtr<ID3DBlob> vs_b, ps_b, err_b;
  if (FAILED(D3DCompile(beauty_hlsl, std::strlen(beauty_hlsl), nullptr, nullptr, nullptr, "VSMain", "vs_5_0", 0, 0, &vs_b, &err_b)) ||
      FAILED(D3DCompile(beauty_hlsl, std::strlen(beauty_hlsl), nullptr, nullptr, nullptr, "PSMain", "ps_5_0", 0, 0, &ps_b, &err_b))) {
    std::cerr << "[FAIL] Beauty effectiveness test shader compile failed\n";
    return false;
  }
  ComPtr<ID3D11VertexShader> vs;
  ComPtr<ID3D11PixelShader> ps;
  device->CreateVertexShader(vs_b->GetBufferPointer(), vs_b->GetBufferSize(), nullptr, &vs);
  device->CreatePixelShader(ps_b->GetBufferPointer(), ps_b->GetBufferSize(), nullptr, &ps);

  // Use SRGB SRV + SRGB RTV to match OBS's linear-space beauty rendering
  D3D11_SHADER_RESOURCE_VIEW_DESC srv_d{};
  srv_d.Format = DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
  srv_d.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
  srv_d.Texture2D.MipLevels = 1;
  ComPtr<ID3D11ShaderResourceView> src_srgb_srv;
  device->CreateShaderResourceView(tex, &srv_d, &src_srgb_srv);

  D3D11_TEXTURE2D_DESC odesc{};
  odesc.Width = w; odesc.Height = h; odesc.MipLevels = 1; odesc.ArraySize = 1;
  odesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM_SRGB; odesc.SampleDesc.Count = 1;
  odesc.Usage = D3D11_USAGE_DEFAULT; odesc.BindFlags = D3D11_BIND_RENDER_TARGET;
  ComPtr<ID3D11Texture2D> out_tex, stg_tex;
  ComPtr<ID3D11RenderTargetView> out_rtv;
  device->CreateTexture2D(&odesc, nullptr, &out_tex);
  device->CreateRenderTargetView(out_tex.Get(), nullptr, &out_rtv);
  odesc.Usage = D3D11_USAGE_STAGING; odesc.BindFlags = 0; odesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  device->CreateTexture2D(&odesc, nullptr, &stg_tex);

  struct CB { float sizes[4]; float flags[4]; };
  D3D11_BUFFER_DESC cbd{sizeof(CB), D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0};
  ComPtr<ID3D11Buffer> cb;
  device->CreateBuffer(&cbd, nullptr, &cb);

  D3D11_SAMPLER_DESC sd{};
  sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
  sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
  ComPtr<ID3D11SamplerState> samp_lin, samp_pt;
  device->CreateSamplerState(&sd, &samp_lin);
  sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
  device->CreateSamplerState(&sd, &samp_pt);

  auto render_and_count_diff = [&](const FilterSettings& s, const std::vector<uint8_t>& ref,
                                   uint32_t min_changed_px, const char* label) -> bool {
    const GpuFrameConfig cfg = build_gpu_frame_config(s, smile_sample, w, h, w, h, 0.01666f, 1, false, false, false);
    if (!gpu.execute(ctx, cfg, smile_sample, gpu_params_srv_tex.Get(), nullptr)) return false;

    D3D11_MAPPED_SUBRESOURCE m{};
    ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m);
    CB cdata{{static_cast<float>(w), static_cast<float>(h), static_cast<float>(w), static_cast<float>(h)}, {0, 0, 0, 0}};
    std::memcpy(m.pData, &cdata, sizeof(CB));
    ctx->Unmap(cb.Get(), 0);

    D3D11_VIEWPORT vp{0, 0, static_cast<float>(w), static_cast<float>(h), 0, 1};
    ID3D11RenderTargetView* rtv = out_rtv.Get();
    ID3D11ShaderResourceView* srvs[2] = {src_srgb_srv.Get(), gpu_params_srv.Get()};
    ID3D11SamplerState* samps[2] = {samp_lin.Get(), samp_pt.Get()};
    ID3D11Buffer* cbs[1] = {cb.Get()};
    ctx->OMSetRenderTargets(1, &rtv, nullptr);
    ctx->RSSetViewports(1, &vp);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->IASetInputLayout(nullptr);
    ctx->VSSetShader(vs.Get(), nullptr, 0);
    ctx->PSSetShader(ps.Get(), nullptr, 0);
    ctx->PSSetConstantBuffers(0, 1, cbs);
    ctx->PSSetShaderResources(0, 2, srvs);
    ctx->PSSetSamplers(0, 2, samps);
    ctx->Draw(3, 0);
    ID3D11ShaderResourceView* null_srvs[2] = {nullptr, nullptr};
    ctx->PSSetShaderResources(0, 2, null_srvs);

    ctx->CopyResource(stg_tex.Get(), out_tex.Get());
    ctx->Map(stg_tex.Get(), 0, D3D11_MAP_READ, 0, &m);
    uint32_t diff_cnt = 0;
    for (uint32_t y = 0; y < h; ++y) {
      const uint8_t* row = static_cast<const uint8_t*>(m.pData) + y * m.RowPitch;
      for (uint32_t x = 0; x < w; ++x) {
        const size_t i = (static_cast<size_t>(y) * w + x) * 4;
        if (std::abs(int(row[x * 4]) - int(ref[i])) > 2 ||
            std::abs(int(row[x * 4 + 1]) - int(ref[i + 1])) > 2 ||
            std::abs(int(row[x * 4 + 2]) - int(ref[i + 2])) > 2) {
          ++diff_cnt;
        }
      }
    }
    ctx->Unmap(stg_tex.Get(), 0);
    if (diff_cnt < min_changed_px) {
      std::cerr << "[FAIL] Beauty slider '" << label << "' changed too few pixels ("
                << diff_cnt << " < " << min_changed_px << ")\n";
      return false;
    }
    std::cout << "[PASS] Beauty slider '" << label << "': changed_px=" << diff_cnt << "\n";
    return true;
  };

  std::vector<uint8_t> src_ref(static_cast<size_t>(w) * h * 4);
  {
    D3D11_TEXTURE2D_DESC rdesc{};
    rdesc.Width = w; rdesc.Height = h; rdesc.MipLevels = 1; rdesc.ArraySize = 1;
    rdesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM; rdesc.SampleDesc.Count = 1;
    rdesc.Usage = D3D11_USAGE_STAGING; rdesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> ref_stg;
    device->CreateTexture2D(&rdesc, nullptr, &ref_stg);
    ctx->CopyResource(ref_stg.Get(), tex);
    D3D11_MAPPED_SUBRESOURCE m{};
    ctx->Map(ref_stg.Get(), 0, D3D11_MAP_READ, 0, &m);
    for (uint32_t y = 0; y < h; ++y) {
      std::memcpy(src_ref.data() + y * w * 4, static_cast<const uint8_t*>(m.pData) + y * m.RowPitch, w * 4);
    }
    ctx->Unmap(ref_stg.Get(), 0);
  }

  FilterSettings s_base{};
  s_base.geometry_backend = GeometryBackend::GpuCompute;
  s_base.facial_mask_backend = FacialMaskBackend::AnalyticalGpu;
  s_base.beauty_enabled = true;

  FilterSettings s_smooth = s_base;
  s_smooth.beauty_skin_smoothing = 0.80f;
  s_smooth.beauty_detail_preservation = 1.0f; // Factory default must still visibly smooth!
  if (!render_and_count_diff(s_smooth, src_ref, 500, "Skin Smoothing 80% @ Detail 100%")) return false;

  FilterSettings s_even = s_base;
  s_even.beauty_tone_evenness = 0.80f;
  if (!render_and_count_diff(s_even, src_ref, 500, "Tone Evenness 80%")) return false;

  FilterSettings s_shine = s_base;
  s_shine.beauty_shine_reduction = 0.80f;
  if (!render_and_count_diff(s_shine, src_ref, 100, "Shine Reduction 80% (sRGB linear-corrected)")) return false;

  FilterSettings s_ue = s_base;
  s_ue.beauty_under_eye = 0.80f;
  if (!render_and_count_diff(s_ue, src_ref, 100, "Under-Eye Correction 80%")) return false;

  FilterSettings s_eb = s_base;
  s_eb.beauty_eye_brightening = 0.80f;
  if (!render_and_count_diff(s_eb, src_ref, 20, "Eye Brightening 80%")) return false;

  return true;
}

bool run_face_mesh_3d_mask_tests(ID3D11Device* device,
                                 ID3D11DeviceContext* ctx,
                                 const MaxineSdkLoader& loader,
                                 ID3D11Texture2D* tex,
                                 uint32_t w,
                                 uint32_t h) {
  std::string err;
  D3D11CudaInterop interop;
  LandmarkTracker tracker;
  if (!tracker.ensure_initialized(loader, 126, false, &err, true) ||
      !interop.transfer_texture_to_bgr(loader, tex, w, h, tracker.stream(), &err)) {
    std::cerr << "[FAIL] FaceMesh3D init/interop failed: " << err << "\n";
    return false;
  }
  if (!tracker.is_face_mesh_active()) {
    std::cerr << "[FAIL] Expected Face3DReconstruction to be active on NVIDIA AR SDK 0.8.7\n";
    return false;
  }

  FaceSample sample{};
  if (!tracker.run(interop.bgr_image(), w, h, {1, 1, w, h}, 100'000'000LL, sample, &err) ||
      !sample.valid || !sample.face_mesh.valid) {
    std::cerr << "[FAIL] FaceMesh3D run failed or face_mesh invalid: " << err << "\n";
    return false;
  }
  if (sample.face_mesh.vertices.size() < 500 || sample.face_mesh.triangles.size() < 500 ||
      !sample.face_mesh.rendering_params.valid) {
    std::cerr << "[FAIL] FaceMesh3D geometry incomplete: verts=" << sample.face_mesh.vertices.size()
              << " tris=" << sample.face_mesh.triangles.size() << "\n";
    return false;
  }

  const std::string cs_path =
      (std::filesystem::path(FACE_LOCK_SOURCE_DIR) / "data" / "shaders" / "face-lock-compute.hlsl").string();
  GpuComputePipeline gpu;
  if (!gpu.ensure_initialized(device, cs_path, &err)) {
    std::cerr << "[FAIL] FaceMesh3D GpuComputePipeline init failed: " << err << "\n";
    return false;
  }

  D3D11_TEXTURE2D_DESC pdesc{};
  pdesc.Width = 64; pdesc.Height = 1; pdesc.MipLevels = 1; pdesc.ArraySize = 1;
  pdesc.Format = DXGI_FORMAT_R32G32B32A32_FLOAT; pdesc.SampleDesc.Count = 1;
  pdesc.Usage = D3D11_USAGE_DEFAULT; pdesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  ComPtr<ID3D11Texture2D> gpu_params_tex;
  device->CreateTexture2D(&pdesc, nullptr, &gpu_params_tex);

  FilterSettings fs{};
  fs.geometry_backend = GeometryBackend::GpuCompute;
  fs.beauty_enabled = true;
  fs.beauty_skin_smoothing = 0.50f;
  const GpuFrameConfig cfg = build_gpu_frame_config(fs, sample, w, h, w, h, 0.01666f, 1, true, false, false);
  if (!gpu.execute(ctx, cfg, sample, gpu_params_tex.Get(), &err)) {
    std::cerr << "[FAIL] FaceMesh3D gpu.execute failed: " << err << "\n";
    return false;
  }

  constexpr uint32_t kDim = 384u;
  D3D11_TEXTURE2D_DESC mdesc{};
  mdesc.Width = kDim; mdesc.Height = kDim; mdesc.MipLevels = 1; mdesc.ArraySize = 1;
  mdesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM; mdesc.SampleDesc.Count = 1;
  mdesc.Usage = D3D11_USAGE_DEFAULT; mdesc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
  ComPtr<ID3D11Texture2D> mask_tex, stg_tex;
  device->CreateTexture2D(&mdesc, nullptr, &mask_tex);
  mdesc.Usage = D3D11_USAGE_STAGING; mdesc.BindFlags = 0; mdesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  device->CreateTexture2D(&mdesc, nullptr, &stg_tex);

  FaceMeshMaskRenderer renderer;
  if (!renderer.ensure_initialized(device, &err) ||
      !renderer.render(ctx, mask_tex.Get(), kDim, sample.face_mesh, w, h,
                       gpu_params_tex.Get(), true, 0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h),
                       0.0f, 0.0f, &err)) {
    std::cerr << "[FAIL] FaceMeshMaskRenderer render failed: " << err << "\n";
    return false;
  }

  auto count_mask_px = [&]() -> std::pair<uint32_t, uint32_t> {
    D3D11_MAPPED_SUBRESOURCE m{};
    ctx->CopyResource(stg_tex.Get(), mask_tex.Get());
    ctx->Map(stg_tex.Get(), 0, D3D11_MAP_READ, 0, &m);
    uint32_t lit = 0, feather = 0;
    for (uint32_t y = 0; y < kDim; ++y) {
      const uint8_t* row = static_cast<const uint8_t*>(m.pData) + y * m.RowPitch;
      for (uint32_t x = 0; x < kDim; ++x) {
        const uint8_t r = row[x * 4 + 2];
        if (r > 128) ++lit;
        if (r > 0 && r < 255) ++feather;
      }
    }
    ctx->Unmap(stg_tex.Get(), 0);
    return {lit, feather};
  };

  const auto [lit_cnt, feather_cnt] = count_mask_px();
  const uint32_t total_px = kDim * kDim;
  const float cov = static_cast<float>(lit_cnt) / static_cast<float>(total_px);
  if (cov < 0.10f || cov > 0.85f || feather_cnt < 50) {
    std::cerr << "[FAIL] FaceMesh3D mask coverage unexpected: lit=" << lit_cnt
              << " (" << (cov * 100.0f) << "%), feather=" << feather_cnt << "\n";
    return false;
  }

  // Verify Mask Width (+25%) and Mask Height Top (+25%) expand the 3D mask coverage
  fs.beauty_mask_width = 0.25f;
  fs.beauty_mask_top = 0.25f;
  const GpuFrameConfig cfg_exp = build_gpu_frame_config(fs, sample, w, h, w, h, 0.01666f, 1, false, false, false);
  if (!gpu.execute(ctx, cfg_exp, sample, gpu_params_tex.Get(), &err) ||
      !renderer.render(ctx, mask_tex.Get(), kDim, sample.face_mesh, w, h,
                       gpu_params_tex.Get(), true, 0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h),
                       fs.beauty_mask_width, fs.beauty_mask_top, &err)) {
    std::cerr << "[FAIL] FaceMesh3D expanded render failed: " << err << "\n";
    return false;
  }
  const auto [lit_exp, feather_exp] = count_mask_px();
  if (lit_exp <= lit_cnt) {
    std::cerr << "[FAIL] FaceMesh3D width/top +25% did not expand mask (base=" << lit_cnt
              << ", expanded=" << lit_exp << ")\n";
    return false;
  }

  std::cout << "[PASS] FaceMesh3D GPU mask rasterization: verts=" << sample.face_mesh.vertices.size()
            << ", tris=" << sample.face_mesh.triangles.size()
            << ", coverage=" << (cov * 100.0f) << "% (expanded=" << lit_exp
            << " > " << lit_cnt << "), feather_px=" << feather_cnt << "\n";

  // Verify 3D wireframe diagnostic rendering
  D3D11_TEXTURE2D_DESC wdesc{};
  wdesc.Width = w; wdesc.Height = h; wdesc.MipLevels = 1; wdesc.ArraySize = 1;
  wdesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM; wdesc.SampleDesc.Count = 1;
  wdesc.Usage = D3D11_USAGE_DEFAULT; wdesc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
  ComPtr<ID3D11Texture2D> wf_tex, wf_stg;
  device->CreateTexture2D(&wdesc, nullptr, &wf_tex);
  wdesc.Usage = D3D11_USAGE_STAGING; wdesc.BindFlags = 0; wdesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  device->CreateTexture2D(&wdesc, nullptr, &wf_stg);

  if (!renderer.render_wireframe(ctx, wf_tex.Get(), w, h, sample.face_mesh, w, h,
                                 fs.beauty_mask_width, fs.beauty_mask_top, &err)) {
    std::cerr << "[FAIL] FaceMeshMaskRenderer render_wireframe failed: " << err << "\n";
    return false;
  }
  uint32_t wf_px = 0;
  {
    D3D11_MAPPED_SUBRESOURCE m{};
    ctx->CopyResource(wf_stg.Get(), wf_tex.Get());
    ctx->Map(wf_stg.Get(), 0, D3D11_MAP_READ, 0, &m);
    for (uint32_t y = 0; y < h; ++y) {
      const uint8_t* row = static_cast<const uint8_t*>(m.pData) + y * m.RowPitch;
      for (uint32_t x = 0; x < w; ++x) {
        if (row[x * 4 + 3] > 128) ++wf_px;
      }
    }
    ctx->Unmap(wf_stg.Get(), 0);
  }
  if (wf_px < 500) {
    std::cerr << "[FAIL] FaceMesh3D wireframe rendered too few pixels (" << wf_px << ")\n";
    return false;
  }

  // Also verify _TYPELESS render target (matches OBS GS_RGBA) succeeds cleanly
  D3D11_TEXTURE2D_DESC tdesc{};
  tdesc.Width = w; tdesc.Height = h; tdesc.MipLevels = 1; tdesc.ArraySize = 1;
  tdesc.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS; tdesc.SampleDesc.Count = 1;
  tdesc.Usage = D3D11_USAGE_DEFAULT; tdesc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
  ComPtr<ID3D11Texture2D> typeless_wf_tex;
  device->CreateTexture2D(&tdesc, nullptr, &typeless_wf_tex);
  if (!renderer.render_wireframe(ctx, typeless_wf_tex.Get(), w, h, sample.face_mesh, w, h,
                                 fs.beauty_mask_width, fs.beauty_mask_top, &err)) {
    std::cerr << "[FAIL] FaceMeshMaskRenderer _TYPELESS render_wireframe failed: " << err << "\n";
    return false;
  }

  std::cout << "[PASS] FaceMesh3D wireframe overlay: wf_px=" << wf_px << " (incl. _TYPELESS RTV)\n";
  return true;
}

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
  const bool ok_fx45 = run_fx4_fx5_gpu_benchmark(device.Get(), ctx.Get(), loader, tex.Get(), w, h);
  const bool ok_bench = run_all_sample_images_geometry_benchmark(device.Get(), loader);
  const bool ok_blank = run_blank_frame_failure_test(device.Get(), loader);
  const bool ok_gpu4_parity = run_gpu_compute_parity_and_fallback_tests(device.Get(), ctx.Get(), loader, tex.Get(), w, h);
  const bool ok_gpu4_active = run_active_effect_gpu_compute_rendering_tests(device.Get(), ctx.Get(), loader, tex.Get(), w, h);
  const bool ok_beauty_eff = run_beauty_slider_effectiveness_tests(device.Get(), ctx.Get(), loader, tex.Get(), w, h);
  const bool ok_face_mesh = run_face_mesh_3d_mask_tests(device.Get(), ctx.Get(), loader, tex.Get(), w, h);
  const bool ok_gpu4_bench = run_gpu0_to_gpu4_benchmarks(device.Get(), ctx.Get(), loader, tex.Get(), w, h);

  tex.Reset();
  ctx.Reset();
  device.Reset();
  CoUninitialize();

  if (!ok_srgb || !ok_typeless || !ok68 || !ok126 || !ok_switch || !ok_fx || !ok_fx45 ||
      !ok_bench || !ok_blank || !ok_gpu4_parity || !ok_gpu4_active || !ok_beauty_eff ||
      !ok_face_mesh || !ok_gpu4_bench) {
    return 1;
  }
  std::cout << "ALL GPU REGRESSION TESTS PASSED.\n";
  return 0;
}
