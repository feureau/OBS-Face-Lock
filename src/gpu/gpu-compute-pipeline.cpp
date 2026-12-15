#include "gpu/gpu-compute-pipeline.hpp"

#include <d3dcompiler.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace face_lock {
namespace {

constexpr uint32_t kMaxLandmarks = 126u;
constexpr uint32_t kStateFloat4Count = 40u; // 640 bytes persistent GPU temporal state

struct LandmarkFloat4 {
  float x;
  float y;
  float conf;
  float pad;
};

template <typename T>
void safe_release(T*& p) {
  if (p) {
    p->Release();
    p = nullptr;
  }
}

std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
  if (n <= 0) return {};
  std::wstring out(static_cast<size_t>(n - 1), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), n);
  return out;
}

} // namespace

GpuFrameConfig build_gpu_frame_config(const FilterSettings& s,
                                      const FaceSample& sample,
                                      uint32_t src_w,
                                      uint32_t src_h,
                                      uint32_t out_w,
                                      uint32_t out_h,
                                      float dt_sec,
                                      uint64_t generation,
                                      bool full_reset,
                                      bool recalibrate,
                                      bool use_disp_map_hint) {
  GpuFrameConfig cfg{};
  cfg.src_w = src_w;
  cfg.src_h = src_h;
  cfg.out_w = out_w;
  cfg.out_h = out_h;

  cfg.raw_landmark_count = static_cast<uint32_t>(std::min<size_t>(sample.landmarks_px.size(), kMaxLandmarks));
  cfg.geometry_mode = static_cast<uint32_t>(s.stabilization_geometry);
  cfg.tracking_anchor = static_cast<uint32_t>(s.tracking_anchor);

  uint32_t rflags = 0;
  if (full_reset) rflags |= 1u;
  if (recalibrate) rflags |= 2u;
  if (sample.pose.has_value()) rflags |= 4u;
  if (sample.valid) rflags |= 8u;
  cfg.reset_flags = rflags;

  cfg.lock_position = s.lock_position ? 1u : 0u;
  cfg.lock_scale = s.lock_scale ? 1u : 0u;
  cfg.lock_rotation = s.lock_rotation ? 1u : 0u;
  cfg.mirror_horizontal = s.mirror_horizontal ? 1u : 0u;

  cfg.tracking_mode = static_cast<uint32_t>(s.tracking_mode);
  cfg.smoothing_algorithm = static_cast<uint32_t>(s.smoothing_algorithm);
  cfg.adaptive_smoothing = s.adaptive_smoothing ? 1u : 0u;
  cfg.responsive_motion_boost = s.responsive_motion_boost ? 1u : 0u;

  cfg.scale_reference = static_cast<uint32_t>(s.scale_reference);
  cfg.rotation_reference = static_cast<uint32_t>(s.rotation_reference);
  cfg.edge_handling = static_cast<uint32_t>(s.edge_handling);
  cfg.lost_face_action = static_cast<uint32_t>(s.lost_face_action);

  cfg.fx_reshape_enabled = s.fx_reshape_enabled ? 1u : 0u;
  cfg.fx_eye_independent = s.fx_eye_independent ? 1u : 0u;
  cfg.beauty_enabled = s.beauty_enabled ? 1u : 0u;
  cfg.use_disp_map_hint = use_disp_map_hint ? 1u : 0u;

  cfg.generation = static_cast<uint32_t>(generation);
  cfg.lost_face_hold_ms = s.lost_face_hold_ms;
  cfg.lost_face_return_ms = s.lost_face_return_ms;
  cfg.dt_sec = dt_sec;

  cfg.target_x = s.target_x;
  cfg.target_y = s.target_y;
  cfg.zoom = s.zoom;
  cfg.min_avg_conf = 0.15f;

  cfg.position_smoothing = s.position_smoothing;
  cfg.scale_smoothing = s.scale_smoothing;
  cfg.rotation_smoothing = s.rotation_smoothing;
  cfg.motion_responsiveness = s.motion_responsiveness;

  cfg.derivative_cutoff_hz = s.derivative_cutoff_hz;
  cfg.adaptive_min_cutoff_hz = s.adaptive_min_cutoff_hz;
  cfg.adaptive_beta = s.adaptive_beta;
  cfg.smooth_response_ms = static_cast<float>(s.smooth_response_ms);

  cfg.deadzone = s.deadzone;
  cfg.target_face_height = s.target_face_height;
  cfg.scale_min_correction = s.scale_min_correction;
  cfg.scale_max_correction = s.scale_max_correction;

  cfg.rotation_strength = s.rotation_strength;
  cfg.rotation_max_degrees = s.rotation_max_degrees;
  cfg.sample_quality = sample.quality;
  cfg.forced_200px_diag = (s.diagnostic_mode == DiagnosticMode::ForcedTranslation200Px) ? 1.0f : 0.0f;

  if (sample.pose.has_value()) {
    cfg.pose_qx = sample.pose->x;
    cfg.pose_qy = sample.pose->y;
    cfg.pose_qz = sample.pose->z;
    cfg.pose_qw = sample.pose->w;
  }
  cfg.box_x = sample.box_px.x;
  cfg.box_y = sample.box_px.y;
  cfg.box_w = sample.box_px.width;
  cfg.box_h = sample.box_px.height;

  cfg.fx_reshape_strength = s.fx_reshape_strength;
  cfg.fx_eye_size = s.fx_eye_size;
  cfg.fx_eye_left_size = s.fx_eye_left_size;
  cfg.fx_eye_right_size = s.fx_eye_right_size;
  cfg.fx_eye_spacing = s.fx_eye_spacing;
  cfg.fx_eye_vertical = s.fx_eye_vertical;
  cfg.fx_eye_width = s.fx_eye_width;
  cfg.fx_eye_height = s.fx_eye_height;
  cfg.fx_eye_tilt = s.fx_eye_tilt;
  cfg.fx_nose_size = s.fx_nose_size;
  cfg.fx_nose_width = s.fx_nose_width;
  cfg.fx_nose_length = s.fx_nose_length;
  cfg.fx_face_width = s.fx_face_width;
  cfg.fx_cheek_width = s.fx_cheek_width;
  cfg.fx_lower_face_width = s.fx_lower_face_width;
  cfg.fx_jaw_width = s.fx_jaw_width;
  cfg.fx_jaw_shape = s.fx_jaw_shape;
  cfg.fx_chin_length = s.fx_chin_length;
  cfg.fx_chin_width = s.fx_chin_width;
  cfg.fx_lip_size = s.fx_lip_size;
  cfg.fx_lip_thickness = s.fx_lip_thickness;
  cfg.fx_mouth_width = s.fx_mouth_width;
  cfg.fx_cheekbone_width = s.fx_cheekbone_width;

  cfg.beauty_master_strength = s.beauty_master_strength;
  cfg.beauty_skin_smoothing = s.beauty_skin_smoothing;
  cfg.beauty_detail_preservation = s.beauty_detail_preservation;
  cfg.beauty_blemish_softening = s.beauty_blemish_softening;
  cfg.beauty_tone_evenness = s.beauty_tone_evenness;
  cfg.beauty_skin_brightness = s.beauty_skin_brightness;
  cfg.beauty_skin_warmth = s.beauty_skin_warmth;
  cfg.beauty_skin_saturation = s.beauty_skin_saturation;
  cfg.beauty_shine_reduction = s.beauty_shine_reduction;
  cfg.beauty_under_eye = s.beauty_under_eye;
  cfg.beauty_eye_brightening = s.beauty_eye_brightening;
  cfg.beauty_teeth_whitening = s.beauty_teeth_whitening;
  cfg.beauty_mask_width = s.beauty_mask_width;
  cfg.beauty_mask_top = s.beauty_mask_top;
  return cfg;
}

GpuComputePipeline::~GpuComputePipeline() {
  release();
}

void GpuComputePipeline::release() {
  safe_release(staging_tex_);
  safe_release(param_uav_);
  safe_release(param_tex_);
  safe_release(state_uav_);
  safe_release(state_buf_);
  safe_release(landmark_srv_);
  safe_release(landmark_buf_);
  safe_release(config_cb_);
  safe_release(cs_);
  device_ = nullptr;
  initialized_ = false;
  failed_ = false;
}

bool GpuComputePipeline::ensure_initialized(ID3D11Device* device,
                                            const std::string& shader_path,
                                            std::string* error_out) {
  if (initialized_ && device_ == device) {
    return true;
  }
  if (failed_ && device_ == device) {
    if (error_out) *error_out = last_error_;
    return false;
  }
  release();
  if (!device || shader_path.empty()) {
    last_error_ = !device ? "gpu_compute_device_null" : "gpu_compute_shader_path_empty";
    failed_ = true;
    if (error_out) *error_out = last_error_;
    return false;
  }
  device_ = device;

  const std::wstring wpath = utf8_to_wide(shader_path);
  ID3DBlob* cs_blob = nullptr;
  ID3DBlob* err_blob = nullptr;
  HRESULT hr = D3DCompileFromFile(
      wpath.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
      "CSMain", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &cs_blob, &err_blob);
  if (FAILED(hr) || !cs_blob) {
    std::string msg = "D3DCompileFromFile(face-lock-compute.hlsl) failed";
    if (err_blob && err_blob->GetBufferPointer()) {
      msg += ": ";
      msg.append(static_cast<const char*>(err_blob->GetBufferPointer()),
                 err_blob->GetBufferSize());
    }
    safe_release(err_blob);
    safe_release(cs_blob);
    last_error_ = msg;
    failed_ = true;
    if (error_out) *error_out = last_error_;
    return false;
  }
  safe_release(err_blob);

  hr = device_->CreateComputeShader(cs_blob->GetBufferPointer(), cs_blob->GetBufferSize(), nullptr, &cs_);
  safe_release(cs_blob);
  if (FAILED(hr) || !cs_) {
    last_error_ = "CreateComputeShader failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_BUFFER_DESC cb_desc{};
  cb_desc.ByteWidth = sizeof(GpuFrameConfig);
  cb_desc.Usage = D3D11_USAGE_DYNAMIC;
  cb_desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
  cb_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
  hr = device_->CreateBuffer(&cb_desc, nullptr, &config_cb_);
  if (FAILED(hr) || !config_cb_) {
    last_error_ = "CreateBuffer(config_cb) failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_BUFFER_DESC lm_desc{};
  lm_desc.ByteWidth = kMaxLandmarks * sizeof(LandmarkFloat4);
  lm_desc.Usage = D3D11_USAGE_DYNAMIC;
  lm_desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  lm_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
  lm_desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
  lm_desc.StructureByteStride = sizeof(LandmarkFloat4);
  hr = device_->CreateBuffer(&lm_desc, nullptr, &landmark_buf_);
  if (FAILED(hr) || !landmark_buf_) {
    last_error_ = "CreateBuffer(landmark_buf) failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_SHADER_RESOURCE_VIEW_DESC srv_desc{};
  srv_desc.Format = DXGI_FORMAT_UNKNOWN;
  srv_desc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
  srv_desc.Buffer.NumElements = kMaxLandmarks;
  hr = device_->CreateShaderResourceView(landmark_buf_, &srv_desc, &landmark_srv_);
  if (FAILED(hr) || !landmark_srv_) {
    last_error_ = "CreateShaderResourceView(landmark_buf) failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_BUFFER_DESC st_desc{};
  st_desc.ByteWidth = kStateFloat4Count * 16u;
  st_desc.Usage = D3D11_USAGE_DEFAULT;
  st_desc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
  st_desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
  st_desc.StructureByteStride = 16u;
  std::vector<float> zero_state(kStateFloat4Count * 4u, 0.0f);
  D3D11_SUBRESOURCE_DATA st_init{};
  st_init.pSysMem = zero_state.data();
  hr = device_->CreateBuffer(&st_desc, &st_init, &state_buf_);
  if (FAILED(hr) || !state_buf_) {
    last_error_ = "CreateBuffer(state_buf) failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_UNORDERED_ACCESS_VIEW_DESC st_uav_desc{};
  st_uav_desc.Format = DXGI_FORMAT_UNKNOWN;
  st_uav_desc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
  st_uav_desc.Buffer.NumElements = kStateFloat4Count;
  hr = device_->CreateUnorderedAccessView(state_buf_, &st_uav_desc, &state_uav_);
  if (FAILED(hr) || !state_uav_) {
    last_error_ = "CreateUnorderedAccessView(state_buf) failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_TEXTURE2D_DESC ptex_desc{};
  ptex_desc.Width = 64u;
  ptex_desc.Height = 1u;
  ptex_desc.MipLevels = 1u;
  ptex_desc.ArraySize = 1u;
  ptex_desc.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
  ptex_desc.SampleDesc.Count = 1u;
  ptex_desc.Usage = D3D11_USAGE_DEFAULT;
  ptex_desc.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
  hr = device_->CreateTexture2D(&ptex_desc, nullptr, &param_tex_);
  if (FAILED(hr) || !param_tex_) {
    last_error_ = "CreateTexture2D(param_tex) failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_UNORDERED_ACCESS_VIEW_DESC puav_desc{};
  puav_desc.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
  puav_desc.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
  hr = device_->CreateUnorderedAccessView(param_tex_, &puav_desc, &param_uav_);
  if (FAILED(hr) || !param_uav_) {
    last_error_ = "CreateUnorderedAccessView(param_tex) failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  initialized_ = true;
  failed_ = false;
  last_error_.clear();
  return true;
}

bool GpuComputePipeline::execute(ID3D11DeviceContext* ctx,
                                 const GpuFrameConfig& cfg,
                                 const FaceSample& sample,
                                 ID3D11Texture2D* obs_param_tex,
                                 std::string* error_out) {
  if (!initialized_ || !ctx) {
    last_error_ = !initialized_ ? "gpu_compute_not_initialized" : "gpu_compute_ctx_null";
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_MAPPED_SUBRESOURCE mapped{};
  if (FAILED(ctx->Map(config_cb_, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
    last_error_ = "Map(config_cb) failed";
    if (error_out) *error_out = last_error_;
    return false;
  }
  std::memcpy(mapped.pData, &cfg, sizeof(GpuFrameConfig));
  ctx->Unmap(config_cb_, 0);

  if (FAILED(ctx->Map(landmark_buf_, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
    last_error_ = "Map(landmark_buf) failed";
    if (error_out) *error_out = last_error_;
    return false;
  }
  auto* dst = static_cast<LandmarkFloat4*>(mapped.pData);
  const size_t n = std::min<size_t>(sample.landmarks_px.size(), kMaxLandmarks);
  for (size_t i = 0; i < n; ++i) {
    const float c = (i < sample.confidence.size() && std::isfinite(sample.confidence[i]))
                        ? std::clamp(sample.confidence[i], 0.0f, 1.0f)
                        : 1.0f;
    dst[i] = {sample.landmarks_px[i].x, sample.landmarks_px[i].y, c, 0.0f};
  }
  for (size_t i = n; i < kMaxLandmarks; ++i) {
    dst[i] = {0.0f, 0.0f, 0.0f, 0.0f};
  }
  ctx->Unmap(landmark_buf_, 0);

  // Save & restore D3D11 Compute Shader bindings cleanly
  ID3D11ComputeShader* prev_cs = nullptr;
  ID3D11Buffer* prev_cb = nullptr;
  ID3D11ShaderResourceView* prev_srv = nullptr;
  ID3D11UnorderedAccessView* prev_uavs[2] = {nullptr, nullptr};
  ctx->CSGetShader(&prev_cs, nullptr, nullptr);
  ctx->CSGetConstantBuffers(0, 1, &prev_cb);
  ctx->CSGetShaderResources(0, 1, &prev_srv);
  ctx->CSGetUnorderedAccessViews(0, 2, prev_uavs);

  ID3D11UnorderedAccessView* uavs[2] = {param_uav_, state_uav_};
  ID3D11UnorderedAccessView* null_uavs[2] = {nullptr, nullptr};
  ID3D11ShaderResourceView* null_srv = nullptr;
  ID3D11Buffer* null_cb = nullptr;

  ctx->CSSetShader(cs_, nullptr, 0);
  ctx->CSSetConstantBuffers(0, 1, &config_cb_);
  ctx->CSSetShaderResources(0, 1, &landmark_srv_);
  ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
  ctx->Dispatch(1, 1, 1);

  // Unbind UAVs before CopyResource / SRV usage to avoid D3D11 hazard warnings
  ctx->CSSetUnorderedAccessViews(0, 2, null_uavs, nullptr);
  ctx->CSSetShaderResources(0, 1, &null_srv);
  ctx->CSSetConstantBuffers(0, 1, &null_cb);
  ctx->CSSetShader(prev_cs, nullptr, 0);
  ctx->CSSetConstantBuffers(0, 1, &prev_cb);
  ctx->CSSetShaderResources(0, 1, &prev_srv);
  ctx->CSSetUnorderedAccessViews(0, 2, prev_uavs, nullptr);

  safe_release(prev_cs);
  safe_release(prev_cb);
  safe_release(prev_srv);
  safe_release(prev_uavs[0]);
  safe_release(prev_uavs[1]);

  if (obs_param_tex) {
    ctx->CopyResource(obs_param_tex, param_tex_);
  }
  return true;
}

bool GpuComputePipeline::readback_params_for_test(ID3D11DeviceContext* ctx,
                                                  std::array<float, 64 * 4>& out_rgba,
                                                  std::string* error_out) {
  if (!initialized_ || !ctx || !param_tex_) {
    if (error_out) *error_out = "gpu_compute_not_initialized";
    return false;
  }
  if (!staging_tex_) {
    D3D11_TEXTURE2D_DESC sdesc{};
    sdesc.Width = 64u;
    sdesc.Height = 1u;
    sdesc.MipLevels = 1u;
    sdesc.ArraySize = 1u;
    sdesc.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    sdesc.SampleDesc.Count = 1u;
    sdesc.Usage = D3D11_USAGE_STAGING;
    sdesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(device_->CreateTexture2D(&sdesc, nullptr, &staging_tex_)) || !staging_tex_) {
      if (error_out) *error_out = "CreateTexture2D(staging_tex) failed";
      return false;
    }
  }
  ctx->CopyResource(staging_tex_, param_tex_);
  D3D11_MAPPED_SUBRESOURCE mapped{};
  if (FAILED(ctx->Map(staging_tex_, 0, D3D11_MAP_READ, 0, &mapped))) {
    if (error_out) *error_out = "Map(staging_tex) failed";
    return false;
  }
  std::memcpy(out_rgba.data(), mapped.pData, out_rgba.size() * sizeof(float));
  ctx->Unmap(staging_tex_, 0);
  return true;
}

} // namespace face_lock
