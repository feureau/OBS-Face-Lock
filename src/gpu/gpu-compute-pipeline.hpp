#pragma once

#include "filter/settings.hpp"
#include "tracking/types.hpp"

#include <d3d11.h>
#include <array>
#include <cstdint>
#include <string>

namespace face_lock {

// Constant buffer layout matching data/shaders/face-lock-compute.hlsl (16-byte aligned).
struct alignas(16) GpuFrameConfig {
  uint32_t src_w = 0;
  uint32_t src_h = 0;
  uint32_t out_w = 0;
  uint32_t out_h = 0;

  uint32_t raw_landmark_count = 0;
  uint32_t geometry_mode = static_cast<uint32_t>(StabilizationGeometry::ExtendedRigid);
  uint32_t tracking_anchor = 0;
  uint32_t reset_flags = 0; // bit0: full_reset, bit1: recalibrate, bit2: pose_valid, bit3: sample_valid

  uint32_t lock_position = 1;
  uint32_t lock_scale = 1;
  uint32_t lock_rotation = 1;
  uint32_t mirror_horizontal = 0;

  uint32_t tracking_mode = 0;
  uint32_t smoothing_algorithm = 0;
  uint32_t adaptive_smoothing = 0;
  uint32_t responsive_motion_boost = 0;

  uint32_t scale_reference = 0;
  uint32_t rotation_reference = 0;
  uint32_t edge_handling = 0;
  uint32_t lost_face_action = 0;

  uint32_t fx_reshape_enabled = 0;
  uint32_t fx_eye_independent = 0;
  uint32_t beauty_enabled = 0;
  uint32_t use_disp_map_hint = 0;

  uint32_t generation = 1;
  int32_t lost_face_hold_ms = 500;
  int32_t lost_face_return_ms = 300;
  float dt_sec = 0.0f;

  float target_x = 0.5f;
  float target_y = 0.5f;
  float zoom = 1.0f;
  float min_avg_conf = 0.15f;

  float position_smoothing = 0.0f;
  float scale_smoothing = 0.0f;
  float rotation_smoothing = 0.0f;
  float motion_responsiveness = 1.0f;

  float derivative_cutoff_hz = 1.0f;
  float adaptive_min_cutoff_hz = 2.0f;
  float adaptive_beta = 5.0f;
  float smooth_response_ms = 200.0f;

  float deadzone = 0.0f;
  float target_face_height = 0.30f;
  float scale_min_correction = 0.5f;
  float scale_max_correction = 3.0f;

  float rotation_strength = 1.0f;
  float rotation_max_degrees = 45.0f;
  float sample_quality = 0.0f;
  float forced_200px_diag = 0.0f;

  float pose_qx = 0.0f;
  float pose_qy = 0.0f;
  float pose_qz = 0.0f;
  float pose_qw = 1.0f;

  float box_x = 0.0f;
  float box_y = 0.0f;
  float box_w = 0.0f;
  float box_h = 0.0f;

  float fx_reshape_strength = 1.0f;
  float fx_eye_size = 0.0f;
  float fx_eye_left_size = 0.0f;
  float fx_eye_right_size = 0.0f;

  float fx_eye_spacing = 0.0f;
  float fx_eye_vertical = 0.0f;
  float fx_eye_width = 0.0f;
  float fx_eye_height = 0.0f;

  float fx_eye_tilt = 0.0f;
  float fx_nose_size = 0.0f;
  float fx_nose_width = 0.0f;
  float fx_nose_length = 0.0f;

  float fx_face_width = 0.0f;
  float fx_cheek_width = 0.0f;
  float fx_lower_face_width = 0.0f;
  float fx_jaw_width = 0.0f;

  float fx_jaw_shape = 0.0f;
  float fx_chin_length = 0.0f;
  float fx_chin_width = 0.0f;
  float fx_lip_size = 0.0f;

  float fx_lip_thickness = 0.0f;
  float fx_mouth_width = 0.0f;
  float fx_cheekbone_width = 0.0f;
  float beauty_master_strength = 1.0f;

  float beauty_skin_smoothing = 0.0f;
  float beauty_detail_preservation = 1.0f;
  float beauty_blemish_softening = 0.0f;
  float beauty_tone_evenness = 0.0f;

  float beauty_skin_brightness = 0.0f;
  float beauty_skin_warmth = 0.0f;
  float beauty_skin_saturation = 0.0f;
  float beauty_shine_reduction = 0.0f;

  float beauty_under_eye = 0.0f;
  float beauty_eye_brightening = 0.0f;
  float beauty_teeth_whitening = 0.0f;
  float beauty_mask_width = 0.0f;

  float beauty_mask_top = 0.0f;
  float pad0 = 0.0f;
  float pad1 = 0.0f;
  float pad2 = 0.0f;
};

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
                                      bool use_disp_map_hint);

class GpuComputePipeline {
public:
  GpuComputePipeline() = default;
  ~GpuComputePipeline();

  GpuComputePipeline(const GpuComputePipeline&) = delete;
  GpuComputePipeline& operator=(const GpuComputePipeline&) = delete;

  bool ensure_initialized(ID3D11Device* device,
                          const std::string& shader_path,
                          std::string* error_out = nullptr);

  bool execute(ID3D11DeviceContext* ctx,
               const GpuFrameConfig& cfg,
               const FaceSample& sample,
               ID3D11Texture2D* obs_param_tex,
               std::string* error_out = nullptr);

  // Explicit readback helper for automated CPU/GPU parity tests & optional diagnostics only.
  bool readback_params_for_test(ID3D11DeviceContext* ctx,
                                std::array<float, 64 * 4>& out_rgba,
                                std::string* error_out = nullptr);

  void release();
  bool is_initialized() const { return initialized_; }
  const std::string& last_error() const { return last_error_; }

private:
  ID3D11Device* device_ = nullptr;
  ID3D11ComputeShader* cs_ = nullptr;
  ID3D11Buffer* config_cb_ = nullptr;
  ID3D11Buffer* landmark_buf_ = nullptr;
  ID3D11ShaderResourceView* landmark_srv_ = nullptr;
  ID3D11Buffer* state_buf_ = nullptr;
  ID3D11UnorderedAccessView* state_uav_ = nullptr;
  ID3D11Texture2D* param_tex_ = nullptr;
  ID3D11UnorderedAccessView* param_uav_ = nullptr;
  ID3D11Texture2D* staging_tex_ = nullptr;
  bool initialized_ = false;
  bool failed_ = false;
  std::string last_error_;
};

} // namespace face_lock
