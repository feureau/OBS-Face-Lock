#include "filter/face-lock-filter.hpp"

#include "effects/effect-stack.hpp"
#include "filter/settings.hpp"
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
#include "ui/properties.hpp"
#ifdef FACE_LOCK_ENABLE_QT_COMPACT_UI
#include "ui/compact-reset-layout.hpp"
#endif

#include <graphics/graphics.h>
#include <graphics/vec4.h>
#include <plugin-support.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <mutex>
#include <numbers>
#include <string>
#include <thread>

namespace face_lock {
namespace {

constexpr enum gs_color_space kPreferredSpaces[] = {
    GS_CS_SRGB,
    GS_CS_SRGB_16F,
    GS_CS_709_EXTENDED,
};

const char* color_space_name(enum gs_color_space cs) {
  switch (cs) {
    case GS_CS_SRGB: return "GS_CS_SRGB";
    case GS_CS_SRGB_16F: return "GS_CS_SRGB_16F";
    case GS_CS_709_EXTENDED: return "GS_CS_709_EXTENDED";
    case GS_CS_709_SCRGB: return "GS_CS_709_SCRGB";
    default: return "UNKNOWN";
  }
}

const char* color_format_name(enum gs_color_format fmt) {
  switch (fmt) {
    case GS_RGBA: return "GS_RGBA";
    case GS_BGRA: return "GS_BGRA";
    case GS_BGRA_UNORM: return "GS_BGRA_UNORM";
    case GS_RGBA_UNORM: return "GS_RGBA_UNORM";
    case GS_RGBA16F: return "GS_RGBA16F";
    case GS_RGBA32F: return "GS_RGBA32F";
    default: return "OTHER";
  }
}

const char* tracking_state_name(TrackingState st) {
  switch (st) {
    case TrackingState::Uninitialized: return "Uninitialized";
    case TrackingState::Acquiring: return "Acquiring";
    case TrackingState::Tracking: return "Tracking";
    case TrackingState::Holding: return "Holding";
    case TrackingState::Returning: return "Returning";
    case TrackingState::Unavailable: return "Unavailable";
    case TrackingState::Error: return "Error";
  }
  return "Unknown";
}

float compute_color_space_multiplier(enum gs_color_space current_space,
                                     enum gs_color_space source_space) {
  if (current_space == GS_CS_709_EXTENDED &&
      (source_space == GS_CS_SRGB || source_space == GS_CS_SRGB_16F)) {
    return obs_get_video_sdr_white_level() / 80.0f;
  }
  if ((current_space == GS_CS_SRGB || current_space == GS_CS_SRGB_16F) &&
      source_space == GS_CS_709_EXTENDED) {
    return 80.0f / obs_get_video_sdr_white_level();
  }
  return 1.0f;
}

Vec2 apply_forward(const Transform& t, Vec2 p) {
  return {
      t.linear.m00 * p.x + t.linear.m01 * p.y + t.translation.x,
      t.linear.m10 * p.x + t.linear.m11 * p.y + t.translation.y,
  };
}

void draw_solid_rect(gs_effect_t* solid, gs_eparam_t* color_param,
                     float x, float y, float w, float h,
                     float r, float g, float b, float a) {
  if (w <= 0.0f || h <= 0.0f) return;
  struct vec4 c{r, g, b, a};
  gs_effect_set_vec4(color_param, &c);
  gs_matrix_push();
  gs_matrix_translate3f(x, y, 0.0f);
  while (gs_effect_loop(solid, "Solid")) {
    gs_draw_sprite(nullptr, 0, static_cast<uint32_t>(std::max(1.0f, w)),
                   static_cast<uint32_t>(std::max(1.0f, h)));
  }
  gs_matrix_pop();
}

void draw_crosshair(gs_effect_t* solid, gs_eparam_t* color_param,
                    Vec2 pt, float radius, float thickness,
                    float r, float g, float b, float a) {
  draw_solid_rect(solid, color_param, pt.x - radius, pt.y - thickness * 0.5f,
                  radius * 2.0f, thickness, r, g, b, a);
  draw_solid_rect(solid, color_param, pt.x - thickness * 0.5f, pt.y - radius,
                  thickness, radius * 2.0f, r, g, b, a);
}

void draw_rect_outline(gs_effect_t* solid, gs_eparam_t* color_param,
                       const RectF& box, float thickness,
                       float r, float g, float b, float a) {
  if (box.width <= 1.0f || box.height <= 1.0f) return;
  draw_solid_rect(solid, color_param, box.x, box.y, box.width, thickness, r, g, b, a);
  draw_solid_rect(solid, color_param, box.x, box.y + box.height - thickness, box.width, thickness, r, g, b, a);
  draw_solid_rect(solid, color_param, box.x, box.y, thickness, box.height, r, g, b, a);
  draw_solid_rect(solid, color_param, box.x + box.width - thickness, box.y, thickness, box.height, r, g, b, a);
}

struct DiagnosticSnapshot {
  enum gs_color_space source_space = GS_CS_SRGB;
  enum gs_color_space output_space = GS_CS_SRGB;
  enum gs_color_format capture_format = GS_RGBA;
  uint32_t src_w = 0;
  uint32_t src_h = 0;
  uint32_t det_w = 0;
  uint32_t det_h = 0;
  uint32_t out_w = 0;
  uint32_t out_h = 0;
  bool interop_ok = false;
  bool tracker_ok = false;
  uint32_t detected_faces = 0;
  size_t landmark_count = 0;
  uint32_t valid_landmarks = 0;
  float effective_landmarks = 0.0f;
  uint32_t rejected_landmarks = 0;
  StabilizationGeometry geometry_mode = StabilizationGeometry::ExtendedRigid;
  std::array<float, 7> region_weights{};
  double geometry_ms = 0.0;
  float quality = 0.0f;
  float anchor_confidence = 0.0f;
  Vec2 raw_anchor_px{};
  Vec2 src_anchor_px{};
  Vec2 target_px{};
  float yaw_deg = 0.0f;
  float pitch_deg = 0.0f;
  float roll_deg = 0.0f;
  float fitting_residual = 0.0f;
  bool scale_valid = false;
  bool rotation_valid = false;
  MotionOutput motion{};
  Transform xform{};
  TrackingState state = TrackingState::Uninitialized;
  std::string fallback_reason;
  GeometryBackend requested_geometry_backend = GeometryBackend::GpuCompute;
  GeometryBackend effective_geometry_backend = GeometryBackend::CpuCompatibility;
  std::string geometry_fallback_reason;
  FacialMaskBackend effective_mask_backend = FacialMaskBackend::AnalyticalGpu;
  DeformationBackend effective_deformation_backend = DeformationBackend::AnalyticalGpu;
  BeautyFilterAlgorithm beauty_algorithm = BeautyFilterAlgorithm::EnhancedBilateral;
  bool gpu_compute_ok = false;
  double inference_ms = 0.0;
  double total_ms = 0.0;
};

struct AsyncDiagWriter {
  struct LogEntry {
    int level = LOG_INFO;
    std::string msg;
  };

  ~AsyncDiagWriter() { stop_and_join(); }

  void stop_and_join() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stopping = true;
    }
    cv.notify_all();
    if (worker.joinable()) {
      worker.join();
    }
  }

  void ensure_started() {
    if (!started) {
      started = true;
      stopping = false;
      worker = std::thread([this]() { run_loop(); });
    }
  }

  void enqueue_log(int level, std::string msg) {
    std::unique_lock<std::mutex> lk(mu, std::try_to_lock);
    if (!lk.owns_lock()) return;
    ensure_started();
    if (log_q.size() >= 16) log_q.pop_front();
    log_q.push_back({level, std::move(msg)});
    cv.notify_one();
  }

  void enqueue_csv(std::string line) {
    std::unique_lock<std::mutex> lk(mu, std::try_to_lock);
    if (!lk.owns_lock()) return;
    ensure_started();
    if (csv_q.size() >= 512) csv_q.pop_front();
    csv_q.push_back(std::move(line));
    cv.notify_one();
  }

  void request_csv_close() {
    if (!started) return;
    std::unique_lock<std::mutex> lk(mu, std::try_to_lock);
    if (!lk.owns_lock()) return;
    close_csv_requested = true;
    cv.notify_one();
  }

 private:
  void run_loop() {
    std::ofstream csv;
    bool header_written = false;
    for (;;) {
      std::deque<LogEntry> logs;
      std::deque<std::string> csvs;
      bool do_close = false;
      bool do_stop = false;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [this]() {
          return stopping || !log_q.empty() || !csv_q.empty() || close_csv_requested;
        });
        logs.swap(log_q);
        csvs.swap(csv_q);
        do_close = close_csv_requested;
        close_csv_requested = false;
        do_stop = stopping;
      }

      for (const auto& entry : logs) {
        obs_log(entry.level, "%s", entry.msg.c_str());
      }

      if (!csvs.empty()) {
        if (!csv.is_open()) {
          const char* tmp = std::getenv("TEMP");
          const std::string csv_path = std::string(tmp ? tmp : ".") + "\\obs-face-lock-diag.csv";
          csv.open(csv_path, std::ios::out | std::ios::trunc);
          header_written = false;
        }
        if (csv.is_open()) {
          if (!header_written) {
            csv << "tick,dt_ms,lm_model,geom_mode,valid_lm,eff_lm,rej_lm,geom_ms,"
                   "raw_x,raw_y,filt_x,filt_y,yaw_deg,pitch_deg,roll_deg,"
                   "residual,raw_scale,filt_scale,raw_rot,filt_rot,tx,ty,infer_ms,total_ms\n";
            header_written = true;
          }
          for (const auto& line : csvs) {
            csv << line;
          }
          csv.flush();
        }
      }

      if ((do_close || do_stop) && csv.is_open()) {
        csv.close();
        header_written = false;
      }

      if (do_stop) break;
    }
  }

  std::mutex mu;
  std::condition_variable cv;
  std::deque<LogEntry> log_q;
  std::deque<std::string> csv_q;
  bool close_csv_requested = false;
  bool stopping = false;
  bool started = false;
  std::thread worker;
};

struct FaceLockFilter {
  obs_source_t* context = nullptr;

  std::mutex settings_mutex;
  FilterSettings settings{};
  uint64_t settings_version = 0;

  gs_effect_t* stabilize_effect = nullptr;
  gs_effect_t* downscale_effect = nullptr;
  gs_effect_t* beauty_effect = nullptr;
  gs_effect_t* mask_atlas_effect = nullptr;
  gs_effect_t* displacement_effect = nullptr;
  gs_texrender_t* capture_texrender = nullptr;
  gs_texrender_t* downscale_texrender = nullptr;
  gs_texrender_t* beauty_fine_texrender = nullptr;
  gs_texrender_t* beauty_coarse_texrender = nullptr;
  gs_texrender_t* beauty_temp_texrender = nullptr;
  gs_texrender_t* beauty_mean_p_texrender = nullptr;
  gs_texrender_t* beauty_a_texrender = nullptr;
  gs_texrender_t* beauty_b_texrender = nullptr;
  gs_texrender_t* mask_atlas_texrender = nullptr;
  gs_texrender_t* mask_atlas_temp_texrender = nullptr;
  gs_texrender_t* displacement_texrender = nullptr;
  gs_texture_t* face_mesh_mask_tex = nullptr;
  gs_texture_t* face_mesh_wireframe_tex = nullptr;
  uint32_t beauty_tex_dim = 0;
  uint32_t mask_atlas_dim = 0;
  uint32_t face_mesh_mask_dim = 0;
  uint32_t face_mesh_wireframe_w = 0;
  uint32_t face_mesh_wireframe_h = 0;

  gs_eparam_t* param_image = nullptr;
  gs_eparam_t* param_beauty_fine_image = nullptr;
  gs_eparam_t* param_beauty_coarse_image = nullptr;
  gs_eparam_t* param_beauty_mask_atlas = nullptr;
  gs_eparam_t* param_fx_disp_map = nullptr;
  gs_eparam_t* param_gpu_params = nullptr;
  gs_eparam_t* param_use_gpu_params = nullptr;
  gs_eparam_t* param_use_disp_map = nullptr;
  gs_eparam_t* param_use_mask_atlas = nullptr;
  gs_eparam_t* param_use_beauty_smoothing = nullptr;
  gs_eparam_t* param_fx_disp_roi_px = nullptr;
  gs_eparam_t* param_source_size = nullptr;
  gs_eparam_t* param_output_size = nullptr;
  gs_eparam_t* param_inv_row0 = nullptr;
  gs_eparam_t* param_inv_row1 = nullptr;
  gs_eparam_t* param_inv_offset = nullptr;
  gs_eparam_t* param_border_alpha = nullptr;
  gs_eparam_t* param_multiplier = nullptr;

  gs_eparam_t* param_fx_flags = nullptr;
  gs_eparam_t* param_fx_flags2 = nullptr;
  gs_eparam_t* param_fx_eye_r_cr = nullptr;
  gs_eparam_t* param_fx_eye_r_ax = nullptr;
  gs_eparam_t* param_fx_eye_r_st = nullptr;
  gs_eparam_t* param_fx_eye_l_cr = nullptr;
  gs_eparam_t* param_fx_eye_l_ax = nullptr;
  gs_eparam_t* param_fx_eye_l_st = nullptr;
  gs_eparam_t* param_fx_nose_cr = nullptr;
  gs_eparam_t* param_fx_nose_ax = nullptr;
  gs_eparam_t* param_fx_nose_v = nullptr;
  gs_eparam_t* param_fx_mouth_cr = nullptr;
  gs_eparam_t* param_fx_mouth_ax = nullptr;
  gs_eparam_t* param_fx_chin_cr = nullptr;
  gs_eparam_t* param_fx_chin_ax = nullptr;
  gs_eparam_t* param_fx_chin_sv = nullptr;
  gs_eparam_t* param_fx_c0_cr = nullptr;
  gs_eparam_t* param_fx_c0_du = nullptr;
  gs_eparam_t* param_fx_c1_cr = nullptr;
  gs_eparam_t* param_fx_c1_du = nullptr;
  gs_eparam_t* param_fx_c2_cr = nullptr;
  gs_eparam_t* param_fx_c2_du = nullptr;
  gs_eparam_t* param_fx_c3_cr = nullptr;
  gs_eparam_t* param_fx_c3_du = nullptr;
  gs_eparam_t* param_fx_contour_v = nullptr;

  gs_eparam_t* param_b_flags = nullptr;
  gs_eparam_t* param_b_roi_px = nullptr;
  gs_eparam_t* param_b_face_cr = nullptr;
  gs_eparam_t* param_b_face_uv = nullptr;
  gs_eparam_t* param_b_tex_p = nullptr;
  gs_eparam_t* param_b_col_p = nullptr;
  gs_eparam_t* param_b_ret_p = nullptr;
  gs_eparam_t* param_b_ex_reye_cr = nullptr;
  gs_eparam_t* param_b_ex_reye_ax = nullptr;
  gs_eparam_t* param_b_ex_leye_cr = nullptr;
  gs_eparam_t* param_b_ex_leye_ax = nullptr;
  gs_eparam_t* param_b_ex_rbrow_cr = nullptr;
  gs_eparam_t* param_b_ex_lbrow_cr = nullptr;
  gs_eparam_t* param_b_ex_mouth_cr = nullptr;
  gs_eparam_t* param_b_ex_nostr_cr = nullptr;
  gs_eparam_t* param_b_ue_r_cr = nullptr;
  gs_eparam_t* param_b_ue_l_cr = nullptr;
  gs_eparam_t* param_b_eb_r_cr = nullptr;
  gs_eparam_t* param_b_eb_l_cr = nullptr;
  gs_eparam_t* param_b_teeth_cr = nullptr;
  gs_eparam_t* param_b_teeth_st = nullptr;

  gs_eparam_t* param_beauty_image = nullptr;
  gs_eparam_t* param_beauty_effect_mask_atlas = nullptr;
  gs_eparam_t* param_beauty_guide_image = nullptr;
  gs_eparam_t* param_beauty_guide_a = nullptr;
  gs_eparam_t* param_beauty_guide_b = nullptr;
  gs_eparam_t* param_beauty_gpu_params = nullptr;
  gs_eparam_t* param_beauty_use_gpu_params = nullptr;
  gs_eparam_t* param_beauty_roi_uv = nullptr;
  gs_eparam_t* param_beauty_filter_params = nullptr;
  gs_eparam_t* param_beauty_src_size_inv = nullptr;

  gs_eparam_t* param_ma_image = nullptr;
  gs_eparam_t* param_ma_mesh_mask_tex = nullptr;
  gs_eparam_t* param_ma_gpu_params = nullptr;
  gs_eparam_t* param_ma_use_gpu_params = nullptr;
  gs_eparam_t* param_ma_use_mesh_mask = nullptr;
  gs_eparam_t* param_ma_step_uv = nullptr;
  gs_eparam_t* param_ma_b_roi_px = nullptr;
  gs_eparam_t* param_ma_b_face_cr = nullptr;
  gs_eparam_t* param_ma_b_face_uv = nullptr;
  gs_eparam_t* param_ma_b_ex_reye_cr = nullptr;
  gs_eparam_t* param_ma_b_ex_reye_ax = nullptr;
  gs_eparam_t* param_ma_b_ex_leye_cr = nullptr;
  gs_eparam_t* param_ma_b_ex_leye_ax = nullptr;
  gs_eparam_t* param_ma_b_ex_rbrow_cr = nullptr;
  gs_eparam_t* param_ma_b_ex_lbrow_cr = nullptr;
  gs_eparam_t* param_ma_b_ex_mouth_cr = nullptr;
  gs_eparam_t* param_ma_b_ex_nostr_cr = nullptr;
  gs_eparam_t* param_ma_b_ue_r_cr = nullptr;
  gs_eparam_t* param_ma_b_ue_l_cr = nullptr;
  gs_eparam_t* param_ma_b_eb_r_cr = nullptr;
  gs_eparam_t* param_ma_b_eb_l_cr = nullptr;
  gs_eparam_t* param_ma_b_teeth_cr = nullptr;
  gs_eparam_t* param_ma_b_teeth_st = nullptr;

  gs_eparam_t* param_disp_gpu_params = nullptr;
  gs_eparam_t* param_disp_use_gpu_params = nullptr;
  gs_eparam_t* param_disp_roi_px = nullptr;
  gs_eparam_t* param_disp_fx_flags = nullptr;
  gs_eparam_t* param_disp_fx_flags2 = nullptr;
  gs_eparam_t* param_disp_fx_eye_r_cr = nullptr;
  gs_eparam_t* param_disp_fx_eye_r_ax = nullptr;
  gs_eparam_t* param_disp_fx_eye_r_st = nullptr;
  gs_eparam_t* param_disp_fx_eye_l_cr = nullptr;
  gs_eparam_t* param_disp_fx_eye_l_ax = nullptr;
  gs_eparam_t* param_disp_fx_eye_l_st = nullptr;
  gs_eparam_t* param_disp_fx_nose_cr = nullptr;
  gs_eparam_t* param_disp_fx_nose_ax = nullptr;
  gs_eparam_t* param_disp_fx_nose_v = nullptr;
  gs_eparam_t* param_disp_fx_mouth_cr = nullptr;
  gs_eparam_t* param_disp_fx_mouth_ax = nullptr;
  gs_eparam_t* param_disp_fx_chin_cr = nullptr;
  gs_eparam_t* param_disp_fx_chin_ax = nullptr;
  gs_eparam_t* param_disp_fx_chin_sv = nullptr;
  gs_eparam_t* param_disp_fx_c0_cr = nullptr;
  gs_eparam_t* param_disp_fx_c0_du = nullptr;
  gs_eparam_t* param_disp_fx_c1_cr = nullptr;
  gs_eparam_t* param_disp_fx_c1_du = nullptr;
  gs_eparam_t* param_disp_fx_c2_cr = nullptr;
  gs_eparam_t* param_disp_fx_c2_du = nullptr;
  gs_eparam_t* param_disp_fx_c3_cr = nullptr;
  gs_eparam_t* param_disp_fx_c3_du = nullptr;
  gs_eparam_t* param_disp_fx_contour_v = nullptr;

  gs_eparam_t* param_downscale_image = nullptr;

  D3D11CudaInterop interop;
  GpuComputePipeline gpu_compute;
  FaceMeshMaskRenderer face_mesh_renderer;
  gs_texture_t* gpu_params_tex = nullptr;
  std::string compute_shader_path;
  int64_t gpu_prev_timestamp_ns = 0;
  bool gpu_has_prev_timestamp = false;
  bool gpu_need_full_reset = false;
  bool gpu_need_recalibrate = false;
  bool cached_used_gpu_compute = false;
  bool logged_gpu_compute_fallback = false;
  bool logged_face_mesh_error = false;
  LandmarkTracker tracker;
  ScaleLockController scale_ctrl;
  RollLockController roll_ctrl;
  MotionController motion_ctrl;
  EffectStack effect_stack;
  FaceTrackingFrame tracking_frame{};

  uint64_t epoch = 1;
  uint64_t render_tick = 1;
  uint32_t last_source_w = 0;
  uint32_t last_source_h = 0;
  int last_landmark_count = 0;
  StabilizationGeometry last_geometry_mode = StabilizationGeometry::ExtendedRigid;

  // Same-tick render cache
  uint64_t cached_render_tick = 0;
  uint64_t cached_settings_version = 0;
  uint32_t cached_src_w = 0;
  uint32_t cached_src_h = 0;
  uint32_t cached_out_w = 0;
  uint32_t cached_out_h = 0;
  enum gs_color_space cached_source_space = GS_CS_SRGB;
  Transform cached_transform{};
  FaceSample scratch_sample{};
  FaceSample last_sample{};
  Geometry last_geometry{};
  bool has_last_geometry = false;
  DiagnosticSnapshot last_diag{};

  // Interval cache (when detection_interval > 1)
  uint64_t frame_counter = 0;

  std::chrono::steady_clock::time_point start_time = std::chrono::steady_clock::now();
  std::chrono::steady_clock::time_point last_log_time{};
  AsyncDiagWriter diag_writer;
  bool logged_runtime_error = false;
  bool is_d3d11 = false;

  RuntimeStatus runtime_status{};
  uint64_t instance_id = allocate_filter_instance_id();
};

const char* filter_get_name(void* /*type_data*/) {
  const char* name = obs_module_text("FaceLock.FilterName");
  return (name && *name) ? name : "Face Lock (NVIDIA Maxine)";
}

void filter_get_defaults(obs_data_t* settings) {
  populate_filter_defaults(settings);
}

void filter_update(void* data, obs_data_t* settings) {
  auto* filter = static_cast<FaceLockFilter*>(data);
  if (!filter) return;
  const FilterSettings next = read_filter_settings(settings);
  bool smoothing_changed = false;
  bool re_enabled = false;
  {
    std::lock_guard<std::mutex> lock(filter->settings_mutex);
    const FilterSettings& prev = filter->settings;
    re_enabled = (!prev.enabled && next.enabled);
    smoothing_changed =
        (prev.tracking_mode != next.tracking_mode) ||
        (prev.stabilization_preset != next.stabilization_preset) ||
        (prev.smoothing_algorithm != next.smoothing_algorithm) ||
        (prev.adaptive_smoothing != next.adaptive_smoothing) ||
        (prev.responsive_motion_boost != next.responsive_motion_boost) ||
        (prev.position_smoothing != next.position_smoothing) ||
        (prev.scale_smoothing != next.scale_smoothing) ||
        (prev.rotation_smoothing != next.rotation_smoothing) ||
        (prev.motion_responsiveness != next.motion_responsiveness);
    filter->settings = next;
    ++filter->settings_version;
    if (re_enabled) {
      filter->motion_ctrl.reset(filter->epoch, "filter_re_enabled");
      filter->effect_stack.reset();
      filter->gpu_need_full_reset = true;
    }
    if ((!prev.lock_scale && next.lock_scale) || prev.scale_reference != next.scale_reference) {
      filter->scale_ctrl.reset();
      filter->gpu_need_recalibrate = true;
    }
    if ((!prev.lock_rotation && next.lock_rotation) || prev.rotation_reference != next.rotation_reference) {
      filter->roll_ctrl.reset();
      filter->gpu_need_recalibrate = true;
    }
    if (prev.geometry_backend != next.geometry_backend &&
        next.geometry_backend == GeometryBackend::GpuCompute) {
      filter->gpu_need_full_reset = true;
    }
  }
  if (smoothing_changed) {
    obs_log(LOG_INFO,
            "[settings] preset=%s mode=%s algo=%s adaptive=%d boost=%d pos_sm=%.0f%% (fc=%.2fHz) "
            "scale_sm=%.0f%% (fc=%.2fHz) rot_sm=%.0f%% (fc=%.2fHz) resp=%.0f%%",
            to_string(next.stabilization_preset), to_string(next.tracking_mode),
            to_string(next.smoothing_algorithm), next.adaptive_smoothing ? 1 : 0,
            next.responsive_motion_boost ? 1 : 0,
            next.position_smoothing * 100.0f,
            position_smoothing_to_min_cutoff_hz(next.position_smoothing),
            next.scale_smoothing * 100.0f,
            scale_smoothing_to_min_cutoff_hz(next.scale_smoothing),
            next.rotation_smoothing * 100.0f,
            rotation_smoothing_to_min_cutoff_hz(next.rotation_smoothing),
            next.motion_responsiveness * 100.0f);
  }
  update_filter_instance_settings(filter->instance_id, next);
#ifdef FACE_LOCK_ENABLE_QT_COMPACT_UI
  notify_compact_reset_settings_changed(filter->instance_id);
#endif
  if (!MaxineSdkLoader::instance().capabilities().available && !next.maxine_root.empty()) {
    MaxineSdkLoader::instance().initialize(next.maxine_root);
  }
}

void init_effect_default_params(gs_effect_t* effect) {
  if (!effect) return;
  const size_t count = gs_effect_get_num_params(effect);
  for (size_t i = 0; i < count; ++i) {
    gs_eparam_t* p = gs_effect_get_param_by_idx(effect, i);
    if (!p) continue;
    struct gs_effect_param_info info{};
    gs_effect_get_param_info(p, &info);
    switch (info.type) {
      case GS_SHADER_PARAM_BOOL:
        gs_effect_set_bool(p, false);
        break;
      case GS_SHADER_PARAM_FLOAT:
        gs_effect_set_float(p, 0.0f);
        break;
      case GS_SHADER_PARAM_INT:
        gs_effect_set_int(p, 0);
        break;
      case GS_SHADER_PARAM_VEC2: {
        struct vec2 v{0.0f, 0.0f};
        gs_effect_set_vec2(p, &v);
        break;
      }
      case GS_SHADER_PARAM_VEC3: {
        struct vec3 v{0.0f, 0.0f, 0.0f};
        gs_effect_set_vec3(p, &v);
        break;
      }
      case GS_SHADER_PARAM_VEC4: {
        struct vec4 v{0.0f, 0.0f, 0.0f, 0.0f};
        gs_effect_set_vec4(p, &v);
        break;
      }
      default:
        break;
    }
  }
}

void* filter_create(obs_data_t* settings, obs_source_t* source) {
  auto* filter = new FaceLockFilter();
  filter->context = source;
  filter_update(filter, settings);

  FilterSettings init_settings;
  {
    std::lock_guard<std::mutex> lock(filter->settings_mutex);
    init_settings = filter->settings;
  }

  auto& loader = MaxineSdkLoader::instance();
  loader.initialize(init_settings.maxine_root);

  obs_enter_graphics();
  filter->is_d3d11 = (gs_get_device_type() == GS_DEVICE_DIRECT3D_11);

  if (char* effect_path = obs_module_file("effects/stabilize.effect")) {
    char* errors = nullptr;
    filter->stabilize_effect = gs_effect_create_from_file(effect_path, &errors);
    if (!filter->stabilize_effect) {
      obs_log(LOG_ERROR, "Failed to load stabilize.effect: %s", errors ? errors : "unknown");
    }
    bfree(errors);
    bfree(effect_path);
  }

  if (char* downscale_path = obs_module_file("effects/downscale.effect")) {
    char* errors = nullptr;
    filter->downscale_effect = gs_effect_create_from_file(downscale_path, &errors);
    if (!filter->downscale_effect) {
      obs_log(LOG_ERROR, "Failed to load downscale.effect: %s", errors ? errors : "unknown");
    }
    bfree(errors);
    bfree(downscale_path);
  }

  if (char* beauty_path = obs_module_file("effects/beauty.effect")) {
    char* errors = nullptr;
    filter->beauty_effect = gs_effect_create_from_file(beauty_path, &errors);
    if (!filter->beauty_effect) {
      obs_log(LOG_ERROR, "Failed to load beauty.effect: %s", errors ? errors : "unknown");
    }
    bfree(errors);
    bfree(beauty_path);
  }

  if (char* ma_path = obs_module_file("effects/mask-atlas.effect")) {
    char* errors = nullptr;
    filter->mask_atlas_effect = gs_effect_create_from_file(ma_path, &errors);
    if (!filter->mask_atlas_effect) {
      obs_log(LOG_ERROR, "Failed to load mask-atlas.effect: %s", errors ? errors : "unknown");
    }
    bfree(errors);
    bfree(ma_path);
  }

  if (char* disp_path = obs_module_file("effects/displacement.effect")) {
    char* errors = nullptr;
    filter->displacement_effect = gs_effect_create_from_file(disp_path, &errors);
    if (!filter->displacement_effect) {
      obs_log(LOG_ERROR, "Failed to load displacement.effect: %s", errors ? errors : "unknown");
    }
    bfree(errors);
    bfree(disp_path);
  }

  if (filter->stabilize_effect) {
    init_effect_default_params(filter->stabilize_effect);
    filter->param_image = gs_effect_get_param_by_name(filter->stabilize_effect, "image");
    filter->param_beauty_fine_image = gs_effect_get_param_by_name(filter->stabilize_effect, "beauty_fine_image");
    filter->param_beauty_coarse_image = gs_effect_get_param_by_name(filter->stabilize_effect, "beauty_coarse_image");
    filter->param_beauty_mask_atlas = gs_effect_get_param_by_name(filter->stabilize_effect, "beauty_mask_atlas");
    filter->param_fx_disp_map = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_disp_map");
    filter->param_gpu_params = gs_effect_get_param_by_name(filter->stabilize_effect, "gpu_params");
    filter->param_use_gpu_params = gs_effect_get_param_by_name(filter->stabilize_effect, "use_gpu_params");
    filter->param_use_disp_map = gs_effect_get_param_by_name(filter->stabilize_effect, "use_disp_map");
    filter->param_use_mask_atlas = gs_effect_get_param_by_name(filter->stabilize_effect, "use_mask_atlas");
    filter->param_use_beauty_smoothing = gs_effect_get_param_by_name(filter->stabilize_effect, "use_beauty_smoothing");
    filter->param_fx_disp_roi_px = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_disp_roi_px");
    filter->param_source_size = gs_effect_get_param_by_name(filter->stabilize_effect, "source_size");
    filter->param_output_size = gs_effect_get_param_by_name(filter->stabilize_effect, "output_size");
    filter->param_inv_row0 = gs_effect_get_param_by_name(filter->stabilize_effect, "inv_row0");
    filter->param_inv_row1 = gs_effect_get_param_by_name(filter->stabilize_effect, "inv_row1");
    filter->param_inv_offset = gs_effect_get_param_by_name(filter->stabilize_effect, "inv_offset");
    filter->param_border_alpha = gs_effect_get_param_by_name(filter->stabilize_effect, "border_alpha");
    filter->param_multiplier = gs_effect_get_param_by_name(filter->stabilize_effect, "multiplier");

    filter->param_fx_flags = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_flags");
    filter->param_fx_flags2 = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_flags2");
    filter->param_fx_eye_r_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_eye_r_cr");
    filter->param_fx_eye_r_ax = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_eye_r_ax");
    filter->param_fx_eye_r_st = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_eye_r_st");
    filter->param_fx_eye_l_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_eye_l_cr");
    filter->param_fx_eye_l_ax = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_eye_l_ax");
    filter->param_fx_eye_l_st = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_eye_l_st");
    filter->param_fx_nose_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_nose_cr");
    filter->param_fx_nose_ax = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_nose_ax");
    filter->param_fx_nose_v = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_nose_v");
    filter->param_fx_mouth_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_mouth_cr");
    filter->param_fx_mouth_ax = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_mouth_ax");
    filter->param_fx_chin_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_chin_cr");
    filter->param_fx_chin_ax = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_chin_ax");
    filter->param_fx_chin_sv = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_chin_sv");
    filter->param_fx_c0_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_c0_cr");
    filter->param_fx_c0_du = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_c0_du");
    filter->param_fx_c1_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_c1_cr");
    filter->param_fx_c1_du = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_c1_du");
    filter->param_fx_c2_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_c2_cr");
    filter->param_fx_c2_du = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_c2_du");
    filter->param_fx_c3_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_c3_cr");
    filter->param_fx_c3_du = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_c3_du");
    filter->param_fx_contour_v = gs_effect_get_param_by_name(filter->stabilize_effect, "fx_contour_v");

    filter->param_b_flags = gs_effect_get_param_by_name(filter->stabilize_effect, "b_flags");
    filter->param_b_roi_px = gs_effect_get_param_by_name(filter->stabilize_effect, "b_roi_px");
    filter->param_b_face_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "b_face_cr");
    filter->param_b_face_uv = gs_effect_get_param_by_name(filter->stabilize_effect, "b_face_uv");
    filter->param_b_tex_p = gs_effect_get_param_by_name(filter->stabilize_effect, "b_tex_p");
    filter->param_b_col_p = gs_effect_get_param_by_name(filter->stabilize_effect, "b_col_p");
    filter->param_b_ret_p = gs_effect_get_param_by_name(filter->stabilize_effect, "b_ret_p");
    filter->param_b_ex_reye_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "b_ex_reye_cr");
    filter->param_b_ex_reye_ax = gs_effect_get_param_by_name(filter->stabilize_effect, "b_ex_reye_ax");
    filter->param_b_ex_leye_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "b_ex_leye_cr");
    filter->param_b_ex_leye_ax = gs_effect_get_param_by_name(filter->stabilize_effect, "b_ex_leye_ax");
    filter->param_b_ex_rbrow_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "b_ex_rbrow_cr");
    filter->param_b_ex_lbrow_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "b_ex_lbrow_cr");
    filter->param_b_ex_mouth_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "b_ex_mouth_cr");
    filter->param_b_ex_nostr_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "b_ex_nostr_cr");
    filter->param_b_ue_r_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "b_ue_r_cr");
    filter->param_b_ue_l_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "b_ue_l_cr");
    filter->param_b_eb_r_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "b_eb_r_cr");
    filter->param_b_eb_l_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "b_eb_l_cr");
    filter->param_b_teeth_cr = gs_effect_get_param_by_name(filter->stabilize_effect, "b_teeth_cr");
    filter->param_b_teeth_st = gs_effect_get_param_by_name(filter->stabilize_effect, "b_teeth_st");
  }
  if (filter->beauty_effect) {
    init_effect_default_params(filter->beauty_effect);
    filter->param_beauty_image = gs_effect_get_param_by_name(filter->beauty_effect, "image");
    filter->param_beauty_effect_mask_atlas = gs_effect_get_param_by_name(filter->beauty_effect, "beauty_mask_atlas");
    filter->param_beauty_guide_image = gs_effect_get_param_by_name(filter->beauty_effect, "guide_image");
    filter->param_beauty_guide_a = gs_effect_get_param_by_name(filter->beauty_effect, "guide_a_image");
    filter->param_beauty_guide_b = gs_effect_get_param_by_name(filter->beauty_effect, "guide_b_image");
    filter->param_beauty_gpu_params = gs_effect_get_param_by_name(filter->beauty_effect, "gpu_params");
    filter->param_beauty_use_gpu_params = gs_effect_get_param_by_name(filter->beauty_effect, "use_gpu_params");
    filter->param_beauty_roi_uv = gs_effect_get_param_by_name(filter->beauty_effect, "roi_uv_rect");
    filter->param_beauty_filter_params = gs_effect_get_param_by_name(filter->beauty_effect, "filter_params");
    filter->param_beauty_src_size_inv = gs_effect_get_param_by_name(filter->beauty_effect, "src_size_inv");
  }
  if (filter->mask_atlas_effect) {
    init_effect_default_params(filter->mask_atlas_effect);
    filter->param_ma_image = gs_effect_get_param_by_name(filter->mask_atlas_effect, "image");
    filter->param_ma_mesh_mask_tex = gs_effect_get_param_by_name(filter->mask_atlas_effect, "mesh_mask_tex");
    filter->param_ma_gpu_params = gs_effect_get_param_by_name(filter->mask_atlas_effect, "gpu_params");
    filter->param_ma_use_gpu_params = gs_effect_get_param_by_name(filter->mask_atlas_effect, "use_gpu_params");
    filter->param_ma_use_mesh_mask = gs_effect_get_param_by_name(filter->mask_atlas_effect, "use_mesh_mask");
    filter->param_ma_step_uv = gs_effect_get_param_by_name(filter->mask_atlas_effect, "step_uv");
    filter->param_ma_b_roi_px = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_roi_px");
    filter->param_ma_b_face_cr = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_face_cr");
    filter->param_ma_b_face_uv = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_face_uv");
    filter->param_ma_b_ex_reye_cr = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_ex_reye_cr");
    filter->param_ma_b_ex_reye_ax = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_ex_reye_ax");
    filter->param_ma_b_ex_leye_cr = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_ex_leye_cr");
    filter->param_ma_b_ex_leye_ax = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_ex_leye_ax");
    filter->param_ma_b_ex_rbrow_cr = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_ex_rbrow_cr");
    filter->param_ma_b_ex_lbrow_cr = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_ex_lbrow_cr");
    filter->param_ma_b_ex_mouth_cr = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_ex_mouth_cr");
    filter->param_ma_b_ex_nostr_cr = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_ex_nostr_cr");
    filter->param_ma_b_ue_r_cr = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_ue_r_cr");
    filter->param_ma_b_ue_l_cr = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_ue_l_cr");
    filter->param_ma_b_eb_r_cr = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_eb_r_cr");
    filter->param_ma_b_eb_l_cr = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_eb_l_cr");
    filter->param_ma_b_teeth_cr = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_teeth_cr");
    filter->param_ma_b_teeth_st = gs_effect_get_param_by_name(filter->mask_atlas_effect, "b_teeth_st");
  }
  if (filter->displacement_effect) {
    init_effect_default_params(filter->displacement_effect);
    filter->param_disp_gpu_params = gs_effect_get_param_by_name(filter->displacement_effect, "gpu_params");
    filter->param_disp_use_gpu_params = gs_effect_get_param_by_name(filter->displacement_effect, "use_gpu_params");
    filter->param_disp_roi_px = gs_effect_get_param_by_name(filter->displacement_effect, "fx_disp_roi_px");
    filter->param_disp_fx_flags = gs_effect_get_param_by_name(filter->displacement_effect, "fx_flags");
    filter->param_disp_fx_flags2 = gs_effect_get_param_by_name(filter->displacement_effect, "fx_flags2");
    filter->param_disp_fx_eye_r_cr = gs_effect_get_param_by_name(filter->displacement_effect, "fx_eye_r_cr");
    filter->param_disp_fx_eye_r_ax = gs_effect_get_param_by_name(filter->displacement_effect, "fx_eye_r_ax");
    filter->param_disp_fx_eye_r_st = gs_effect_get_param_by_name(filter->displacement_effect, "fx_eye_r_st");
    filter->param_disp_fx_eye_l_cr = gs_effect_get_param_by_name(filter->displacement_effect, "fx_eye_l_cr");
    filter->param_disp_fx_eye_l_ax = gs_effect_get_param_by_name(filter->displacement_effect, "fx_eye_l_ax");
    filter->param_disp_fx_eye_l_st = gs_effect_get_param_by_name(filter->displacement_effect, "fx_eye_l_st");
    filter->param_disp_fx_nose_cr = gs_effect_get_param_by_name(filter->displacement_effect, "fx_nose_cr");
    filter->param_disp_fx_nose_ax = gs_effect_get_param_by_name(filter->displacement_effect, "fx_nose_ax");
    filter->param_disp_fx_nose_v = gs_effect_get_param_by_name(filter->displacement_effect, "fx_nose_v");
    filter->param_disp_fx_mouth_cr = gs_effect_get_param_by_name(filter->displacement_effect, "fx_mouth_cr");
    filter->param_disp_fx_mouth_ax = gs_effect_get_param_by_name(filter->displacement_effect, "fx_mouth_ax");
    filter->param_disp_fx_chin_cr = gs_effect_get_param_by_name(filter->displacement_effect, "fx_chin_cr");
    filter->param_disp_fx_chin_ax = gs_effect_get_param_by_name(filter->displacement_effect, "fx_chin_ax");
    filter->param_disp_fx_chin_sv = gs_effect_get_param_by_name(filter->displacement_effect, "fx_chin_sv");
    filter->param_disp_fx_c0_cr = gs_effect_get_param_by_name(filter->displacement_effect, "fx_c0_cr");
    filter->param_disp_fx_c0_du = gs_effect_get_param_by_name(filter->displacement_effect, "fx_c0_du");
    filter->param_disp_fx_c1_cr = gs_effect_get_param_by_name(filter->displacement_effect, "fx_c1_cr");
    filter->param_disp_fx_c1_du = gs_effect_get_param_by_name(filter->displacement_effect, "fx_c1_du");
    filter->param_disp_fx_c2_cr = gs_effect_get_param_by_name(filter->displacement_effect, "fx_c2_cr");
    filter->param_disp_fx_c2_du = gs_effect_get_param_by_name(filter->displacement_effect, "fx_c2_du");
    filter->param_disp_fx_c3_cr = gs_effect_get_param_by_name(filter->displacement_effect, "fx_c3_cr");
    filter->param_disp_fx_c3_du = gs_effect_get_param_by_name(filter->displacement_effect, "fx_c3_du");
    filter->param_disp_fx_contour_v = gs_effect_get_param_by_name(filter->displacement_effect, "fx_contour_v");
  }
  if (filter->downscale_effect) {
    init_effect_default_params(filter->downscale_effect);
    filter->param_downscale_image = gs_effect_get_param_by_name(filter->downscale_effect, "image");
  }

  filter->capture_texrender = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
  // CRITICAL: GS_BGRA_UNORM creates DXGI_FORMAT_B8G8R8A8_UNORM (non-typeless),
  // required by NvCVImage_InitFromD3D11Texture. GS_BGRA creates _TYPELESS and fails.
  filter->downscale_texrender = gs_texrender_create(GS_BGRA_UNORM, GS_ZS_NONE);
  filter->gpu_params_tex = gs_texture_create(64, 1, GS_RGBA32F, 1, nullptr, 0);
  if (char* cs_path = obs_module_file("shaders/face-lock-compute.hlsl")) {
    filter->compute_shader_path = cs_path;
    bfree(cs_path);
  }
  obs_leave_graphics();

  const auto& caps = loader.capabilities();
  if (!filter->is_d3d11) {
    filter->runtime_status.sdk_available = false;
    filter->runtime_status.backend_message =
        "OBS renderer is not Direct3D 11; Face Lock requires Direct3D 11 (pass-through)";
  } else {
    filter->runtime_status.sdk_available = caps.available;
    filter->runtime_status.backend_message = caps.status_message;
  }
  obs_log(LOG_INFO, "Backend status: %s (sdk_version=%s runtime_dir=%s)",
          filter->runtime_status.backend_message.c_str(),
          caps.sdk_version.c_str(),
          caps.runtime_dir.c_str());

  return filter;
}

void filter_destroy(void* data) {
  auto* filter = static_cast<FaceLockFilter*>(data);
  if (!filter) return;

  obs_enter_graphics();
  filter->face_mesh_renderer.release();
  filter->gpu_compute.release();
  filter->tracker.release();
  filter->interop.release();

  if (filter->face_mesh_mask_tex) {
    gs_texture_destroy(filter->face_mesh_mask_tex);
    filter->face_mesh_mask_tex = nullptr;
  }
  if (filter->face_mesh_wireframe_tex) {
    gs_texture_destroy(filter->face_mesh_wireframe_tex);
    filter->face_mesh_wireframe_tex = nullptr;
  }
  if (filter->gpu_params_tex) {
    gs_texture_destroy(filter->gpu_params_tex);
    filter->gpu_params_tex = nullptr;
  }

  if (filter->displacement_texrender) {
    gs_texrender_destroy(filter->displacement_texrender);
    filter->displacement_texrender = nullptr;
  }
  if (filter->mask_atlas_temp_texrender) {
    gs_texrender_destroy(filter->mask_atlas_temp_texrender);
    filter->mask_atlas_temp_texrender = nullptr;
  }
  if (filter->mask_atlas_texrender) {
    gs_texrender_destroy(filter->mask_atlas_texrender);
    filter->mask_atlas_texrender = nullptr;
  }
  if (filter->beauty_b_texrender) {
    gs_texrender_destroy(filter->beauty_b_texrender);
    filter->beauty_b_texrender = nullptr;
  }
  if (filter->beauty_a_texrender) {
    gs_texrender_destroy(filter->beauty_a_texrender);
    filter->beauty_a_texrender = nullptr;
  }
  if (filter->beauty_mean_p_texrender) {
    gs_texrender_destroy(filter->beauty_mean_p_texrender);
    filter->beauty_mean_p_texrender = nullptr;
  }
  if (filter->beauty_temp_texrender) {
    gs_texrender_destroy(filter->beauty_temp_texrender);
    filter->beauty_temp_texrender = nullptr;
  }
  if (filter->beauty_coarse_texrender) {
    gs_texrender_destroy(filter->beauty_coarse_texrender);
    filter->beauty_coarse_texrender = nullptr;
  }
  if (filter->beauty_fine_texrender) {
    gs_texrender_destroy(filter->beauty_fine_texrender);
    filter->beauty_fine_texrender = nullptr;
  }
  if (filter->downscale_texrender) {
    gs_texrender_destroy(filter->downscale_texrender);
    filter->downscale_texrender = nullptr;
  }
  if (filter->capture_texrender) {
    gs_texrender_destroy(filter->capture_texrender);
    filter->capture_texrender = nullptr;
  }
  if (filter->displacement_effect) {
    gs_effect_destroy(filter->displacement_effect);
    filter->displacement_effect = nullptr;
  }
  if (filter->mask_atlas_effect) {
    gs_effect_destroy(filter->mask_atlas_effect);
    filter->mask_atlas_effect = nullptr;
  }
  if (filter->beauty_effect) {
    gs_effect_destroy(filter->beauty_effect);
    filter->beauty_effect = nullptr;
  }
  if (filter->downscale_effect) {
    gs_effect_destroy(filter->downscale_effect);
    filter->downscale_effect = nullptr;
  }
  if (filter->stabilize_effect) {
    gs_effect_destroy(filter->stabilize_effect);
    filter->stabilize_effect = nullptr;
  }
  obs_leave_graphics();

  filter->diag_writer.stop_and_join();
  unregister_filter_instance(filter->instance_id);

  delete filter;
}

obs_properties_t* filter_get_properties(void* data) {
  auto* filter = static_cast<FaceLockFilter*>(data);
  const RuntimeStatus status = filter ? filter->runtime_status : RuntimeStatus{};
  return create_filter_properties(status,
                                  filter ? filter->context : nullptr,
                                  filter ? filter->instance_id : 0);
}

void filter_video_tick(void* data, float /*seconds*/) {
  auto* filter = static_cast<FaceLockFilter*>(data);
  if (!filter) return;
  ++filter->render_tick;
}

uint32_t filter_get_width(void* data) {
  auto* filter = static_cast<FaceLockFilter*>(data);
  if (!filter || !filter->context) return 0;
  obs_source_t* target = obs_filter_get_target(filter->context);
  if (!target) return 0;
  const uint32_t src_w = obs_source_get_base_width(target);
  const uint32_t src_h = obs_source_get_base_height(target);
  FilterSettings s;
  {
    std::lock_guard<std::mutex> lock(filter->settings_mutex);
    s = filter->settings;
  }
  if (!s.enabled || s.diagnostic_mode == DiagnosticMode::NativePassthrough) return src_w;
  return resolve_output_dimensions(s, src_w, src_h).first;
}

uint32_t filter_get_height(void* data) {
  auto* filter = static_cast<FaceLockFilter*>(data);
  if (!filter || !filter->context) return 0;
  obs_source_t* target = obs_filter_get_target(filter->context);
  if (!target) return 0;
  const uint32_t src_w = obs_source_get_base_width(target);
  const uint32_t src_h = obs_source_get_base_height(target);
  FilterSettings s;
  {
    std::lock_guard<std::mutex> lock(filter->settings_mutex);
    s = filter->settings;
  }
  if (!s.enabled || s.diagnostic_mode == DiagnosticMode::NativePassthrough) return src_h;
  return resolve_output_dimensions(s, src_w, src_h).second;
}

enum gs_color_space filter_get_color_space(void* data,
                                           size_t count,
                                           const enum gs_color_space* preferred_spaces) {
  auto* filter = static_cast<FaceLockFilter*>(data);
  if (!filter || !filter->context) {
    return (count > 0 && preferred_spaces) ? preferred_spaces[0] : GS_CS_SRGB;
  }

  obs_source_t* target = obs_filter_get_target(filter->context);
  if (!target) {
    return (count > 0 && preferred_spaces) ? preferred_spaces[0] : GS_CS_SRGB;
  }

  FilterSettings s;
  {
    std::lock_guard<std::mutex> lock(filter->settings_mutex);
    s = filter->settings;
  }
  if (!s.enabled || s.diagnostic_mode == DiagnosticMode::NativePassthrough) {
    return obs_source_get_color_space(target, count, preferred_spaces);
  }

  const enum gs_color_space source_space =
      obs_source_get_color_space(target, sizeof(kPreferredSpaces) / sizeof(kPreferredSpaces[0]),
                                 kPreferredSpaces);
  enum gs_color_space space = source_space;
  for (size_t i = 0; i < count; ++i) {
    space = preferred_spaces[i];
    if (space == source_space) break;
  }
  return space;
}

void log_diagnostics_if_needed(FaceLockFilter* filter,
                               const FilterSettings& s,
                               const DiagnosticSnapshot& diag,
                               bool force_error_log) {
  const auto now = std::chrono::steady_clock::now();
  const bool periodic = s.performance_logging &&
                        (now - filter->last_log_time >= std::chrono::seconds(2));
  if (!force_error_log && !periodic) return;
  if (periodic) filter->last_log_time = now;

  const auto& caps = MaxineSdkLoader::instance().capabilities();
  char buf[1536];
  std::snprintf(
      buf, sizeof(buf),
      "[diag] sdk=%s avail=%d adapter=\"%s\" src=%ux%u (%s/%s) det=%ux%u(BGRA_UNORM) "
      "out=%ux%u(%s) interop=%d(fmt=%d,st=%d) nvar=%d(st=%d) faces=%u lm=%zu geom=%s(val=%u,eff=%.1f,rej=%u,%.3fms) "
      "qual=%.3f ypr=(%.1f,%.1f,%.1f) res=%.3f sv=%d rv=%d "
      "raw=(%.1f,%.1f) filt=(%.1f,%.1f) pos_fc=%.2f(a=%.3f) scl_raw=%.3f scl_filt=%.3f(fc=%.2f,h=%d) "
      "rot_filt=%.2fdeg(fc=%.2f,h=%d) D=(%.1f,%.1f) dt=%.1fms inits=%u resets=%u(%s) "
      "be=%s->%s(gpu=%d,fb=\"%s\") mask=%s def=%s b_algo=%s "
      "state=%s fallback=\"%s\" infer=%.2fms total=%.2fms",
      caps.sdk_version.c_str(), caps.available ? 1 : 0,
      filter->interop.adapter_name().c_str(),
      diag.src_w, diag.src_h, color_space_name(diag.source_space),
      color_format_name(diag.capture_format),
      diag.det_w, diag.det_h,
      diag.out_w, diag.out_h, color_space_name(diag.output_space),
      diag.interop_ok ? 1 : 0, static_cast<int>(filter->interop.last_dxgi_format()),
      static_cast<int>(filter->interop.last_nvcv_status()),
      diag.tracker_ok ? 1 : 0, static_cast<int>(filter->tracker.last_status()),
      diag.detected_faces, diag.landmark_count,
      to_string(diag.geometry_mode), diag.valid_landmarks, diag.effective_landmarks,
      diag.rejected_landmarks, diag.geometry_ms,
      diag.quality, diag.yaw_deg, diag.pitch_deg, diag.roll_deg,
      diag.fitting_residual, diag.scale_valid ? 1 : 0, diag.rotation_valid ? 1 : 0,
      diag.src_anchor_px.x, diag.src_anchor_px.y,
      diag.motion.anchor_px.x, diag.motion.anchor_px.y,
      diag.motion.pos_diag.effective_cutoff_hz, diag.motion.pos_diag.alpha,
      diag.motion.scale_diag.raw, diag.motion.scale_correction,
      diag.motion.scale_diag.effective_cutoff_hz, diag.motion.scale_diag.held ? 1 : 0,
      diag.motion.theta_rad * (180.0f / std::numbers::pi_v<float>),
      diag.motion.rot_diag.effective_cutoff_hz, diag.motion.rot_diag.held ? 1 : 0,
      diag.xform.translation.x, diag.xform.translation.y,
      diag.motion.dt_sec * 1000.0f, diag.motion.init_count, diag.motion.reset_count,
      diag.motion.last_reset_reason.c_str(),
      to_string(diag.requested_geometry_backend), to_string(diag.effective_geometry_backend),
      diag.gpu_compute_ok ? 1 : 0, diag.geometry_fallback_reason.c_str(),
      to_string(diag.effective_mask_backend), to_string(diag.effective_deformation_backend),
      to_string(diag.beauty_algorithm),
      tracking_state_name(diag.state),
      diag.fallback_reason.c_str(),
      diag.inference_ms, diag.total_ms);
  filter->diag_writer.enqueue_log(force_error_log ? LOG_WARNING : LOG_INFO, buf);
}

Transform run_same_frame_tracking(FaceLockFilter* filter,
                                  gs_texture_t* src_tex,
                                  uint32_t src_w,
                                  uint32_t src_h,
                                  uint32_t out_w,
                                  uint32_t out_h,
                                  enum gs_color_space source_space,
                                  enum gs_color_format capture_format,
                                  const FilterSettings& s,
                                  DiagnosticSnapshot& diag) {
  const auto t_start = std::chrono::steady_clock::now();
  const int64_t timestamp_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(t_start - filter->start_time).count();

  diag.source_space = source_space;
  diag.output_space = gs_get_color_space();
  diag.capture_format = capture_format;
  diag.src_w = src_w;
  diag.src_h = src_h;
  diag.out_w = out_w;
  diag.out_h = out_h;
  diag.target_px = {s.target_x * static_cast<float>(out_w),
                    s.target_y * static_cast<float>(out_h)};

  diag.requested_geometry_backend = s.geometry_backend;
  diag.effective_geometry_backend = s.geometry_backend;
  diag.effective_mask_backend = s.facial_mask_backend;
  diag.beauty_algorithm = s.beauty_filter_algorithm;
  filter->cached_used_gpu_compute = false;

  const bool stab_needs_tracking = s.lock_position || s.lock_scale || s.lock_rotation;
  const bool diag_needs_tracking =
      s.debug_overlay || s.performance_logging || s.diagnostic_csv_export ||
      s.diagnostic_mode == DiagnosticMode::LandmarkOverlay ||
      s.diagnostic_mode == DiagnosticMode::AnchorOverlay ||
      s.diagnostic_mode == DiagnosticMode::DownscaledInputPreview ||
      s.diagnostic_mode == DiagnosticMode::BeautyMaskPreview ||
      s.diagnostic_mode == DiagnosticMode::FaceMeshOverlay;
  const TrackingRequirements req =
      filter->effect_stack.combined_requirements(s, stab_needs_tracking || diag_needs_tracking);
  if (!req.need_landmarks) {
    filter->effect_stack.reset();
    diag.state = TrackingState::Tracking;
    diag.fallback_reason = "tracking_idle";
    return compute_baseline_transform(src_w, src_h, out_w, out_h, s);
  }

  auto& loader = MaxineSdkLoader::instance();
  if (!filter->is_d3d11 || !loader.capabilities().available || !filter->downscale_effect ||
      !filter->downscale_texrender) {
    diag.fallback_reason = !filter->is_d3d11 ? "not_d3d11" : "sdk_unavailable";
    diag.state = TrackingState::Unavailable;
    return compute_baseline_transform(src_w, src_h, out_w, out_h, s);
  }

  Geometry geom{};
  bool has_geom = false;
  const bool run_detection =
      (s.detection_interval <= 1) ||
      ((filter->frame_counter % static_cast<uint64_t>(s.detection_interval)) == 0);
  ++filter->frame_counter;

  const auto [det_w, det_h] = compute_inference_dimensions(src_w, src_h, s.detection_resolution);
  diag.det_w = det_w;
  diag.det_h = det_h;

  bool error_transition = false;
  if (run_detection) {
    std::string err;
    const bool want_face_mesh =
        s.beauty_enabled ||
        (s.diagnostic_mode == DiagnosticMode::BeautyMaskPreview) ||
        (s.diagnostic_mode == DiagnosticMode::FaceMeshOverlay);
    if (!filter->tracker.ensure_initialized(loader, s.landmark_count, s.temporal_optimization,
                                            &err, want_face_mesh)) {
      diag.fallback_reason = err;
      diag.state = TrackingState::Error;
      if (!filter->logged_runtime_error) {
        obs_log(LOG_WARNING, "Maxine LandmarkTracker init failed: %s", err.c_str());
        filter->logged_runtime_error = true;
        error_transition = true;
      }
      filter->runtime_status.backend_message = err;
      return compute_baseline_transform(src_w, src_h, out_w, out_h, s);
    }

    // Downscale into GS_BGRA_UNORM without sRGB framebuffer gamma encoding so Maxine
    // receives SDR 8-bit sRGB bytes cleanly.
    const bool prev_srgb = gs_framebuffer_srgb_enabled();
    gs_enable_framebuffer_srgb(false);
    gs_texrender_reset(filter->downscale_texrender);
    bool downscaled = false;
    if (gs_texrender_begin(filter->downscale_texrender, det_w, det_h)) {
      struct vec4 clear_color{};
      gs_clear(GS_CLEAR_COLOR, &clear_color, 0.0f, 0);
      gs_ortho(0.0f, static_cast<float>(det_w), 0.0f, static_cast<float>(det_h), -100.0f, 100.0f);
      gs_blend_state_push();
      gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);

      const char* downscale_tech =
          (source_space == GS_CS_SRGB) ? "Draw" : "DrawLinearToSrgb";
      gs_effect_set_texture(filter->param_downscale_image, src_tex);
      while (gs_effect_loop(filter->downscale_effect, downscale_tech)) {
        gs_draw_sprite(src_tex, 0, det_w, det_h);
      }

      gs_blend_state_pop();
      gs_texrender_end(filter->downscale_texrender);
      downscaled = true;
    }
    gs_enable_framebuffer_srgb(prev_srgb);

    gs_texture_t* det_tex =
        downscaled ? gs_texrender_get_texture(filter->downscale_texrender) : nullptr;
    ID3D11Texture2D* d3d_tex =
        det_tex ? static_cast<ID3D11Texture2D*>(gs_texture_get_obj(det_tex)) : nullptr;

    if (!d3d_tex) {
      diag.fallback_reason = "downscale_tex_null";
      diag.state = TrackingState::Error;
    } else if (filter->interop.transfer_texture_to_bgr(
                   loader, d3d_tex, det_w, det_h, filter->tracker.stream(), &err)) {
      diag.interop_ok = true;
      const auto t_inf0 = std::chrono::steady_clock::now();
      const FrameKey fk{filter->epoch, filter->render_tick, src_w, src_h};
      FaceSample& sample = filter->scratch_sample;
      if (filter->tracker.run(filter->interop.bgr_image(), src_w, src_h, fk, timestamp_ns,
                              sample, &err)) {
        diag.inference_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_inf0).count();
        diag.tracker_ok = true;
        diag.detected_faces = sample.detected_faces;
        diag.landmark_count = sample.landmarks_px.size();
        diag.quality = sample.quality;
        std::swap(filter->last_sample, sample);
        filter->logged_runtime_error = false;
        filter->runtime_status.backend_message = loader.capabilities().status_message;

        if (s.geometry_backend == GeometryBackend::CpuCompatibility) {
          const bool need_weights =
              s.debug_overlay || s.diagnostic_mode == DiagnosticMode::LandmarkOverlay;
          geom = extract_face_geometry(filter->last_sample, s.tracking_anchor, 0.15f,
                                       s.stabilization_geometry, need_weights);
          has_geom = geom.valid;
          filter->last_geometry = geom;
          filter->has_last_geometry = has_geom;
          if (!has_geom) {
            diag.fallback_reason =
                (filter->last_sample.quality < 0.15f) ? "low_landmark_confidence" : "invalid_landmarks";
          }
        }
      } else {
        diag.fallback_reason = err;
        diag.state = TrackingState::Error;
        if (!filter->logged_runtime_error) {
          obs_log(LOG_WARNING, "%s", err.c_str());
          filter->logged_runtime_error = true;
          error_transition = true;
        }
        filter->runtime_status.backend_message = err;
      }
    } else {
      diag.fallback_reason = err;
      diag.state = TrackingState::Error;
      if (!filter->logged_runtime_error) {
        obs_log(LOG_WARNING, "%s", err.c_str());
        filter->logged_runtime_error = true;
        error_transition = true;
      }
      filter->runtime_status.backend_message = err;
    }
  } else if (filter->has_last_geometry) {
    geom = filter->last_geometry;
    has_geom = geom.valid;
    diag.interop_ok = true;
    diag.tracker_ok = true;
    diag.detected_faces = filter->last_sample.detected_faces;
    diag.landmark_count = filter->last_sample.landmarks_px.size();
    diag.quality = filter->last_sample.quality;
  }

  if (s.geometry_backend == GeometryBackend::GpuCompute) {
    float dt_sec = 0.0f;
    if (filter->gpu_has_prev_timestamp && timestamp_ns > filter->gpu_prev_timestamp_ns) {
      dt_sec = static_cast<float>(timestamp_ns - filter->gpu_prev_timestamp_ns) * 1e-9f;
    }
    filter->gpu_prev_timestamp_ns = timestamp_ns;
    filter->gpu_has_prev_timestamp = true;

    std::string gpu_err;
    ID3D11Texture2D* obs_param_d3d =
        filter->gpu_params_tex
            ? static_cast<ID3D11Texture2D*>(gs_texture_get_obj(filter->gpu_params_tex))
            : nullptr;
    ID3D11Device* d3d_dev = nullptr;
    ID3D11DeviceContext* d3d_ctx = nullptr;
    if (obs_param_d3d) {
      obs_param_d3d->GetDevice(&d3d_dev);
      if (d3d_dev) {
        d3d_dev->GetImmediateContext(&d3d_ctx);
      }
    }

    const bool use_disp_hint =
        (s.deformation_backend == DeformationBackend::GpuDisplacementMap) ||
        (s.deformation_backend == DeformationBackend::Auto && out_w * out_h >= 2560u * 1440u);

    bool gpu_ok = false;
    if (!obs_param_d3d || !d3d_dev || !d3d_ctx) {
      gpu_err = "gpu_params_d3d_unavailable";
    } else if (filter->gpu_compute.ensure_initialized(d3d_dev, filter->compute_shader_path, &gpu_err)) {
      const GpuFrameConfig cfg = build_gpu_frame_config(
          s, filter->last_sample, src_w, src_h, out_w, out_h, dt_sec,
          filter->epoch, filter->gpu_need_full_reset, filter->gpu_need_recalibrate,
          use_disp_hint);
      gpu_ok = filter->gpu_compute.execute(d3d_ctx, cfg, filter->last_sample, obs_param_d3d, &gpu_err);
      if (gpu_ok) {
        filter->gpu_need_full_reset = false;
        filter->gpu_need_recalibrate = false;
      }
    }
    Transform gpu_xform{};
    gpu_xform.valid = true;
    const bool need_gpu_xform_readback =
        gpu_ok &&
        (s.debug_overlay || s.diagnostic_mode == DiagnosticMode::LandmarkOverlay ||
         s.diagnostic_mode == DiagnosticMode::AnchorOverlay);
    if (need_gpu_xform_readback) {
      std::array<float, 64 * 4> gp{};
      if (filter->gpu_compute.readback_params_for_test(d3d_ctx, gp, nullptr)) {
        const float a = gp[0], b = gp[1], c = gp[2], d = gp[3];
        const float ox = gp[4], oy = gp[5];
        const float det = a * d - b * c;
        if (std::abs(det) > 1e-8f) {
          const float inv_det = 1.0f / det;
          gpu_xform.inv_linear = {a, b, c, d};
          gpu_xform.inv_offset = {ox, oy};
          gpu_xform.linear = {d * inv_det, -b * inv_det, -c * inv_det, a * inv_det};
          gpu_xform.translation = {-(gpu_xform.linear.m00 * ox + gpu_xform.linear.m01 * oy),
                                   -(gpu_xform.linear.m10 * ox + gpu_xform.linear.m11 * oy)};
        }
        filter->last_geometry.anchor_px = {gp[49 * 4 + 0], gp[49 * 4 + 1]};
        filter->last_geometry.valid = filter->last_sample.valid;
        filter->has_last_geometry = filter->last_sample.valid;
      }
    }
    if (d3d_ctx) d3d_ctx->Release();
    if (d3d_dev) d3d_dev->Release();

    if (gpu_ok) {
      diag.gpu_compute_ok = true;
      diag.effective_geometry_backend = GeometryBackend::GpuCompute;
      diag.state = filter->last_sample.valid ? TrackingState::Tracking : TrackingState::Acquiring;
      filter->cached_used_gpu_compute = true;
      filter->logged_gpu_compute_fallback = false;
      diag.xform = gpu_xform;
      diag.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
      log_diagnostics_if_needed(filter, s, diag, error_transition);
      return gpu_xform;
    }

    diag.gpu_compute_ok = false;
    diag.geometry_fallback_reason = gpu_err;
    if (!filter->logged_gpu_compute_fallback) {
      obs_log(LOG_WARNING, "GPU Compute pipeline unavailable (%s)%s",
              gpu_err.c_str(),
              s.geometry_auto_fallback ? "; falling back to CPU compatibility backend"
                                       : "; automatic fallback disabled");
      filter->logged_gpu_compute_fallback = true;
    }

    if (!s.geometry_auto_fallback) {
      diag.effective_geometry_backend = GeometryBackend::GpuCompute;
      diag.state = TrackingState::Error;
      diag.fallback_reason = gpu_err;
      Transform base = compute_baseline_transform(src_w, src_h, out_w, out_h, s);
      diag.xform = base;
      diag.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
      log_diagnostics_if_needed(filter, s, diag, true);
      return base;
    }

    // Automatic CPU fallback: compute CPU geometry now if detection ran this frame
    diag.effective_geometry_backend = GeometryBackend::CpuCompatibility;
    if (filter->last_sample.valid) {
      const bool need_weights =
          s.debug_overlay || s.diagnostic_mode == DiagnosticMode::LandmarkOverlay;
      geom = extract_face_geometry(filter->last_sample, s.tracking_anchor, 0.15f,
                                   s.stabilization_geometry, need_weights);
      has_geom = geom.valid;
      filter->last_geometry = geom;
      filter->has_last_geometry = has_geom;
    }
  } else {
    diag.effective_geometry_backend = GeometryBackend::CpuCompatibility;
  }

  if (has_geom) {
    constexpr float kRadToDeg = 180.0f / std::numbers::pi_v<float>;
    diag.anchor_confidence = geom.anchor_confidence;
    diag.src_anchor_px = geom.anchor_px;
    diag.raw_anchor_px = {
        geom.anchor_px.x * static_cast<float>(det_w) / static_cast<float>(src_w),
        geom.anchor_px.y * static_cast<float>(det_h) / static_cast<float>(src_h)};
    diag.yaw_deg = geom.yaw_rad * kRadToDeg;
    diag.pitch_deg = geom.pitch_rad * kRadToDeg;
    diag.roll_deg = geom.roll_rad * kRadToDeg;
    diag.fitting_residual = geom.fitting_residual;
    diag.scale_valid = geom.scale_valid;
    diag.rotation_valid = geom.rotation_valid;
    diag.geometry_mode = geom.geometry_mode;
    diag.valid_landmarks = geom.valid_landmarks;
    diag.effective_landmarks = geom.effective_landmarks;
    diag.rejected_landmarks = geom.rejected_landmarks;
    diag.region_weights = geom.region_weights;
    diag.geometry_ms = geom.geometry_ms;
  }

  const float base_scale = compute_base_scale(src_w, src_h, out_w, out_h);
  const auto scale_res = filter->scale_ctrl.update(geom, s, base_scale, out_h);
  const auto roll_res = filter->roll_ctrl.update(geom, s);

  const MotionOutput motion = filter->motion_ctrl.update(
      filter->epoch, timestamp_ns, src_w, src_h,
      has_geom && geom.position_valid, geom.anchor_px,
      scale_res.valid || scale_res.held, scale_res.correction,
      roll_res.valid || roll_res.held, roll_res.theta_rad, s,
      geom.position_confidence);
  diag.motion = motion;
  diag.state = motion.state;

  // Populate shared FaceTrackingFrame and update active facial effects (FX0 - FX3)
  filter->tracking_frame.frame_id = filter->render_tick;
  filter->tracking_frame.timestamp_ns = timestamp_ns;
  filter->tracking_frame.source_width = src_w;
  filter->tracking_frame.source_height = src_h;
  filter->tracking_frame.inference_width = det_w;
  filter->tracking_frame.inference_height = det_h;
  filter->tracking_frame.inference_ms = diag.inference_ms;
  filter->tracking_frame.geometry_ms = diag.geometry_ms;
  if (has_geom && filter->last_sample.valid) {
    filter->tracking_frame.faces.resize(1);
    TrackedFace& tf = filter->tracking_frame.faces[0];
    tf.tracking_id = 1;
    tf.sample = &filter->last_sample;
    tf.geometry = geom;
    tf.semantic = extract_semantic_landmarks(filter->last_sample);
    tf.tracking_confidence = filter->last_sample.quality;
    tf.landmarks_valid = tf.semantic.valid;
    tf.pose_valid = filter->last_sample.pose.has_value();
  } else {
    filter->tracking_frame.faces.clear();
  }
  const FrameTiming fx_timing{timestamp_ns, motion.dt_sec, filter->epoch, filter->render_tick};
  filter->effect_stack.update(filter->tracking_frame, fx_timing, s);

  Transform xform{};
  if (s.diagnostic_mode == DiagnosticMode::CapturedTexturePassthrough ||
      s.diagnostic_mode == DiagnosticMode::LandmarkOverlay ||
      s.diagnostic_mode == DiagnosticMode::AnchorOverlay) {
    xform = compute_baseline_transform(src_w, src_h, out_w, out_h, FilterSettings{});
  } else if (s.diagnostic_mode == DiagnosticMode::ForcedTranslation200Px) {
    xform = compute_baseline_transform(src_w, src_h, out_w, out_h, FilterSettings{});
    xform.translation.x = 200.0f;
    xform.inv_offset.x = -200.0f;
  } else {
    xform = compute_transform(
        src_w, src_h, out_w, out_h, s, motion.anchor_px, motion.has_valid_pose,
        motion.scale_correction, scale_res.saturated, motion.theta_rad, roll_res.saturated);
  }

  diag.xform = xform;
  diag.total_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

  if (s.diagnostic_csv_export) {
    char csv_line[512];
    const int n = std::snprintf(
        csv_line, sizeof(csv_line),
        "%llu,%.4f,%zu,%s,%u,%.4f,%u,%.4f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.6f,%.5f,%.5f,%.6f,%.6f,%.3f,%.3f,%.4f,%.4f\n",
        static_cast<unsigned long long>(filter->render_tick),
        motion.dt_sec * 1000.0f, diag.landmark_count, to_string(diag.geometry_mode),
        diag.valid_landmarks, diag.effective_landmarks, diag.rejected_landmarks, diag.geometry_ms,
        diag.src_anchor_px.x, diag.src_anchor_px.y, motion.anchor_px.x, motion.anchor_px.y,
        diag.yaw_deg, diag.pitch_deg, diag.roll_deg, diag.fitting_residual,
        scale_res.correction, motion.scale_correction, roll_res.theta_rad, motion.theta_rad,
        xform.translation.x, xform.translation.y, diag.inference_ms, diag.total_ms);
    if (n > 0) {
      filter->diag_writer.enqueue_csv(std::string(csv_line, static_cast<size_t>(std::min<int>(n, sizeof(csv_line) - 1))));
    }
  } else {
    filter->diag_writer.request_csv_close();
  }

  log_diagnostics_if_needed(filter, s, diag, error_transition);
  return xform;
}

void draw_debug_overlay(const FaceLockFilter* filter,
                        const FilterSettings& s,
                        const Transform& xform,
                        uint32_t out_w,
                        uint32_t out_h) {
  const bool show_overlay = s.debug_overlay ||
                            s.diagnostic_mode == DiagnosticMode::LandmarkOverlay ||
                            s.diagnostic_mode == DiagnosticMode::AnchorOverlay;
  if (!show_overlay) return;

  gs_effect_t* solid = obs_get_base_effect(OBS_EFFECT_SOLID);
  if (!solid) return;
  gs_eparam_t* color_param = gs_effect_get_param_by_name(solid, "color");
  if (!color_param) return;

  const bool draw_landmarks =
      s.debug_overlay || s.diagnostic_mode == DiagnosticMode::LandmarkOverlay;
  const bool draw_anchor =
      s.debug_overlay || s.diagnostic_mode == DiagnosticMode::AnchorOverlay ||
      s.diagnostic_mode == DiagnosticMode::LandmarkOverlay;

  gs_blend_state_push();
  gs_blend_function(GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA);

  if (draw_landmarks && filter->last_sample.valid) {
    const RectF& b = filter->last_sample.box_px;
    const Vec2 p0 = apply_forward(xform, {b.x, b.y});
    const Vec2 p1 = apply_forward(xform, {b.x + b.width, b.y + b.height});
    const RectF out_box{std::min(p0.x, p1.x), std::min(p0.y, p1.y),
                        std::abs(p1.x - p0.x), std::abs(p1.y - p0.y)};
    draw_rect_outline(solid, color_param, out_box, 2.0f, 1.0f, 0.85f, 0.0f, 0.9f);

    const auto& weights = filter->last_geometry.landmark_weights;
    const bool has_weights = (weights.size() == filter->last_sample.landmarks_px.size());
    for (size_t i = 0; i < filter->last_sample.landmarks_px.size(); ++i) {
      const Vec2 out_pt = apply_forward(xform, filter->last_sample.landmarks_px[i]);
      float r = 0.2f, g = 0.85f, b = 1.0f, a = 0.9f;
      if (has_weights) {
        const float w = weights[i];
        if (w >= 0.60f) {
          r = 0.15f; g = 0.95f; b = 0.25f; a = 0.95f;
        } else if (w >= 0.20f) {
          r = 1.00f; g = 0.85f; b = 0.15f; a = 0.92f;
        } else if (w >= 0.02f) {
          r = 1.00f; g = 0.45f; b = 0.10f; a = 0.85f;
        } else {
          r = 0.90f; g = 0.20f; b = 0.20f; a = 0.65f;
        }
      }
      draw_solid_rect(solid, color_param, out_pt.x - 1.5f, out_pt.y - 1.5f, 3.0f, 3.0f, r, g, b, a);
    }
  }

  if (draw_anchor) {
    // Target crosshair (cyan)
    const Vec2 target_px{s.target_x * static_cast<float>(out_w),
                         s.target_y * static_cast<float>(out_h)};
    draw_crosshair(solid, color_param, target_px, 14.0f, 2.0f, 0.0f, 1.0f, 1.0f, 0.9f);

    // Measured anchor crosshair (green if valid, red if lost)
    if (filter->has_last_geometry && filter->last_geometry.valid) {
      const Vec2 out_anchor = apply_forward(xform, filter->last_geometry.anchor_px);
      draw_crosshair(solid, color_param, out_anchor, 10.0f, 2.0f, 0.1f, 1.0f, 0.2f, 0.95f);
    } else {
      draw_crosshair(solid, color_param, target_px, 18.0f, 2.0f, 1.0f, 0.2f, 0.2f, 0.9f);
    }
  }

  gs_blend_state_pop();
}

void filter_video_render(void* data, gs_effect_t* /*effect*/) {
  auto* filter = static_cast<FaceLockFilter*>(data);
  if (!filter || !filter->context) return;

  FilterSettings s;
  uint64_t s_ver = 0;
  {
    std::lock_guard<std::mutex> lock(filter->settings_mutex);
    s = filter->settings;
    s_ver = filter->settings_version;
  }

  if (!s.enabled || s.diagnostic_mode == DiagnosticMode::NativePassthrough ||
      !filter->stabilize_effect || !filter->capture_texrender) {
    obs_source_skip_video_filter(filter->context);
    return;
  }

  obs_source_t* target = obs_filter_get_target(filter->context);
  obs_source_t* parent = obs_filter_get_parent(filter->context);
  if (!target || !parent) {
    obs_source_skip_video_filter(filter->context);
    return;
  }

  const uint32_t src_w = obs_source_get_base_width(target);
  const uint32_t src_h = obs_source_get_base_height(target);
  if (src_w == 0 || src_h == 0) {
    obs_source_skip_video_filter(filter->context);
    return;
  }

  if (src_w != filter->last_source_w || src_h != filter->last_source_h) {
    filter->last_source_w = src_w;
    filter->last_source_h = src_h;
    ++filter->epoch;
    filter->scale_ctrl.reset();
    filter->roll_ctrl.reset();
    filter->motion_ctrl.reset(filter->epoch);
    filter->has_last_geometry = false;
    filter->cached_render_tick = 0;
  }

  const int req_lm = (s.landmark_count == 126) ? 126 : 68;
  if (filter->last_landmark_count != 0 && filter->last_landmark_count != req_lm) {
    ++filter->epoch;
    filter->scale_ctrl.reset();
    filter->roll_ctrl.reset();
    filter->motion_ctrl.reset(filter->epoch, "landmark_model_changed");
    filter->effect_stack.reset();
    filter->last_sample = {};
    filter->last_geometry = {};
    filter->has_last_geometry = false;
    filter->cached_render_tick = 0;
    filter->frame_counter = 0;
    filter->gpu_need_full_reset = true;
    obs_log(LOG_INFO,
            "[tracker] Landmark model changed (%d -> %d points); resetting tracking state",
            filter->last_landmark_count, req_lm);
  }
  filter->last_landmark_count = req_lm;

  if (filter->last_geometry_mode != s.stabilization_geometry) {
    filter->last_geometry_mode = s.stabilization_geometry;
    filter->last_geometry = {};
    filter->has_last_geometry = false;
    filter->cached_render_tick = 0;
    filter->frame_counter = 0;
    filter->gpu_need_recalibrate = true;
    obs_log(LOG_INFO, "[tracker] Stabilization geometry changed -> %s",
            to_string(s.stabilization_geometry));
  }

  const auto [out_w, out_h] = resolve_output_dimensions(s, src_w, src_h);
  if (out_w == 0 || out_h == 0) {
    obs_source_skip_video_filter(filter->context);
    return;
  }

  const enum gs_color_space source_space = obs_source_get_color_space(
      target, sizeof(kPreferredSpaces) / sizeof(kPreferredSpaces[0]), kPreferredSpaces);
  const enum gs_color_format capture_format = gs_get_format_from_space(source_space);
  if (gs_texrender_get_format(filter->capture_texrender) != capture_format) {
    gs_texrender_destroy(filter->capture_texrender);
    filter->capture_texrender = gs_texrender_create(capture_format, GS_ZS_NONE);
    filter->cached_render_tick = 0;
    if (!filter->capture_texrender) {
      obs_source_skip_video_filter(filter->context);
      return;
    }
  }

  gs_texture_t* cached_tex = gs_texrender_get_texture(filter->capture_texrender);
  const bool cache_hit =
      (cached_tex != nullptr) &&
      (filter->cached_render_tick == filter->render_tick) &&
      (filter->cached_settings_version == s_ver) &&
      (filter->cached_src_w == src_w) && (filter->cached_src_h == src_h) &&
      (filter->cached_out_w == out_w) && (filter->cached_out_h == out_h) &&
      (filter->cached_source_space == source_space) &&
      filter->cached_transform.valid;

  gs_texture_t* src_tex = nullptr;
  Transform xform{};
  if (cache_hit) {
    src_tex = cached_tex;
    xform = filter->cached_transform;
  } else {
    // Capture upstream filter chain output into owned full-res texrender in source color space
    gs_texrender_reset(filter->capture_texrender);
    gs_blend_state_push();
    gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);

    bool captured = false;
    if (gs_texrender_begin_with_color_space(filter->capture_texrender, src_w, src_h, source_space)) {
      const uint32_t parent_flags = obs_source_get_output_flags(target);
      const bool custom_draw = (parent_flags & OBS_SOURCE_CUSTOM_DRAW) != 0;
      const bool async = (parent_flags & OBS_SOURCE_ASYNC) != 0;

      struct vec4 clear_color{};
      gs_clear(GS_CLEAR_COLOR, &clear_color, 0.0f, 0);
      gs_ortho(0.0f, static_cast<float>(src_w), 0.0f, static_cast<float>(src_h), -100.0f, 100.0f);

      if (target == parent && !custom_draw && !async) {
        obs_source_default_render(target);
      } else {
        obs_source_video_render(target);
      }

      gs_texrender_end(filter->capture_texrender);
      captured = true;
    }
    gs_blend_state_pop();

    src_tex = captured ? gs_texrender_get_texture(filter->capture_texrender) : nullptr;
    if (!src_tex) {
      obs_source_skip_video_filter(filter->context);
      return;
    }

    DiagnosticSnapshot diag{};
    xform = run_same_frame_tracking(filter, src_tex, src_w, src_h, out_w, out_h,
                                    source_space, capture_format, s, diag);
    filter->last_diag = diag;
    filter->cached_render_tick = filter->render_tick;
    filter->cached_settings_version = s_ver;
    filter->cached_src_w = src_w;
    filter->cached_src_h = src_h;
    filter->cached_out_w = out_w;
    filter->cached_out_h = out_h;
    filter->cached_source_space = source_space;
    filter->cached_transform = xform;
  }

  if (s.diagnostic_mode == DiagnosticMode::DownscaledInputPreview) {
    gs_texture_t* det_tex = filter->downscale_texrender
                                ? gs_texrender_get_texture(filter->downscale_texrender)
                                : nullptr;
    if (det_tex) {
      gs_effect_t* def_effect = obs_get_base_effect(OBS_EFFECT_DEFAULT);
      const bool prev_srgb = gs_framebuffer_srgb_enabled();
      gs_enable_framebuffer_srgb(true);
      gs_effect_set_texture_srgb(gs_effect_get_param_by_name(def_effect, "image"), det_tex);
      gs_blend_state_push();
      gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
      while (gs_effect_loop(def_effect, "Draw")) {
        gs_draw_sprite(det_tex, 0, out_w, out_h);
      }
      gs_blend_state_pop();
      gs_enable_framebuffer_srgb(prev_srgb);
      return;
    }
  }

  if (!xform.valid) {
    obs_source_skip_video_filter(filter->context);
    return;
  }

  const enum gs_color_space current_space = gs_get_color_space();
  const float multiplier = compute_color_space_multiplier(current_space, source_space);

  struct vec2 v_src_size{static_cast<float>(src_w), static_cast<float>(src_h)};
  struct vec2 v_out_size{static_cast<float>(out_w), static_cast<float>(out_h)};
  struct vec2 v_inv_row0{xform.inv_linear.m00, xform.inv_linear.m01};
  struct vec2 v_inv_row1{xform.inv_linear.m10, xform.inv_linear.m11};
  struct vec2 v_inv_offset{xform.inv_offset.x, xform.inv_offset.y};
  const float border_alpha = (s.edge_handling == EdgeHandling::Black) ? 1.0f : 0.0f;

  // CRITICAL: Bind src_tex with gs_effect_set_texture_srgb and enable framebuffer sRGB
  // (matching OBS gpu-delay.c) so hardware performs exact sRGB->linear decode on read
  // and linear->sRGB encode on write, preventing double-gamma brightening.
  const bool prev_srgb = gs_framebuffer_srgb_enabled();
  gs_enable_framebuffer_srgb(true);

  gs_effect_set_texture_srgb(filter->param_image, src_tex);
  gs_effect_set_vec2(filter->param_source_size, &v_src_size);
  gs_effect_set_vec2(filter->param_output_size, &v_out_size);
  gs_effect_set_vec2(filter->param_inv_row0, &v_inv_row0);
  gs_effect_set_vec2(filter->param_inv_row1, &v_inv_row1);
  gs_effect_set_vec2(filter->param_inv_offset, &v_inv_offset);
  gs_effect_set_float(filter->param_border_alpha, border_alpha);
  gs_effect_set_float(filter->param_multiplier, multiplier);

  const bool use_gpu_params =
      filter->cached_used_gpu_compute && filter->gpu_params_tex != nullptr &&
      s.diagnostic_mode != DiagnosticMode::CapturedTexturePassthrough &&
      s.diagnostic_mode != DiagnosticMode::ForcedTranslation200Px;

  const ReshapeShaderParams& rp = filter->effect_stack.reshape_params();
  const BeautyShaderParams& bp = filter->effect_stack.beauty_params();
  const bool diag_allows_fx =
      s.diagnostic_mode != DiagnosticMode::CapturedTexturePassthrough &&
      s.diagnostic_mode != DiagnosticMode::ForcedTranslation200Px;
  const bool want_mask_preview = (s.diagnostic_mode == DiagnosticMode::BeautyMaskPreview);

  const bool gpu_beauty_on =
      use_gpu_params && s.beauty_enabled && s.beauty_master_strength > 0.001f &&
      filter->last_sample.valid &&
      (s.beauty_skin_smoothing > 0.001f || s.beauty_blemish_softening > 0.001f ||
       s.beauty_tone_evenness > 0.001f || std::abs(s.beauty_skin_brightness) > 0.001f ||
       std::abs(s.beauty_skin_warmth) > 0.001f || std::abs(s.beauty_skin_saturation) > 0.001f ||
       s.beauty_under_eye > 0.001f || s.beauty_shine_reduction > 0.001f ||
       s.beauty_eye_brightening > 0.001f || s.beauty_teeth_whitening > 0.001f);
  const bool gpu_beauty_smooth_on =
      gpu_beauty_on &&
      (s.beauty_skin_smoothing > 0.005f || s.beauty_blemish_softening > 0.005f ||
       s.beauty_tone_evenness > 0.005f);
  const bool gpu_reshape_on =
      use_gpu_params && s.fx_reshape_enabled && s.fx_reshape_strength > 0.001f &&
      filter->last_sample.valid &&
      (std::abs(s.fx_eye_size) > 0.001f || std::abs(s.fx_eye_left_size) > 0.001f ||
       std::abs(s.fx_eye_right_size) > 0.001f || std::abs(s.fx_eye_spacing) > 0.001f ||
       std::abs(s.fx_eye_vertical) > 0.001f || std::abs(s.fx_eye_width) > 0.001f ||
       std::abs(s.fx_eye_height) > 0.001f || std::abs(s.fx_eye_tilt) > 0.001f ||
       std::abs(s.fx_nose_size) > 0.001f || std::abs(s.fx_nose_width) > 0.001f ||
       std::abs(s.fx_nose_length) > 0.001f || std::abs(s.fx_face_width) > 0.001f ||
       std::abs(s.fx_cheek_width) > 0.001f || std::abs(s.fx_lower_face_width) > 0.001f ||
       std::abs(s.fx_jaw_width) > 0.001f || std::abs(s.fx_jaw_shape) > 0.001f ||
       std::abs(s.fx_chin_length) > 0.001f || std::abs(s.fx_chin_width) > 0.001f ||
       std::abs(s.fx_lip_size) > 0.001f || std::abs(s.fx_lip_thickness) > 0.001f ||
       std::abs(s.fx_mouth_width) > 0.001f || std::abs(s.fx_cheekbone_width) > 0.001f);

  const bool use_beauty = diag_allows_fx && (use_gpu_params ? gpu_beauty_on : bp.active);
  const bool use_beauty_smooth = diag_allows_fx && (use_gpu_params ? gpu_beauty_smooth_on : (bp.active && bp.smoothing_active));
  const bool use_reshape = diag_allows_fx && (use_gpu_params ? gpu_reshape_on : rp.active);
  const bool masks_valid = use_gpu_params ? filter->last_sample.valid : bp.masks.valid;
  const bool roi_valid = use_gpu_params ? filter->last_sample.valid : bp.masks.roi.valid;

  auto set_v4 = [](gs_eparam_t* p, float x, float y, float z, float w) {
    if (!p) return;
    struct vec4 v{x, y, z, w};
    gs_effect_set_vec4(p, &v);
  };

  // GPU1: Packed Facial Mask Atlas (R=skin, G=under-eye, B=eye-bright, A=teeth)
  gs_texture_t* mask_atlas_tex = src_tex;
  bool mask_atlas_ready = false;
  const bool need_mask_atlas =
      (use_beauty || (want_mask_preview && masks_valid)) &&
      roi_valid &&
      (s.facial_mask_backend == FacialMaskBackend::GpuAtlas) &&
      filter->mask_atlas_effect;
  if (need_mask_atlas) {
    const BeautyQuality bqual = use_gpu_params ? s.beauty_quality : bp.quality;
    const uint32_t target_dim =
        (bqual == BeautyQuality::Performance) ? 256u
        : (bqual == BeautyQuality::High)      ? 512u
                                              : 384u;
    if (filter->mask_atlas_dim != target_dim || !filter->mask_atlas_texrender ||
        !filter->mask_atlas_temp_texrender) {
      if (filter->mask_atlas_texrender) gs_texrender_destroy(filter->mask_atlas_texrender);
      if (filter->mask_atlas_temp_texrender) gs_texrender_destroy(filter->mask_atlas_temp_texrender);
      filter->mask_atlas_texrender = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
      filter->mask_atlas_temp_texrender = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
      filter->mask_atlas_dim = target_dim;
    }

    if (filter->mask_atlas_texrender && filter->mask_atlas_temp_texrender) {
      bool mesh_mask_ready = false;
      if (filter->last_sample.face_mesh.valid) {
        if (!filter->face_mesh_mask_tex || filter->face_mesh_mask_dim != target_dim) {
          if (filter->face_mesh_mask_tex) {
            gs_texture_destroy(filter->face_mesh_mask_tex);
            filter->face_mesh_mask_tex = nullptr;
          }
          filter->face_mesh_mask_tex =
              gs_texture_create(target_dim, target_dim, GS_RGBA_UNORM, 1, nullptr, GS_RENDER_TARGET);
          filter->face_mesh_mask_dim = target_dim;
        }
        if (filter->face_mesh_mask_tex) {
          ID3D11Texture2D* d3d_mesh_tex =
              static_cast<ID3D11Texture2D*>(gs_texture_get_obj(filter->face_mesh_mask_tex));
          ID3D11Texture2D* d3d_gp_tex =
              (use_gpu_params && filter->gpu_params_tex)
                  ? static_cast<ID3D11Texture2D*>(gs_texture_get_obj(filter->gpu_params_tex))
                  : nullptr;
          ID3D11Device* d3d_dev = nullptr;
          ID3D11DeviceContext* d3d_ctx = nullptr;
          if (d3d_mesh_tex) {
            d3d_mesh_tex->GetDevice(&d3d_dev);
            if (d3d_dev) d3d_dev->GetImmediateContext(&d3d_ctx);
          }
          std::string mesh_err;
          if (d3d_dev && d3d_ctx && filter->face_mesh_renderer.ensure_initialized(d3d_dev, &mesh_err)) {
            mesh_mask_ready = filter->face_mesh_renderer.render(
                d3d_ctx, d3d_mesh_tex, target_dim, filter->last_sample.face_mesh, src_w, src_h,
                d3d_gp_tex, use_gpu_params,
                static_cast<float>(bp.masks.roi.x), static_cast<float>(bp.masks.roi.y),
                static_cast<float>(bp.masks.roi.width), static_cast<float>(bp.masks.roi.height),
                s.beauty_mask_width, s.beauty_mask_top, &mesh_err);
          }
          if (!mesh_mask_ready && !filter->logged_face_mesh_error) {
            obs_log(LOG_WARNING, "FaceMeshMaskRenderer mask failed: %s",
                    mesh_err.empty() ? "unknown" : mesh_err.c_str());
            filter->logged_face_mesh_error = true;
          }
          if (d3d_ctx) d3d_ctx->Release();
          if (d3d_dev) d3d_dev->Release();
        }
      }

      if (filter->param_ma_mesh_mask_tex) {
        gs_effect_set_texture(filter->param_ma_mesh_mask_tex,
                              mesh_mask_ready ? filter->face_mesh_mask_tex : src_tex);
      }
      if (filter->param_ma_use_mesh_mask) {
        gs_effect_set_float(filter->param_ma_use_mesh_mask, mesh_mask_ready ? 1.0f : 0.0f);
      }

      const auto& bm = bp.masks;
      const bool prev_ma_srgb = gs_framebuffer_srgb_enabled();
      gs_enable_framebuffer_srgb(false);
      gs_blend_state_push();
      gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);

      if (use_gpu_params) {
        if (filter->param_ma_gpu_params) {
          gs_effect_set_texture(filter->param_ma_gpu_params, filter->gpu_params_tex);
        }
      } else {
        set_v4(filter->param_ma_b_roi_px, static_cast<float>(bm.roi.x), static_cast<float>(bm.roi.y),
               static_cast<float>(bm.roi.width), static_cast<float>(bm.roi.height));
        set_v4(filter->param_ma_b_face_cr, bm.face_center_px.x, bm.face_center_px.y, bm.face_rx, bm.face_ry);
      set_v4(filter->param_ma_b_face_uv, bm.u_axis.x, bm.u_axis.y, bm.v_axis.x, bm.v_axis.y);
      set_v4(filter->param_ma_b_ex_reye_cr, bm.right_eye.center_px.x, bm.right_eye.center_px.y,
             bm.right_eye.radius_x, bm.right_eye.radius_y);
      set_v4(filter->param_ma_b_ex_reye_ax, bm.right_eye.u_axis.x, bm.right_eye.u_axis.y,
             bm.right_eye.active ? bm.right_eye.strength : 0.0f, 0.0f);
      set_v4(filter->param_ma_b_ex_leye_cr, bm.left_eye.center_px.x, bm.left_eye.center_px.y,
             bm.left_eye.radius_x, bm.left_eye.radius_y);
      set_v4(filter->param_ma_b_ex_leye_ax, bm.left_eye.u_axis.x, bm.left_eye.u_axis.y,
             bm.left_eye.active ? bm.left_eye.strength : 0.0f, 0.0f);
      set_v4(filter->param_ma_b_ex_rbrow_cr, bm.right_brow.center_px.x, bm.right_brow.center_px.y,
             bm.right_brow.radius_x, bm.right_brow.radius_y);
      set_v4(filter->param_ma_b_ex_lbrow_cr, bm.left_brow.center_px.x, bm.left_brow.center_px.y,
             bm.left_brow.radius_x, bm.left_brow.radius_y);
      set_v4(filter->param_ma_b_ex_mouth_cr, bm.mouth.center_px.x, bm.mouth.center_px.y,
             bm.mouth.radius_x, bm.mouth.radius_y);
      set_v4(filter->param_ma_b_ex_nostr_cr, bm.nostrils.center_px.x, bm.nostrils.center_px.y,
             bm.nostrils.radius_x, bm.nostrils.radius_y);
      set_v4(filter->param_ma_b_ue_r_cr, bm.right_under_eye.center_px.x, bm.right_under_eye.center_px.y,
             bm.right_under_eye.radius_x, bm.right_under_eye.radius_y);
      set_v4(filter->param_ma_b_ue_l_cr, bm.left_under_eye.center_px.x, bm.left_under_eye.center_px.y,
             bm.left_under_eye.radius_x, bm.left_under_eye.radius_y);
      set_v4(filter->param_ma_b_eb_r_cr, bm.right_eye_bright.center_px.x, bm.right_eye_bright.center_px.y,
             bm.right_eye_bright.radius_x, bm.right_eye_bright.radius_y);
      set_v4(filter->param_ma_b_eb_l_cr, bm.left_eye_bright.center_px.x, bm.left_eye_bright.center_px.y,
             bm.left_eye_bright.radius_x, bm.left_eye_bright.radius_y);
      set_v4(filter->param_ma_b_teeth_cr, bm.teeth_region.center_px.x, bm.teeth_region.center_px.y,
             bm.teeth_region.radius_x, bm.teeth_region.radius_y);
      set_v4(filter->param_ma_b_teeth_st, bm.teeth_region.active ? bm.teeth_region.strength : 0.0f,
             0.0f, 0.0f, 0.0f);
      }

      gs_texrender_reset(filter->mask_atlas_texrender);
      if (gs_texrender_begin(filter->mask_atlas_texrender, target_dim, target_dim)) {
        struct vec4 clear_c{};
        gs_clear(GS_CLEAR_COLOR, &clear_c, 0.0f, 0);
        gs_ortho(0.0f, static_cast<float>(target_dim), 0.0f, static_cast<float>(target_dim), -100.0f, 100.0f);
        while (gs_effect_loop(filter->mask_atlas_effect,
                              use_gpu_params ? "MaskAtlasGenerateGpu" : "MaskAtlasGenerate")) {
          gs_draw_sprite(src_tex, 0, target_dim, target_dim);
        }
        gs_texrender_end(filter->mask_atlas_texrender);
      }

      gs_texture_t* raw_atlas = gs_texrender_get_texture(filter->mask_atlas_texrender);
      const float inv_dim = 1.0f / static_cast<float>(target_dim);
      if (raw_atlas) {
        gs_texrender_reset(filter->mask_atlas_temp_texrender);
        if (gs_texrender_begin(filter->mask_atlas_temp_texrender, target_dim, target_dim)) {
          struct vec4 clear_c{};
          gs_clear(GS_CLEAR_COLOR, &clear_c, 0.0f, 0);
          gs_ortho(0.0f, static_cast<float>(target_dim), 0.0f, static_cast<float>(target_dim), -100.0f, 100.0f);
          set_v4(filter->param_ma_step_uv, inv_dim, inv_dim, 0.0f, 0.0f);
          if (filter->param_ma_image) gs_effect_set_texture(filter->param_ma_image, raw_atlas);
          while (gs_effect_loop(filter->mask_atlas_effect, "MaskAtlasFeatherH")) {
            gs_draw_sprite(raw_atlas, 0, target_dim, target_dim);
          }
          gs_texrender_end(filter->mask_atlas_temp_texrender);
        }
        gs_texture_t* h_atlas = gs_texrender_get_texture(filter->mask_atlas_temp_texrender);
        if (h_atlas) {
          gs_texrender_reset(filter->mask_atlas_texrender);
          if (gs_texrender_begin(filter->mask_atlas_texrender, target_dim, target_dim)) {
            struct vec4 clear_c{};
            gs_clear(GS_CLEAR_COLOR, &clear_c, 0.0f, 0);
            gs_ortho(0.0f, static_cast<float>(target_dim), 0.0f, static_cast<float>(target_dim), -100.0f, 100.0f);
            set_v4(filter->param_ma_step_uv, inv_dim, inv_dim, 0.0f, 0.0f);
            if (filter->param_ma_image) gs_effect_set_texture(filter->param_ma_image, h_atlas);
            while (gs_effect_loop(filter->mask_atlas_effect, "MaskAtlasFeatherV")) {
              gs_draw_sprite(h_atlas, 0, target_dim, target_dim);
            }
            gs_texrender_end(filter->mask_atlas_texrender);
          }
          if (gs_texture_t* final_atlas = gs_texrender_get_texture(filter->mask_atlas_texrender)) {
            mask_atlas_tex = final_atlas;
            mask_atlas_ready = true;
          }
        }
      }

      gs_blend_state_pop();
      gs_enable_framebuffer_srgb(prev_ma_srgb);
    }
  }

  // GPU2: ROI Edge-Preserving / Guided Beauty Filtering (linear RGBA16F)
  gs_texture_t* fine_tex = src_tex;
  gs_texture_t* coarse_tex = src_tex;
  bool smoothing_ready = false;
  if (use_beauty_smooth && roi_valid && filter->beauty_effect) {
    const BeautyQuality bqual = use_gpu_params ? s.beauty_quality : bp.quality;
    const uint32_t target_dim =
        (bqual == BeautyQuality::Performance) ? 256u
        : (bqual == BeautyQuality::High)      ? 512u
                                              : 384u;
    const bool need_extra_targets = (s.beauty_filter_algorithm != BeautyFilterAlgorithm::OriginalBilateral);
    if (filter->beauty_tex_dim != target_dim || !filter->beauty_fine_texrender ||
        !filter->beauty_coarse_texrender ||
        (need_extra_targets &&
         (!filter->beauty_temp_texrender || !filter->beauty_mean_p_texrender ||
          !filter->beauty_a_texrender || !filter->beauty_b_texrender))) {
      if (filter->beauty_fine_texrender) gs_texrender_destroy(filter->beauty_fine_texrender);
      if (filter->beauty_coarse_texrender) gs_texrender_destroy(filter->beauty_coarse_texrender);
      if (filter->beauty_temp_texrender) gs_texrender_destroy(filter->beauty_temp_texrender);
      if (filter->beauty_mean_p_texrender) gs_texrender_destroy(filter->beauty_mean_p_texrender);
      if (filter->beauty_a_texrender) gs_texrender_destroy(filter->beauty_a_texrender);
      if (filter->beauty_b_texrender) gs_texrender_destroy(filter->beauty_b_texrender);
      filter->beauty_fine_texrender = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
      filter->beauty_coarse_texrender = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
      if (need_extra_targets) {
        filter->beauty_temp_texrender = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
        filter->beauty_mean_p_texrender = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
        filter->beauty_a_texrender = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
        filter->beauty_b_texrender = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
      } else {
        filter->beauty_temp_texrender = nullptr;
        filter->beauty_mean_p_texrender = nullptr;
        filter->beauty_a_texrender = nullptr;
        filter->beauty_b_texrender = nullptr;
      }
      filter->beauty_tex_dim = target_dim;
    }

    if (filter->beauty_fine_texrender && filter->beauty_coarse_texrender) {
      const float roi_u0 = use_gpu_params ? 0.0f : static_cast<float>(bp.masks.roi.x) / static_cast<float>(src_w);
      const float roi_v0 = use_gpu_params ? 0.0f : static_cast<float>(bp.masks.roi.y) / static_cast<float>(src_h);
      const float roi_du = use_gpu_params ? 1.0f : static_cast<float>(bp.masks.roi.width) / static_cast<float>(src_w);
      const float roi_dv = use_gpu_params ? 1.0f : static_cast<float>(bp.masks.roi.height) / static_cast<float>(src_h);
      const BeautyQuality bqual2 = use_gpu_params ? s.beauty_quality : bp.quality;
      const float fine_rad = (bqual2 == BeautyQuality::High) ? 3.0f : 2.5f;
      const float coarse_rad = (bqual2 == BeautyQuality::High) ? 13.0f : 10.0f;

      const bool prev_beauty_srgb = gs_framebuffer_srgb_enabled();
      gs_enable_framebuffer_srgb(false);
      gs_blend_state_push();
      gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);

      auto draw_beauty_pass = [&](gs_texrender_t* dst, uint32_t dim, const char* tech,
                                  gs_texture_t* tex, bool srgb_tex, float r_u0, float r_v0,
                                  float r_du, float r_dv, float p0, float p1, float p2, float p3,
                                  gs_texture_t* guide_tex = nullptr,
                                  gs_texture_t* ga_tex = nullptr,
                                  gs_texture_t* gb_tex = nullptr) -> gs_texture_t* {
        if (!dst || !tex) return nullptr;
        gs_texrender_reset(dst);
        if (!gs_texrender_begin(dst, dim, dim)) return nullptr;
        struct vec4 clear_c{};
        gs_clear(GS_CLEAR_COLOR, &clear_c, 0.0f, 0);
        gs_ortho(0.0f, static_cast<float>(dim), 0.0f, static_cast<float>(dim), -100.0f, 100.0f);
        if (filter->param_beauty_use_gpu_params) {
          gs_effect_set_float(filter->param_beauty_use_gpu_params, (use_gpu_params && srgb_tex) ? 1.0f : 0.0f);
        }
        if (filter->param_beauty_gpu_params) {
          gs_effect_set_texture(filter->param_beauty_gpu_params,
                                (use_gpu_params && filter->gpu_params_tex) ? filter->gpu_params_tex : src_tex);
        }
        set_v4(filter->param_beauty_src_size_inv,
               1.0f / static_cast<float>(src_w), 1.0f / static_cast<float>(src_h), 0.0f, 0.0f);
        if (filter->param_beauty_effect_mask_atlas) {
          gs_effect_set_texture(filter->param_beauty_effect_mask_atlas, mask_atlas_tex);
        }
        if (filter->param_beauty_guide_image) {
          gs_effect_set_texture(filter->param_beauty_guide_image, guide_tex ? guide_tex : src_tex);
        }
        if (filter->param_beauty_guide_a) {
          gs_effect_set_texture(filter->param_beauty_guide_a, ga_tex ? ga_tex : src_tex);
        }
        if (filter->param_beauty_guide_b) {
          gs_effect_set_texture(filter->param_beauty_guide_b, gb_tex ? gb_tex : src_tex);
        }
        if (srgb_tex) {
          gs_effect_set_texture_srgb(filter->param_beauty_image, tex);
        } else {
          gs_effect_set_texture(filter->param_beauty_image, tex);
        }
        set_v4(filter->param_beauty_roi_uv, r_u0, r_v0, r_du, r_dv);
        set_v4(filter->param_beauty_filter_params, p0, p1, p2, p3);
        while (gs_effect_loop(filter->beauty_effect, tech)) {
          gs_draw_sprite(tex, 0, dim, dim);
        }
        gs_texrender_end(dst);
        return gs_texrender_get_texture(dst);
      };

      const float inv_dim = 1.0f / static_cast<float>(target_dim);
      if (s.beauty_filter_algorithm == BeautyFilterAlgorithm::OriginalBilateral) {
        gs_texture_t* ft = draw_beauty_pass(
            filter->beauty_fine_texrender, target_dim, "BilateralROI", src_tex, true,
            roi_u0, roi_v0, roi_du, roi_dv,
            fine_rad * inv_dim, fine_rad * inv_dim, 1.0f / (2.0f * 0.12f * 0.12f), 0.0f);
        if (ft) {
          gs_texture_t* ct = draw_beauty_pass(
              filter->beauty_coarse_texrender, target_dim, "BilateralROI", ft, false,
              0.0f, 0.0f, 1.0f, 1.0f,
              coarse_rad * inv_dim, coarse_rad * inv_dim, 1.0f / (2.0f * 0.22f * 0.22f), 0.0f);
          if (ct) {
            fine_tex = ft;
            coarse_tex = ct;
            smoothing_ready = true;
          }
        }
      } else if (s.beauty_filter_algorithm == BeautyFilterAlgorithm::EnhancedBilateral &&
                 filter->beauty_temp_texrender) {
        const float use_ma = mask_atlas_ready ? 1.0f : 0.0f;
        const float fine_step = (fine_rad * 0.5f) * inv_dim;
        const float coarse_step = (coarse_rad * 0.5f) * inv_dim;
        gs_texture_t* fh = draw_beauty_pass(
            filter->beauty_temp_texrender, target_dim, "EnhancedBilateralH", src_tex, true,
            roi_u0, roi_v0, roi_du, roi_dv,
            fine_step, fine_step, 1.0f / (2.0f * 0.12f * 0.12f), use_ma);
        gs_texture_t* ft = fh ? draw_beauty_pass(
            filter->beauty_fine_texrender, target_dim, "EnhancedBilateralV", fh, false,
            0.0f, 0.0f, 1.0f, 1.0f,
            fine_step, fine_step, 1.0f / (2.0f * 0.12f * 0.12f), use_ma) : nullptr;
        if (ft) {
          gs_texture_t* ch = draw_beauty_pass(
              filter->beauty_temp_texrender, target_dim, "EnhancedBilateralH", ft, false,
              0.0f, 0.0f, 1.0f, 1.0f,
              coarse_step, coarse_step, 1.0f / (2.0f * 0.22f * 0.22f), use_ma);
          gs_texture_t* ct = ch ? draw_beauty_pass(
              filter->beauty_coarse_texrender, target_dim, "EnhancedBilateralV", ch, false,
              0.0f, 0.0f, 1.0f, 1.0f,
              coarse_step, coarse_step, 1.0f / (2.0f * 0.22f * 0.22f), use_ma) : nullptr;
          if (ct) {
            fine_tex = ft;
            coarse_tex = ct;
            smoothing_ready = true;
          }
        }
      } else if (filter->beauty_temp_texrender && filter->beauty_mean_p_texrender &&
                 filter->beauty_a_texrender && filter->beauty_b_texrender) {
        const bool fast = (s.beauty_filter_algorithm == BeautyFilterAlgorithm::FastGuidedFilter);
        const uint32_t gdim = fast ? std::max(64u, target_dim / 2u) : target_dim;
        const float g_inv = 1.0f / static_cast<float>(gdim);

        auto run_guided_stage = [&](gs_texrender_t* out_dst, float eps, float step_scale) -> gs_texture_t* {
          const float bstep = step_scale * g_inv;
          // 1. mean_p = Box(SampleP(src))
          gs_texture_t* p_raw = draw_beauty_pass(
              filter->beauty_temp_texrender, gdim, "GuidedSampleP", src_tex, true,
              roi_u0, roi_v0, roi_du, roi_dv, 0.0f, 0.0f, 0.0f, 0.0f);
          gs_texture_t* p_h = p_raw ? draw_beauty_pass(
              filter->beauty_a_texrender, gdim, "GuidedBoxH", p_raw, false,
              0.0f, 0.0f, 1.0f, 1.0f, bstep, bstep, 0.0f, 0.0f) : nullptr;
          gs_texture_t* mean_p = p_h ? draw_beauty_pass(
              filter->beauty_mean_p_texrender, gdim, "GuidedBoxV", p_h, false,
              0.0f, 0.0f, 1.0f, 1.0f, bstep, bstep, 0.0f, 0.0f) : nullptr;

          // 2. corr_ip = Box(SampleIP(src))
          gs_texture_t* ip_raw = mean_p ? draw_beauty_pass(
              filter->beauty_temp_texrender, gdim, "GuidedSampleIP", src_tex, true,
              roi_u0, roi_v0, roi_du, roi_dv, 0.0f, 0.0f, 0.0f, 0.0f) : nullptr;
          gs_texture_t* ip_h = ip_raw ? draw_beauty_pass(
              filter->beauty_a_texrender, gdim, "GuidedBoxH", ip_raw, false,
              0.0f, 0.0f, 1.0f, 1.0f, bstep, bstep, 0.0f, 0.0f) : nullptr;
          gs_texture_t* corr_ip = ip_h ? draw_beauty_pass(
              filter->beauty_b_texrender, gdim, "GuidedBoxV", ip_h, false,
              0.0f, 0.0f, 1.0f, 1.0f, bstep, bstep, 0.0f, 0.0f) : nullptr;
          if (!mean_p || !corr_ip) return nullptr;

          // 3. coeff_a(mean_p, corr_ip), coeff_b(mean_p, coeff_a)
          gs_texture_t* a_raw = draw_beauty_pass(
              filter->beauty_temp_texrender, gdim, "GuidedCoeffA", mean_p, false,
              0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, eps, 0.0f, corr_ip);
          if (!a_raw) return nullptr;
          gs_texture_t* b_raw = draw_beauty_pass(
              filter->beauty_b_texrender, gdim, "GuidedCoeffB", mean_p, false,
              0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, a_raw);
          if (!b_raw) return nullptr;

          // 4. mean_a = Box(a_raw), mean_b = Box(b_raw)
          gs_texture_t* a_h = draw_beauty_pass(
              filter->beauty_a_texrender, gdim, "GuidedBoxH", a_raw, false,
              0.0f, 0.0f, 1.0f, 1.0f, bstep, bstep, 0.0f, 0.0f);
          gs_texture_t* mean_a = a_h ? draw_beauty_pass(
              filter->beauty_mean_p_texrender, gdim, "GuidedBoxV", a_h, false,
              0.0f, 0.0f, 1.0f, 1.0f, bstep, bstep, 0.0f, 0.0f) : nullptr;
          gs_texture_t* b_h = mean_a ? draw_beauty_pass(
              filter->beauty_temp_texrender, gdim, "GuidedBoxH", b_raw, false,
              0.0f, 0.0f, 1.0f, 1.0f, bstep, bstep, 0.0f, 0.0f) : nullptr;
          gs_texture_t* mean_b = b_h ? draw_beauty_pass(
              filter->beauty_b_texrender, gdim, "GuidedBoxV", b_h, false,
              0.0f, 0.0f, 1.0f, 1.0f, bstep, bstep, 0.0f, 0.0f) : nullptr;
          if (!mean_a || !mean_b) return nullptr;

          // 5. Apply at full ROI target_dim
          return draw_beauty_pass(
              out_dst, target_dim, "GuidedApply", src_tex, true,
              roi_u0, roi_v0, roi_du, roi_dv, 0.0f, 0.0f, 0.0f, 0.0f,
              nullptr, mean_a, mean_b);
        };

        gs_texture_t* ft = run_guided_stage(filter->beauty_fine_texrender, 0.015f, fast ? 1.0f : 1.3f);
        gs_texture_t* ct = ft ? run_guided_stage(filter->beauty_coarse_texrender, 0.055f, fast ? 2.5f : 3.5f) : nullptr;
        if (ft && ct) {
          fine_tex = ft;
          coarse_tex = ct;
          smoothing_ready = true;
        }
      }

      gs_blend_state_pop();
      gs_enable_framebuffer_srgb(prev_beauty_srgb);
    }
  }

  // GPU3: Optional GPU Displacement Map (RG16F ROI)
  const int active_warp_groups = use_gpu_params ? 5 :
      ((rp.eyes_active ? 1 : 0) + (rp.nose_active ? 1 : 0) +
       (rp.face_width_active ? 1 : 0) + (rp.mouth_active ? 1 : 0) +
       (rp.chin_active ? 1 : 0));
  const bool want_disp_map =
      use_reshape && filter->displacement_effect &&
      ((s.deformation_backend == DeformationBackend::GpuDisplacementMap) ||
       (s.deformation_backend == DeformationBackend::Auto &&
        (out_w * out_h >= 2560u * 1440u || active_warp_groups >= 3)));
  gs_texture_t* disp_map_tex = src_tex;
  bool disp_map_ready = false;
  float disp_roi_x = 0.0f;
  float disp_roi_y = 0.0f;
  float disp_roi_w = static_cast<float>(src_w);
  float disp_roi_h = static_cast<float>(src_h);
  if (want_disp_map) {
    if (bp.masks.roi.valid) {
      disp_roi_x = static_cast<float>(bp.masks.roi.x);
      disp_roi_y = static_cast<float>(bp.masks.roi.y);
      disp_roi_w = static_cast<float>(bp.masks.roi.width);
      disp_roi_h = static_cast<float>(bp.masks.roi.height);
    } else if (filter->last_sample.valid && filter->last_sample.box_px.width > 1.0f) {
      const auto& bx = filter->last_sample.box_px;
      const float pad_x = bx.width * 0.45f;
      const float pad_y = bx.height * 0.45f;
      const float x0 = std::max(0.0f, bx.x - pad_x);
      const float y0 = std::max(0.0f, bx.y - pad_y);
      const float x1 = std::min(static_cast<float>(src_w), bx.x + bx.width + pad_x);
      const float y1 = std::min(static_cast<float>(src_h), bx.y + bx.height + pad_y);
      disp_roi_x = x0;
      disp_roi_y = y0;
      disp_roi_w = std::max(1.0f, x1 - x0);
      disp_roi_h = std::max(1.0f, y1 - y0);
    }

    if (!filter->displacement_texrender) {
      filter->displacement_texrender = gs_texrender_create(GS_RG16F, GS_ZS_NONE);
    }
    if (filter->displacement_texrender) {
      constexpr uint32_t kDispDim = 256u;
      const bool prev_disp_srgb = gs_framebuffer_srgb_enabled();
      gs_enable_framebuffer_srgb(false);
      gs_blend_state_push();
      gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);

      if (use_gpu_params) {
        if (filter->param_disp_gpu_params) {
          gs_effect_set_texture(filter->param_disp_gpu_params, filter->gpu_params_tex);
        }
      } else {
        set_v4(filter->param_disp_roi_px, disp_roi_x, disp_roi_y, disp_roi_w, disp_roi_h);
      set_v4(filter->param_disp_fx_flags, rp.eyes_active ? 1.0f : 0.0f,
             rp.nose_active ? 1.0f : 0.0f, rp.face_width_active ? 1.0f : 0.0f,
             rp.mouth_active ? 1.0f : 0.0f);
      set_v4(filter->param_disp_fx_flags2, rp.chin_active ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f);
      set_v4(filter->param_disp_fx_eye_r_cr, rp.right_eye.center_px.x, rp.right_eye.center_px.y,
             rp.right_eye.radius_x, rp.right_eye.radius_y);
      set_v4(filter->param_disp_fx_eye_r_ax, rp.right_eye.u_axis.x, rp.right_eye.u_axis.y,
             rp.right_eye.active ? rp.right_eye.log_gain_x : 0.0f,
             rp.right_eye.active ? rp.right_eye.log_gain_y : 0.0f);
      set_v4(filter->param_disp_fx_eye_r_st, rp.right_eye.inv_shift_px.x, rp.right_eye.inv_shift_px.y,
             rp.right_eye.tilt_rad, 0.0f);
      set_v4(filter->param_disp_fx_eye_l_cr, rp.left_eye.center_px.x, rp.left_eye.center_px.y,
             rp.left_eye.radius_x, rp.left_eye.radius_y);
      set_v4(filter->param_disp_fx_eye_l_ax, rp.left_eye.u_axis.x, rp.left_eye.u_axis.y,
             rp.left_eye.active ? rp.left_eye.log_gain_x : 0.0f,
             rp.left_eye.active ? rp.left_eye.log_gain_y : 0.0f);
      set_v4(filter->param_disp_fx_eye_l_st, rp.left_eye.inv_shift_px.x, rp.left_eye.inv_shift_px.y,
             rp.left_eye.tilt_rad, 0.0f);
      set_v4(filter->param_disp_fx_nose_cr, rp.nose.center_px.x, rp.nose.center_px.y,
             rp.nose.radius_x, rp.nose.radius_y);
      set_v4(filter->param_disp_fx_nose_ax, rp.nose.u_axis.x, rp.nose.u_axis.y,
             rp.nose.active ? rp.nose.log_gain_x : 0.0f,
             rp.nose.active ? rp.nose.log_gain_y : 0.0f);
      set_v4(filter->param_disp_fx_nose_v, rp.nose.v_axis.x, rp.nose.v_axis.y, 0.0f, 0.0f);
      set_v4(filter->param_disp_fx_mouth_cr, rp.mouth.center_px.x, rp.mouth.center_px.y,
             rp.mouth.radius_x, rp.mouth.radius_y);
      set_v4(filter->param_disp_fx_mouth_ax, rp.mouth.u_axis.x, rp.mouth.u_axis.y,
             rp.mouth.active ? rp.mouth.log_gain_x : 0.0f,
             rp.mouth.active ? rp.mouth.log_gain_y : 0.0f);
      set_v4(filter->param_disp_fx_chin_cr, rp.chin.center_px.x, rp.chin.center_px.y,
             rp.chin.radius_x, rp.chin.radius_y);
      set_v4(filter->param_disp_fx_chin_ax, rp.chin.u_axis.x, rp.chin.u_axis.y,
             rp.chin.active ? rp.chin.log_gain_x : 0.0f, 0.0f);
      set_v4(filter->param_disp_fx_chin_sv, rp.chin.inv_shift_px.x, rp.chin.inv_shift_px.y,
             rp.chin.v_axis.x, rp.chin.v_axis.y);
      const auto& cz = rp.contour_zones;
      set_v4(filter->param_disp_fx_c0_cr, cz[0].center_px.x, cz[0].center_px.y, cz[0].radius_x, cz[0].radius_y);
      set_v4(filter->param_disp_fx_c0_du, cz[0].active ? cz[0].inv_disp_px.x : 0.0f,
             cz[0].active ? cz[0].inv_disp_px.y : 0.0f, cz[0].u_axis.x, cz[0].u_axis.y);
      set_v4(filter->param_disp_fx_c1_cr, cz[1].center_px.x, cz[1].center_px.y, cz[1].radius_x, cz[1].radius_y);
      set_v4(filter->param_disp_fx_c1_du, cz[1].active ? cz[1].inv_disp_px.x : 0.0f,
             cz[1].active ? cz[1].inv_disp_px.y : 0.0f, cz[1].u_axis.x, cz[1].u_axis.y);
      set_v4(filter->param_disp_fx_c2_cr, cz[2].center_px.x, cz[2].center_px.y, cz[2].radius_x, cz[2].radius_y);
      set_v4(filter->param_disp_fx_c2_du, cz[2].active ? cz[2].inv_disp_px.x : 0.0f,
             cz[2].active ? cz[2].inv_disp_px.y : 0.0f, cz[2].u_axis.x, cz[2].u_axis.y);
      set_v4(filter->param_disp_fx_c3_cr, cz[3].center_px.x, cz[3].center_px.y, cz[3].radius_x, cz[3].radius_y);
      set_v4(filter->param_disp_fx_c3_du, cz[3].active ? cz[3].inv_disp_px.x : 0.0f,
             cz[3].active ? cz[3].inv_disp_px.y : 0.0f, cz[3].u_axis.x, cz[3].u_axis.y);
      set_v4(filter->param_disp_fx_contour_v, cz[0].v_axis.x, cz[0].v_axis.y, 0.0f, 0.0f);
      }

      gs_texrender_reset(filter->displacement_texrender);
      if (gs_texrender_begin(filter->displacement_texrender, kDispDim, kDispDim)) {
        struct vec4 clear_c{};
        gs_clear(GS_CLEAR_COLOR, &clear_c, 0.0f, 0);
        gs_ortho(0.0f, static_cast<float>(kDispDim), 0.0f, static_cast<float>(kDispDim), -100.0f, 100.0f);
        while (gs_effect_loop(filter->displacement_effect,
                              use_gpu_params ? "GenerateDisplacementGpu" : "GenerateDisplacement")) {
          gs_draw_sprite(src_tex, 0, kDispDim, kDispDim);
        }
        gs_texrender_end(filter->displacement_texrender);
      }
      if (gs_texture_t* dt = gs_texrender_get_texture(filter->displacement_texrender)) {
        disp_map_tex = dt;
        disp_map_ready = true;
      }

      gs_blend_state_pop();
      gs_enable_framebuffer_srgb(prev_disp_srgb);
    }
  }

  if (filter->param_use_gpu_params) {
    gs_effect_set_float(filter->param_use_gpu_params, use_gpu_params ? 1.0f : 0.0f);
  }
  if (filter->param_gpu_params) {
    gs_effect_set_texture(filter->param_gpu_params,
                          (use_gpu_params && filter->gpu_params_tex) ? filter->gpu_params_tex : src_tex);
  }
  if (filter->param_beauty_fine_image) gs_effect_set_texture(filter->param_beauty_fine_image, fine_tex);
  if (filter->param_beauty_coarse_image) gs_effect_set_texture(filter->param_beauty_coarse_image, coarse_tex);
  if (filter->param_beauty_mask_atlas) gs_effect_set_texture(filter->param_beauty_mask_atlas, mask_atlas_tex);
  if (filter->param_use_disp_map) gs_effect_set_float(filter->param_use_disp_map, disp_map_ready ? 1.0f : 0.0f);
  if (filter->param_use_mask_atlas) gs_effect_set_float(filter->param_use_mask_atlas, mask_atlas_ready ? 1.0f : 0.0f);
  if (filter->param_use_beauty_smoothing) gs_effect_set_float(filter->param_use_beauty_smoothing, smoothing_ready ? 1.0f : 0.0f);
  if (filter->param_fx_disp_map) gs_effect_set_texture(filter->param_fx_disp_map, disp_map_tex);
  set_v4(filter->param_fx_disp_roi_px, disp_roi_x, disp_roi_y, disp_roi_w, disp_roi_h);

  const char* tech_name = use_gpu_params ? "DrawGpu" : "Draw";
  if (want_mask_preview && masks_valid) {
    tech_name = use_gpu_params ? "DrawBeautyMaskPreviewGpu" : "DrawBeautyMaskPreview";
  } else if (use_beauty) {
    tech_name = use_gpu_params ? "DrawReshapeBeautyGpu" : "DrawReshapeBeauty";
  } else if (use_reshape) {
    tech_name = use_gpu_params ? "DrawReshapeGpu" : "DrawReshape";
  }

  if (!use_gpu_params && (use_reshape || use_beauty || (want_mask_preview && masks_valid))) {
    set_v4(filter->param_fx_flags, rp.eyes_active ? 1.0f : 0.0f,
           rp.nose_active ? 1.0f : 0.0f, rp.face_width_active ? 1.0f : 0.0f,
           rp.mouth_active ? 1.0f : 0.0f);
    set_v4(filter->param_fx_flags2, rp.chin_active ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f);

    set_v4(filter->param_fx_eye_r_cr, rp.right_eye.center_px.x, rp.right_eye.center_px.y,
           rp.right_eye.radius_x, rp.right_eye.radius_y);
    set_v4(filter->param_fx_eye_r_ax, rp.right_eye.u_axis.x, rp.right_eye.u_axis.y,
           rp.right_eye.active ? rp.right_eye.log_gain_x : 0.0f,
           rp.right_eye.active ? rp.right_eye.log_gain_y : 0.0f);
    set_v4(filter->param_fx_eye_r_st, rp.right_eye.inv_shift_px.x, rp.right_eye.inv_shift_px.y,
           rp.right_eye.tilt_rad, 0.0f);

    set_v4(filter->param_fx_eye_l_cr, rp.left_eye.center_px.x, rp.left_eye.center_px.y,
           rp.left_eye.radius_x, rp.left_eye.radius_y);
    set_v4(filter->param_fx_eye_l_ax, rp.left_eye.u_axis.x, rp.left_eye.u_axis.y,
           rp.left_eye.active ? rp.left_eye.log_gain_x : 0.0f,
           rp.left_eye.active ? rp.left_eye.log_gain_y : 0.0f);
    set_v4(filter->param_fx_eye_l_st, rp.left_eye.inv_shift_px.x, rp.left_eye.inv_shift_px.y,
           rp.left_eye.tilt_rad, 0.0f);

    set_v4(filter->param_fx_nose_cr, rp.nose.center_px.x, rp.nose.center_px.y,
           rp.nose.radius_x, rp.nose.radius_y);
    set_v4(filter->param_fx_nose_ax, rp.nose.u_axis.x, rp.nose.u_axis.y,
           rp.nose.active ? rp.nose.log_gain_x : 0.0f,
           rp.nose.active ? rp.nose.log_gain_y : 0.0f);
    set_v4(filter->param_fx_nose_v, rp.nose.v_axis.x, rp.nose.v_axis.y, 0.0f, 0.0f);

    set_v4(filter->param_fx_mouth_cr, rp.mouth.center_px.x, rp.mouth.center_px.y,
           rp.mouth.radius_x, rp.mouth.radius_y);
    set_v4(filter->param_fx_mouth_ax, rp.mouth.u_axis.x, rp.mouth.u_axis.y,
           rp.mouth.active ? rp.mouth.log_gain_x : 0.0f,
           rp.mouth.active ? rp.mouth.log_gain_y : 0.0f);

    set_v4(filter->param_fx_chin_cr, rp.chin.center_px.x, rp.chin.center_px.y,
           rp.chin.radius_x, rp.chin.radius_y);
    set_v4(filter->param_fx_chin_ax, rp.chin.u_axis.x, rp.chin.u_axis.y,
           rp.chin.active ? rp.chin.log_gain_x : 0.0f, 0.0f);
    set_v4(filter->param_fx_chin_sv, rp.chin.inv_shift_px.x, rp.chin.inv_shift_px.y,
           rp.chin.v_axis.x, rp.chin.v_axis.y);

    const auto& cz = rp.contour_zones;
    set_v4(filter->param_fx_c0_cr, cz[0].center_px.x, cz[0].center_px.y, cz[0].radius_x, cz[0].radius_y);
    set_v4(filter->param_fx_c0_du, cz[0].active ? cz[0].inv_disp_px.x : 0.0f,
           cz[0].active ? cz[0].inv_disp_px.y : 0.0f, cz[0].u_axis.x, cz[0].u_axis.y);
    set_v4(filter->param_fx_c1_cr, cz[1].center_px.x, cz[1].center_px.y, cz[1].radius_x, cz[1].radius_y);
    set_v4(filter->param_fx_c1_du, cz[1].active ? cz[1].inv_disp_px.x : 0.0f,
           cz[1].active ? cz[1].inv_disp_px.y : 0.0f, cz[1].u_axis.x, cz[1].u_axis.y);
    set_v4(filter->param_fx_c2_cr, cz[2].center_px.x, cz[2].center_px.y, cz[2].radius_x, cz[2].radius_y);
    set_v4(filter->param_fx_c2_du, cz[2].active ? cz[2].inv_disp_px.x : 0.0f,
           cz[2].active ? cz[2].inv_disp_px.y : 0.0f, cz[2].u_axis.x, cz[2].u_axis.y);
    set_v4(filter->param_fx_c3_cr, cz[3].center_px.x, cz[3].center_px.y, cz[3].radius_x, cz[3].radius_y);
    set_v4(filter->param_fx_c3_du, cz[3].active ? cz[3].inv_disp_px.x : 0.0f,
           cz[3].active ? cz[3].inv_disp_px.y : 0.0f, cz[3].u_axis.x, cz[3].u_axis.y);
    set_v4(filter->param_fx_contour_v, cz[0].v_axis.x, cz[0].v_axis.y, 0.0f, 0.0f);
  }

  if (use_beauty || (want_mask_preview && masks_valid)) {
    const auto& bm = bp.masks;
    if (filter->param_beauty_fine_image) gs_effect_set_texture(filter->param_beauty_fine_image, fine_tex);
    if (filter->param_beauty_coarse_image) gs_effect_set_texture(filter->param_beauty_coarse_image, coarse_tex);
    if (filter->param_beauty_mask_atlas) gs_effect_set_texture(filter->param_beauty_mask_atlas, mask_atlas_tex);
    if (!use_gpu_params) {
    set_v4(filter->param_b_flags, smoothing_ready ? 1.0f : 0.0f,
           bp.color_active ? 1.0f : 0.0f, bp.retouch_active ? 1.0f : 0.0f,
           mask_atlas_ready ? 1.0f : 0.0f);
    set_v4(filter->param_b_roi_px, static_cast<float>(bm.roi.x), static_cast<float>(bm.roi.y),
           static_cast<float>(bm.roi.width), static_cast<float>(bm.roi.height));
    set_v4(filter->param_b_face_cr, bm.face_center_px.x, bm.face_center_px.y, bm.face_rx, bm.face_ry);
    set_v4(filter->param_b_face_uv, bm.u_axis.x, bm.u_axis.y, bm.v_axis.x, bm.v_axis.y);
    set_v4(filter->param_b_tex_p, bp.skin_smoothing, bp.detail_preservation,
           bp.blemish_softening, bp.tone_evenness);
    set_v4(filter->param_b_col_p, bp.skin_brightness, bp.skin_warmth,
           bp.skin_saturation, bp.shine_reduction);
    set_v4(filter->param_b_ret_p, bp.under_eye, bp.eye_brightening, bp.teeth_whitening, 0.0f);
    set_v4(filter->param_b_ex_reye_cr, bm.right_eye.center_px.x, bm.right_eye.center_px.y,
           bm.right_eye.radius_x, bm.right_eye.radius_y);
    set_v4(filter->param_b_ex_reye_ax, bm.right_eye.u_axis.x, bm.right_eye.u_axis.y,
           bm.right_eye.active ? bm.right_eye.strength : 0.0f, 0.0f);
    set_v4(filter->param_b_ex_leye_cr, bm.left_eye.center_px.x, bm.left_eye.center_px.y,
           bm.left_eye.radius_x, bm.left_eye.radius_y);
    set_v4(filter->param_b_ex_leye_ax, bm.left_eye.u_axis.x, bm.left_eye.u_axis.y,
           bm.left_eye.active ? bm.left_eye.strength : 0.0f, 0.0f);
    set_v4(filter->param_b_ex_rbrow_cr, bm.right_brow.center_px.x, bm.right_brow.center_px.y,
           bm.right_brow.radius_x, bm.right_brow.radius_y);
    set_v4(filter->param_b_ex_lbrow_cr, bm.left_brow.center_px.x, bm.left_brow.center_px.y,
           bm.left_brow.radius_x, bm.left_brow.radius_y);
    set_v4(filter->param_b_ex_mouth_cr, bm.mouth.center_px.x, bm.mouth.center_px.y,
           bm.mouth.radius_x, bm.mouth.radius_y);
    set_v4(filter->param_b_ex_nostr_cr, bm.nostrils.center_px.x, bm.nostrils.center_px.y,
           bm.nostrils.radius_x, bm.nostrils.radius_y);
    set_v4(filter->param_b_ue_r_cr, bm.right_under_eye.center_px.x, bm.right_under_eye.center_px.y,
           bm.right_under_eye.radius_x, bm.right_under_eye.radius_y);
    set_v4(filter->param_b_ue_l_cr, bm.left_under_eye.center_px.x, bm.left_under_eye.center_px.y,
           bm.left_under_eye.radius_x, bm.left_under_eye.radius_y);
    set_v4(filter->param_b_eb_r_cr, bm.right_eye_bright.center_px.x, bm.right_eye_bright.center_px.y,
           bm.right_eye_bright.radius_x, bm.right_eye_bright.radius_y);
    set_v4(filter->param_b_eb_l_cr, bm.left_eye_bright.center_px.x, bm.left_eye_bright.center_px.y,
           bm.left_eye_bright.radius_x, bm.left_eye_bright.radius_y);
    set_v4(filter->param_b_teeth_cr, bm.teeth_region.center_px.x, bm.teeth_region.center_px.y,
           bm.teeth_region.radius_x, bm.teeth_region.radius_y);
    set_v4(filter->param_b_teeth_st, bm.teeth_region.active ? bm.teeth_region.strength : 0.0f,
           0.0f, 0.0f, 0.0f);
    }
  }

  gs_blend_state_push();
  gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
  while (gs_effect_loop(filter->stabilize_effect, tech_name)) {
    gs_draw_sprite(src_tex, 0, out_w, out_h);
  }
  gs_blend_state_pop();

  if (s.diagnostic_mode == DiagnosticMode::FaceMeshOverlay && filter->last_sample.face_mesh.valid) {
    if (!filter->face_mesh_wireframe_tex || filter->face_mesh_wireframe_w != src_w ||
        filter->face_mesh_wireframe_h != src_h) {
      if (filter->face_mesh_wireframe_tex) {
        gs_texture_destroy(filter->face_mesh_wireframe_tex);
        filter->face_mesh_wireframe_tex = nullptr;
      }
      filter->face_mesh_wireframe_tex =
          gs_texture_create(src_w, src_h, GS_RGBA_UNORM, 1, nullptr, GS_RENDER_TARGET);
      filter->face_mesh_wireframe_w = src_w;
      filter->face_mesh_wireframe_h = src_h;
    }
    if (filter->face_mesh_wireframe_tex) {
      ID3D11Texture2D* d3d_wf_tex =
          static_cast<ID3D11Texture2D*>(gs_texture_get_obj(filter->face_mesh_wireframe_tex));
      ID3D11Device* d3d_dev = nullptr;
      ID3D11DeviceContext* d3d_ctx = nullptr;
      if (d3d_wf_tex) {
        d3d_wf_tex->GetDevice(&d3d_dev);
        if (d3d_dev) d3d_dev->GetImmediateContext(&d3d_ctx);
      }
      bool wf_ok = false;
      std::string wf_err;
      if (d3d_dev && d3d_ctx && filter->face_mesh_renderer.ensure_initialized(d3d_dev, &wf_err)) {
        wf_ok = filter->face_mesh_renderer.render_wireframe(
            d3d_ctx, d3d_wf_tex, src_w, src_h, filter->last_sample.face_mesh, src_w, src_h,
            s.beauty_mask_width, s.beauty_mask_top, &wf_err);
      }
      if (!wf_ok && !filter->logged_face_mesh_error) {
        obs_log(LOG_WARNING, "FaceMeshMaskRenderer wireframe failed: %s",
                wf_err.empty() ? "unknown" : wf_err.c_str());
        filter->logged_face_mesh_error = true;
      }
      if (d3d_ctx) d3d_ctx->Release();
      if (d3d_dev) d3d_dev->Release();

      if (wf_ok) {
        gs_effect_set_texture(filter->param_image, filter->face_mesh_wireframe_tex);
        gs_effect_set_vec2(filter->param_source_size, &v_src_size);
        gs_effect_set_vec2(filter->param_output_size, &v_out_size);
        gs_effect_set_vec2(filter->param_inv_row0, &v_inv_row0);
        gs_effect_set_vec2(filter->param_inv_row1, &v_inv_row1);
        gs_effect_set_vec2(filter->param_inv_offset, &v_inv_offset);
        gs_effect_set_float(filter->param_border_alpha, 0.0f);
        gs_effect_set_float(filter->param_multiplier, multiplier);
        if (filter->param_gpu_params) {
          gs_effect_set_texture(filter->param_gpu_params,
                                (use_gpu_params && filter->gpu_params_tex) ? filter->gpu_params_tex : src_tex);
        }
        gs_blend_state_push();
        gs_blend_function(GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA);
        while (gs_effect_loop(filter->stabilize_effect, use_gpu_params ? "DrawGpu" : "Draw")) {
          gs_draw_sprite(filter->face_mesh_wireframe_tex, 0, out_w, out_h);
        }
        gs_blend_state_pop();
      }
    }
  }

  gs_enable_framebuffer_srgb(prev_srgb);

  draw_debug_overlay(filter, s, xform, out_w, out_h);
}

} // namespace

obs_source_info create_face_lock_filter_info() {
  obs_source_info info{};
  info.id = "obs_face_lock_filter";
  info.type = OBS_SOURCE_TYPE_FILTER;
  info.output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_SRGB;
  info.get_name = filter_get_name;
  info.create = filter_create;
  info.destroy = filter_destroy;
  info.get_defaults = filter_get_defaults;
  info.get_properties = filter_get_properties;
  info.update = filter_update;
  info.video_tick = filter_video_tick;
  info.video_render = filter_video_render;
  info.get_width = filter_get_width;
  info.get_height = filter_get_height;
  info.video_get_color_space = filter_get_color_space;
  return info;
}

} // namespace face_lock
