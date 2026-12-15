#pragma once

#include "tracking/types.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace face_lock {

struct FilterSettings {
  int schema_version = 1;
  bool enabled = true;
  TrackingMode tracking_mode = TrackingMode::HardLock;
  std::string processing_mode = "same_frame";
  TrackingAnchor tracking_anchor = TrackingAnchor::WeightedLandmarks;

  bool lock_position = true;
  bool lock_scale = true;
  bool lock_rotation = true;

  float target_x = 0.5f;
  float target_y = 0.5f;
  float zoom = 1.0f;
  bool mirror_horizontal = false;
  EdgeHandling edge_handling = EdgeHandling::Transparent;

  float smoothing = 0.0f;
  float deadzone = 0.0f;
  float adaptive_min_cutoff_hz = 2.0f;
  float adaptive_beta = 5.0f;
  int smooth_response_ms = 200;

  StabilizationPreset stabilization_preset = StabilizationPreset::HardLock;
  SmoothingAlgorithm smoothing_algorithm = SmoothingAlgorithm::None;
  bool adaptive_smoothing = false;
  bool responsive_motion_boost = false;
  float position_smoothing = 0.0f;
  float position_responsiveness = 1.0f;
  float motion_responsiveness = 1.0f;
  float derivative_cutoff_hz = 1.0f;

  ScaleReference scale_reference = ScaleReference::CaptureCurrent;
  float target_face_height = 0.30f;
  float scale_min_correction = 0.5f;
  float scale_max_correction = 3.0f;
  float scale_smoothing = 0.0f;

  RotationReference rotation_reference = RotationReference::Upright;
  float rotation_strength = 1.0f;
  float rotation_max_degrees = 45.0f;
  float rotation_smoothing = 0.0f;

  bool multi_person = false;
  int max_tracked_people = 4;
  TargetSelection target_selection = TargetSelection::ActiveSpeaker;
  int speaker_confirmation_ms = 300;
  int minimum_target_hold_ms = 1000;
  int silence_hold_ms = 2000;
  bool retain_last_speaker = true;
  bool switch_on_overlapping_speech = false;
  SwitchTransition switch_transition = SwitchTransition::Instant;
  int transition_duration_ms = 300;
  std::vector<std::string> audio_sources;
  int asd_fps = 30;
  int asd_sample_rate = 16000;
  std::string asd_fallback = "retain_target";

  int detection_resolution = 640;
  int detection_interval = 1;
  int landmark_count = 126;
  StabilizationGeometry stabilization_geometry = StabilizationGeometry::ExtendedRigid;
  bool temporal_optimization = false;

  // Processing Backends (GPU0 - GPU4)
  GeometryBackend geometry_backend = GeometryBackend::GpuCompute;
  bool geometry_auto_fallback = true;
  FacialMaskBackend facial_mask_backend = FacialMaskBackend::GpuAtlas;
  DeformationBackend deformation_backend = DeformationBackend::Auto;
  BeautyFilterAlgorithm beauty_filter_algorithm = BeautyFilterAlgorithm::EnhancedBilateral;

  // Facial Reshaping (FX1 - FX4, all neutral/disabled by default)
  bool fx_reshape_enabled = false;
  ReshapingPreset fx_reshape_preset = ReshapingPreset::Neutral;
  float fx_reshape_strength = 1.0f;
  float fx_eye_size = 0.0f;
  bool fx_eye_independent = false;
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

  // Beauty & Retouching (FX5, all disabled/neutral by default)
  bool beauty_enabled = false;
  BeautyPreset beauty_preset = BeautyPreset::Neutral;
  BeautyQuality beauty_quality = BeautyQuality::Balanced;
  float beauty_master_strength = 1.0f;
  float beauty_skin_smoothing = 0.0f;
  float beauty_detail_preservation = 1.0f;
  float beauty_blemish_softening = 0.0f;
  float beauty_skin_brightness = 0.0f;
  float beauty_skin_warmth = 0.0f;
  float beauty_skin_saturation = 0.0f;
  float beauty_tone_evenness = 0.0f;
  float beauty_under_eye = 0.0f;
  float beauty_shine_reduction = 0.0f;
  float beauty_eye_brightening = 0.0f;
  float beauty_teeth_whitening = 0.0f;
  float beauty_mask_width = 0.0f;
  float beauty_mask_top = 0.0f;

  int lost_face_hold_ms = 500;
  LostFaceAction lost_face_action = LostFaceAction::ReturnToBaseline;
  int lost_face_return_ms = 300;

  OutputResolutionPreset output_resolution = OutputResolutionPreset::Source;
  int output_width = 1920;
  int output_height = 1080;

  bool debug_overlay = false;
  bool performance_logging = false;
  bool diagnostic_csv_export = false;
  DiagnosticMode diagnostic_mode = DiagnosticMode::FullStabilization;
  std::string maxine_root;
};

void sanitize_settings(FilterSettings& s);

// Nonlinear slider [0..1] -> cutoff frequency (Hz); 0.0 returns 0.0 (bypass)
float position_smoothing_to_min_cutoff_hz(float pct);
float scale_smoothing_to_min_cutoff_hz(float pct);
float rotation_smoothing_to_min_cutoff_hz(float pct);

// Unit-specific One Euro beta mappings from responsiveness [0..1]
float responsiveness_to_position_beta(float responsiveness);
float responsiveness_to_scale_beta(float responsiveness);
float responsiveness_to_rotation_beta(float responsiveness);

std::pair<uint32_t, uint32_t> resolve_output_dimensions(const FilterSettings& s,
                                                        uint32_t source_width,
                                                        uint32_t source_height);

// String <-> Enum helpers for serialization & migration
const char* to_string(EdgeHandling v);
const char* to_string(TrackingMode v);
const char* to_string(TrackingAnchor v);
const char* to_string(ScaleReference v);
const char* to_string(RotationReference v);
const char* to_string(TargetSelection v);
const char* to_string(LostFaceAction v);
const char* to_string(SwitchTransition v);
const char* to_string(OutputResolutionPreset v);
const char* to_string(DiagnosticMode v);
const char* to_string(SmoothingAlgorithm v);
const char* to_string(StabilizationPreset v);
const char* to_string(StabilizationGeometry v);
const char* to_string(ReshapingPreset v);
const char* to_string(BeautyPreset v);
const char* to_string(BeautyQuality v);
const char* to_string(GeometryBackend v);
const char* to_string(FacialMaskBackend v);
const char* to_string(DeformationBackend v);
const char* to_string(BeautyFilterAlgorithm v);

EdgeHandling parse_edge_handling(std::string_view str);
TrackingMode parse_tracking_mode(std::string_view str);
TrackingAnchor parse_tracking_anchor(std::string_view str);
ScaleReference parse_scale_reference(std::string_view str);
RotationReference parse_rotation_reference(std::string_view str);
TargetSelection parse_target_selection(std::string_view str);
LostFaceAction parse_lost_face_action(std::string_view str);
SwitchTransition parse_switch_transition(std::string_view str);
OutputResolutionPreset parse_output_resolution(std::string_view str);
DiagnosticMode parse_diagnostic_mode(std::string_view str);
SmoothingAlgorithm parse_smoothing_algorithm(std::string_view str);
StabilizationPreset parse_stabilization_preset(std::string_view str);
StabilizationGeometry parse_stabilization_geometry(std::string_view str);
ReshapingPreset parse_reshaping_preset(std::string_view str);
BeautyPreset parse_beauty_preset(std::string_view str);
BeautyQuality parse_beauty_quality(std::string_view str);
GeometryBackend parse_geometry_backend(std::string_view str);
FacialMaskBackend parse_facial_mask_backend(std::string_view str);
DeformationBackend parse_deformation_backend(std::string_view str);
BeautyFilterAlgorithm parse_beauty_filter_algorithm(std::string_view str);

// Maps legacy setting key names (e.g. "lock_face_size" -> "lock_scale")
std::string_view normalize_legacy_setting_key(std::string_view key);

} // namespace face_lock
