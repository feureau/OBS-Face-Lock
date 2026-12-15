#include "filter/settings.hpp"

#include <algorithm>
#include <cmath>

namespace face_lock {
namespace {

float sanitize_float(float val, float fallback, float min_v, float max_v) {
  if (!std::isfinite(val)) {
    return fallback;
  }
  return std::clamp(val, min_v, max_v);
}

int sanitize_int(int val, int min_v, int max_v) {
  return std::clamp(val, min_v, max_v);
}

} // namespace

void sanitize_settings(FilterSettings& s) {
  s.schema_version = 1;
  s.processing_mode = "same_frame";

  s.target_x = sanitize_float(s.target_x, 0.5f, 0.0f, 1.0f);
  s.target_y = sanitize_float(s.target_y, 0.5f, 0.0f, 1.0f);
  s.zoom = sanitize_float(s.zoom, 1.0f, 1.0f, 4.0f);

  s.smoothing = sanitize_float(s.smoothing, 0.0f, 0.0f, 1.0f);
  s.deadzone = sanitize_float(s.deadzone, 0.0f, 0.0f, 0.25f);
  s.adaptive_min_cutoff_hz = sanitize_float(s.adaptive_min_cutoff_hz, 2.0f, 0.1f, 30.0f);
  s.adaptive_beta = sanitize_float(s.adaptive_beta, 5.0f, 0.0f, 50.0f);
  s.smooth_response_ms = sanitize_int(s.smooth_response_ms, 20, 5000);
  s.position_smoothing = sanitize_float(s.position_smoothing, 0.0f, 0.0f, 1.0f);
  s.motion_responsiveness = sanitize_float(s.motion_responsiveness, 1.0f, 0.0f, 1.0f);
  s.derivative_cutoff_hz = sanitize_float(s.derivative_cutoff_hz, 1.0f, 0.1f, 30.0f);

  s.target_face_height = sanitize_float(s.target_face_height, 0.30f, 0.05f, 0.90f);
  s.scale_min_correction = sanitize_float(s.scale_min_correction, 0.5f, 0.1f, 1.0f);
  s.scale_max_correction = sanitize_float(s.scale_max_correction, 3.0f, 1.0f, 10.0f);
  if (s.scale_min_correction > s.scale_max_correction) {
    s.scale_min_correction = 0.5f;
    s.scale_max_correction = 3.0f;
  }
  s.scale_smoothing = sanitize_float(s.scale_smoothing, 0.0f, 0.0f, 1.0f);

  s.rotation_strength = sanitize_float(s.rotation_strength, 1.0f, 0.0f, 1.0f);
  s.rotation_max_degrees = sanitize_float(s.rotation_max_degrees, 45.0f, 0.0f, 180.0f);
  s.rotation_smoothing = sanitize_float(s.rotation_smoothing, 0.0f, 0.0f, 1.0f);

  s.fx_reshape_strength = sanitize_float(s.fx_reshape_strength, 1.0f, 0.0f, 1.0f);
  s.fx_eye_size = sanitize_float(s.fx_eye_size, 0.0f, -1.0f, 1.0f);
  s.fx_eye_left_size = sanitize_float(s.fx_eye_left_size, 0.0f, -1.0f, 1.0f);
  s.fx_eye_right_size = sanitize_float(s.fx_eye_right_size, 0.0f, -1.0f, 1.0f);
  s.fx_eye_spacing = sanitize_float(s.fx_eye_spacing, 0.0f, -1.0f, 1.0f);
  s.fx_eye_vertical = sanitize_float(s.fx_eye_vertical, 0.0f, -1.0f, 1.0f);
  s.fx_eye_width = sanitize_float(s.fx_eye_width, 0.0f, -1.0f, 1.0f);
  s.fx_eye_height = sanitize_float(s.fx_eye_height, 0.0f, -1.0f, 1.0f);
  s.fx_eye_tilt = sanitize_float(s.fx_eye_tilt, 0.0f, -1.0f, 1.0f);
  s.fx_nose_size = sanitize_float(s.fx_nose_size, 0.0f, -1.0f, 1.0f);
  s.fx_nose_width = sanitize_float(s.fx_nose_width, 0.0f, -1.0f, 1.0f);
  s.fx_nose_length = sanitize_float(s.fx_nose_length, 0.0f, -1.0f, 1.0f);
  s.fx_face_width = sanitize_float(s.fx_face_width, 0.0f, -1.0f, 1.0f);
  s.fx_cheek_width = sanitize_float(s.fx_cheek_width, 0.0f, -1.0f, 1.0f);
  s.fx_lower_face_width = sanitize_float(s.fx_lower_face_width, 0.0f, -1.0f, 1.0f);
  s.fx_jaw_width = sanitize_float(s.fx_jaw_width, 0.0f, -1.0f, 1.0f);
  s.fx_jaw_shape = sanitize_float(s.fx_jaw_shape, 0.0f, -1.0f, 1.0f);
  s.fx_chin_length = sanitize_float(s.fx_chin_length, 0.0f, -1.0f, 1.0f);
  s.fx_chin_width = sanitize_float(s.fx_chin_width, 0.0f, -1.0f, 1.0f);
  s.fx_lip_size = sanitize_float(s.fx_lip_size, 0.0f, -1.0f, 1.0f);
  s.fx_lip_thickness = sanitize_float(s.fx_lip_thickness, 0.0f, -1.0f, 1.0f);
  s.fx_mouth_width = sanitize_float(s.fx_mouth_width, 0.0f, -1.0f, 1.0f);
  s.fx_cheekbone_width = sanitize_float(s.fx_cheekbone_width, 0.0f, -1.0f, 1.0f);

  s.beauty_master_strength = sanitize_float(s.beauty_master_strength, 1.0f, 0.0f, 1.0f);
  s.beauty_skin_smoothing = sanitize_float(s.beauty_skin_smoothing, 0.0f, 0.0f, 1.0f);
  s.beauty_detail_preservation = sanitize_float(s.beauty_detail_preservation, 1.0f, 0.0f, 1.0f);
  s.beauty_blemish_softening = sanitize_float(s.beauty_blemish_softening, 0.0f, 0.0f, 1.0f);
  s.beauty_skin_brightness = sanitize_float(s.beauty_skin_brightness, 0.0f, -1.0f, 1.0f);
  s.beauty_skin_warmth = sanitize_float(s.beauty_skin_warmth, 0.0f, -1.0f, 1.0f);
  s.beauty_skin_saturation = sanitize_float(s.beauty_skin_saturation, 0.0f, -1.0f, 1.0f);
  s.beauty_tone_evenness = sanitize_float(s.beauty_tone_evenness, 0.0f, 0.0f, 1.0f);
  s.beauty_under_eye = sanitize_float(s.beauty_under_eye, 0.0f, 0.0f, 1.0f);
  s.beauty_shine_reduction = sanitize_float(s.beauty_shine_reduction, 0.0f, 0.0f, 1.0f);
  s.beauty_eye_brightening = sanitize_float(s.beauty_eye_brightening, 0.0f, 0.0f, 1.0f);
  s.beauty_teeth_whitening = sanitize_float(s.beauty_teeth_whitening, 0.0f, 0.0f, 1.0f);
  s.beauty_mask_width = sanitize_float(s.beauty_mask_width, 0.0f, -0.50f, 0.50f);
  s.beauty_mask_top = sanitize_float(s.beauty_mask_top, 0.0f, -0.50f, 0.50f);

  s.max_tracked_people = sanitize_int(s.max_tracked_people, 2, 8);
  s.speaker_confirmation_ms = sanitize_int(s.speaker_confirmation_ms, 50, 5000);
  s.minimum_target_hold_ms = sanitize_int(s.minimum_target_hold_ms, 0, 10000);
  s.silence_hold_ms = sanitize_int(s.silence_hold_ms, 0, 30000);
  s.transition_duration_ms = sanitize_int(s.transition_duration_ms, 50, 5000);

  s.asd_fps = sanitize_int(s.asd_fps, 10, 60);
  if (s.asd_sample_rate != 16000 && s.asd_sample_rate != 44100 && s.asd_sample_rate != 48000) {
    s.asd_sample_rate = 16000;
  }

  if (s.detection_resolution != 320 && s.detection_resolution != 640 &&
      s.detection_resolution != 960 && s.detection_resolution != 1280 &&
      s.detection_resolution != 0) {
    s.detection_resolution = 640;
  }
  s.detection_interval = sanitize_int(s.detection_interval, 1, 30);
  if (s.landmark_count != 68 && s.landmark_count != 126) {
    s.landmark_count = FilterSettings{}.landmark_count;
  }

  s.lost_face_hold_ms = sanitize_int(s.lost_face_hold_ms, 0, 10000);
  s.lost_face_return_ms = sanitize_int(s.lost_face_return_ms, 0, 5000);

  s.output_width = sanitize_int(s.output_width, 16, 16384);
  s.output_height = sanitize_int(s.output_height, 16, 16384);
}

std::pair<uint32_t, uint32_t> resolve_output_dimensions(const FilterSettings& s,
                                                        uint32_t source_width,
                                                        uint32_t source_height) {
  switch (s.output_resolution) {
    case OutputResolutionPreset::P1080:
      return {1920u, 1080u};
    case OutputResolutionPreset::P1440:
      return {2560u, 1440u};
    case OutputResolutionPreset::P2160:
      return {3840u, 2160u};
    case OutputResolutionPreset::Vertical1080:
      return {1080u, 1920u};
    case OutputResolutionPreset::Custom:
      return {static_cast<uint32_t>(std::clamp(s.output_width, 16, 16384)),
              static_cast<uint32_t>(std::clamp(s.output_height, 16, 16384))};
    case OutputResolutionPreset::Source:
    default:
      return {source_width, source_height};
  }
}

const char* to_string(EdgeHandling v) {
  switch (v) {
    case EdgeHandling::Transparent: return "transparent";
    case EdgeHandling::Black: return "black";
    case EdgeHandling::Clamp: return "clamp";
  }
  return "transparent";
}

const char* to_string(TrackingMode v) {
  switch (v) {
    case TrackingMode::HardLock: return "hard_lock";
    case TrackingMode::AdaptiveLock: return "adaptive_lock";
    case TrackingMode::SmoothFollow: return "smooth_follow";
  }
  return "hard_lock";
}

const char* to_string(TrackingAnchor v) {
  switch (v) {
    case TrackingAnchor::WeightedLandmarks: return "weighted_landmarks";
    case TrackingAnchor::NoseBridge: return "nose_bridge";
    case TrackingAnchor::EyeMidpoint: return "eye_midpoint";
    case TrackingAnchor::BoundingBoxCenter: return "bounding_box_center";
  }
  return "weighted_landmarks";
}

const char* to_string(ScaleReference v) {
  switch (v) {
    case ScaleReference::CaptureCurrent: return "capture_current";
    case ScaleReference::CustomFaceSize: return "custom_face_size";
  }
  return "capture_current";
}

const char* to_string(RotationReference v) {
  switch (v) {
    case RotationReference::Upright: return "upright";
    case RotationReference::CaptureCurrent: return "capture_current";
  }
  return "upright";
}

const char* to_string(TargetSelection v) {
  switch (v) {
    case TargetSelection::ActiveSpeaker: return "active_speaker";
    case TargetSelection::Manual: return "manual";
    case TargetSelection::LargestFace: return "largest_face";
    case TargetSelection::ClosestToCenter: return "closest_to_center";
    case TargetSelection::Leftmost: return "leftmost";
    case TargetSelection::Rightmost: return "rightmost";
  }
  return "active_speaker";
}

const char* to_string(LostFaceAction v) {
  switch (v) {
    case LostFaceAction::ReturnToBaseline: return "return_to_baseline";
    case LostFaceAction::HoldForever: return "hold_forever";
  }
  return "return_to_baseline";
}

const char* to_string(SwitchTransition v) {
  switch (v) {
    case SwitchTransition::Instant: return "instant";
    case SwitchTransition::Smooth: return "smooth";
  }
  return "instant";
}

const char* to_string(OutputResolutionPreset v) {
  switch (v) {
    case OutputResolutionPreset::Source: return "source";
    case OutputResolutionPreset::P1080: return "1080p";
    case OutputResolutionPreset::P1440: return "1440p";
    case OutputResolutionPreset::P2160: return "2160p";
    case OutputResolutionPreset::Vertical1080: return "vertical_1080";
    case OutputResolutionPreset::Custom: return "custom";
  }
  return "source";
}

const char* to_string(DiagnosticMode v) {
  switch (v) {
    case DiagnosticMode::FullStabilization: return "full_stabilization";
    case DiagnosticMode::NativePassthrough: return "native_passthrough";
    case DiagnosticMode::CapturedTexturePassthrough: return "captured_passthrough";
    case DiagnosticMode::DownscaledInputPreview: return "downscaled_preview";
    case DiagnosticMode::ForcedTranslation200Px: return "forced_translation_200px";
    case DiagnosticMode::LandmarkOverlay: return "landmark_overlay";
    case DiagnosticMode::AnchorOverlay: return "anchor_overlay";
    case DiagnosticMode::BeautyMaskPreview: return "beauty_mask_preview";
    case DiagnosticMode::FaceMeshOverlay: return "face_mesh_overlay";
  }
  return "full_stabilization";
}

const char* to_string(SmoothingAlgorithm v) {
  switch (v) {
    case SmoothingAlgorithm::None: return "none";
    case SmoothingAlgorithm::LowPass: return "low_pass";
    case SmoothingAlgorithm::OneEuro: return "one_euro";
    case SmoothingAlgorithm::FixedDiagnostic01Hz: return "fixed_01hz";
  }
  return "none";
}

const char* to_string(StabilizationPreset v) {
  switch (v) {
    case StabilizationPreset::HardLock: return "hard_lock";
    case StabilizationPreset::ResponsiveLock: return "responsive_lock";
    case StabilizationPreset::BalancedLock: return "balanced_lock";
    case StabilizationPreset::StableLock: return "stable_lock";
    case StabilizationPreset::SmoothFollow: return "smooth_follow";
    case StabilizationPreset::Custom: return "custom";
  }
  return "hard_lock";
}

const char* to_string(StabilizationGeometry v) {
  switch (v) {
    case StabilizationGeometry::Rigid10: return "rigid_10";
    case StabilizationGeometry::ExtendedRigid: return "extended_rigid";
    case StabilizationGeometry::AdaptiveFullFace: return "adaptive_full_face";
    case StabilizationGeometry::FullFaceExperimental: return "full_face_experimental";
  }
  return "extended_rigid";
}

const char* to_string(ReshapingPreset v) {
  switch (v) {
    case ReshapingPreset::Neutral: return "neutral";
    case ReshapingPreset::Natural: return "natural";
    case ReshapingPreset::Subtle: return "subtle";
    case ReshapingPreset::Enhanced: return "enhanced";
    case ReshapingPreset::Cartoon: return "cartoon";
    case ReshapingPreset::Custom: return "custom";
  }
  return "neutral";
}

const char* to_string(BeautyPreset v) {
  switch (v) {
    case BeautyPreset::Neutral: return "neutral";
    case BeautyPreset::Natural: return "natural";
    case BeautyPreset::Studio: return "studio";
    case BeautyPreset::Glamour: return "glamour";
    case BeautyPreset::SoftFocus: return "soft_focus";
    case BeautyPreset::Custom: return "custom";
  }
  return "neutral";
}

const char* to_string(BeautyQuality v) {
  switch (v) {
    case BeautyQuality::Performance: return "performance";
    case BeautyQuality::Balanced: return "balanced";
    case BeautyQuality::High: return "high";
  }
  return "balanced";
}

float position_smoothing_to_min_cutoff_hz(float pct) {
  const float p = std::clamp(pct, 0.0f, 1.0f);
  if (p <= 0.0f) return 0.0f;
  // 6.0 Hz near 0% -> 2.65 Hz at 20% -> 1.17 Hz at 40% -> 0.10 Hz at 100%
  return 6.0f * std::pow(0.10f / 6.0f, p);
}

float scale_smoothing_to_min_cutoff_hz(float pct) {
  const float p = std::clamp(pct, 0.0f, 1.0f);
  if (p <= 0.0f) return 0.0f;
  // 5.0 Hz near 0% -> 0.34 Hz at 65% -> 0.15 Hz at 85% -> 0.08 Hz at 100%
  return 5.0f * std::pow(0.08f / 5.0f, p);
}

float rotation_smoothing_to_min_cutoff_hz(float pct) {
  const float p = std::clamp(pct, 0.0f, 1.0f);
  if (p <= 0.0f) return 0.0f;
  // 5.0 Hz near 0% -> 0.42 Hz at 60% -> 0.15 Hz at 85% -> 0.08 Hz at 100%
  return 5.0f * std::pow(0.08f / 5.0f, p);
}

float responsiveness_to_position_beta(float responsiveness) {
  const float r = std::clamp(responsiveness, 0.0f, 1.0f);
  return 1.5f * r * r;
}

float responsiveness_to_scale_beta(float responsiveness) {
  const float r = std::clamp(responsiveness, 0.0f, 1.0f);
  return 0.5f * r * r;
}

float responsiveness_to_rotation_beta(float responsiveness) {
  const float r = std::clamp(responsiveness, 0.0f, 1.0f);
  return 0.5f * r * r;
}

EdgeHandling parse_edge_handling(std::string_view str) {
  if (str == "black") return EdgeHandling::Black;
  if (str == "clamp") return EdgeHandling::Clamp;
  return EdgeHandling::Transparent;
}

TrackingMode parse_tracking_mode(std::string_view str) {
  if (str == "adaptive_lock") return TrackingMode::AdaptiveLock;
  if (str == "smooth_follow") return TrackingMode::SmoothFollow;
  return TrackingMode::HardLock;
}

TrackingAnchor parse_tracking_anchor(std::string_view str) {
  if (str == "nose_bridge") return TrackingAnchor::NoseBridge;
  if (str == "eye_midpoint") return TrackingAnchor::EyeMidpoint;
  if (str == "bounding_box_center") return TrackingAnchor::BoundingBoxCenter;
  return TrackingAnchor::WeightedLandmarks;
}

ScaleReference parse_scale_reference(std::string_view str) {
  if (str == "custom_face_size") return ScaleReference::CustomFaceSize;
  return ScaleReference::CaptureCurrent;
}

RotationReference parse_rotation_reference(std::string_view str) {
  if (str == "capture_current") return RotationReference::CaptureCurrent;
  return RotationReference::Upright;
}

TargetSelection parse_target_selection(std::string_view str) {
  if (str == "manual") return TargetSelection::Manual;
  if (str == "largest_face") return TargetSelection::LargestFace;
  if (str == "closest_to_center") return TargetSelection::ClosestToCenter;
  if (str == "leftmost") return TargetSelection::Leftmost;
  if (str == "rightmost") return TargetSelection::Rightmost;
  return TargetSelection::ActiveSpeaker;
}

LostFaceAction parse_lost_face_action(std::string_view str) {
  if (str == "hold_forever") return LostFaceAction::HoldForever;
  return LostFaceAction::ReturnToBaseline;
}

SwitchTransition parse_switch_transition(std::string_view str) {
  if (str == "smooth") return SwitchTransition::Smooth;
  return SwitchTransition::Instant;
}

OutputResolutionPreset parse_output_resolution(std::string_view str) {
  if (str == "1080p") return OutputResolutionPreset::P1080;
  if (str == "1440p") return OutputResolutionPreset::P1440;
  if (str == "2160p") return OutputResolutionPreset::P2160;
  if (str == "vertical_1080") return OutputResolutionPreset::Vertical1080;
  if (str == "custom") return OutputResolutionPreset::Custom;
  return OutputResolutionPreset::Source;
}

DiagnosticMode parse_diagnostic_mode(std::string_view str) {
  if (str == "native_passthrough") return DiagnosticMode::NativePassthrough;
  if (str == "captured_passthrough") return DiagnosticMode::CapturedTexturePassthrough;
  if (str == "downscaled_preview") return DiagnosticMode::DownscaledInputPreview;
  if (str == "forced_translation_200px") return DiagnosticMode::ForcedTranslation200Px;
  if (str == "landmark_overlay") return DiagnosticMode::LandmarkOverlay;
  if (str == "anchor_overlay") return DiagnosticMode::AnchorOverlay;
  if (str == "beauty_mask_preview") return DiagnosticMode::BeautyMaskPreview;
  if (str == "face_mesh_overlay") return DiagnosticMode::FaceMeshOverlay;
  return DiagnosticMode::FullStabilization;
}

SmoothingAlgorithm parse_smoothing_algorithm(std::string_view str) {
  if (str == "low_pass") return SmoothingAlgorithm::LowPass;
  if (str == "one_euro") return SmoothingAlgorithm::OneEuro;
  if (str == "fixed_01hz") return SmoothingAlgorithm::FixedDiagnostic01Hz;
  return SmoothingAlgorithm::None;
}

StabilizationPreset parse_stabilization_preset(std::string_view str) {
  if (str == "responsive_lock") return StabilizationPreset::ResponsiveLock;
  if (str == "balanced_lock") return StabilizationPreset::BalancedLock;
  if (str == "stable_lock") return StabilizationPreset::StableLock;
  if (str == "smooth_follow") return StabilizationPreset::SmoothFollow;
  if (str == "custom") return StabilizationPreset::Custom;
  return StabilizationPreset::HardLock;
}

StabilizationGeometry parse_stabilization_geometry(std::string_view str) {
  if (str == "rigid_10") return StabilizationGeometry::Rigid10;
  if (str == "extended_rigid") return StabilizationGeometry::ExtendedRigid;
  if (str == "adaptive_full_face") return StabilizationGeometry::AdaptiveFullFace;
  if (str == "full_face_experimental") return StabilizationGeometry::FullFaceExperimental;
  return FilterSettings{}.stabilization_geometry;
}

ReshapingPreset parse_reshaping_preset(std::string_view str) {
  if (str == "natural") return ReshapingPreset::Natural;
  if (str == "subtle") return ReshapingPreset::Subtle;
  if (str == "enhanced") return ReshapingPreset::Enhanced;
  if (str == "cartoon") return ReshapingPreset::Cartoon;
  if (str == "custom") return ReshapingPreset::Custom;
  return ReshapingPreset::Neutral;
}

BeautyPreset parse_beauty_preset(std::string_view str) {
  if (str == "natural") return BeautyPreset::Natural;
  if (str == "studio") return BeautyPreset::Studio;
  if (str == "glamour") return BeautyPreset::Glamour;
  if (str == "soft_focus") return BeautyPreset::SoftFocus;
  if (str == "custom") return BeautyPreset::Custom;
  return BeautyPreset::Neutral;
}

BeautyQuality parse_beauty_quality(std::string_view str) {
  if (str == "performance") return BeautyQuality::Performance;
  if (str == "high") return BeautyQuality::High;
  return BeautyQuality::Balanced;
}

const char* to_string(GeometryBackend v) {
  switch (v) {
    case GeometryBackend::GpuCompute: return "gpu_compute";
    case GeometryBackend::CpuCompatibility: return "cpu";
  }
  return "gpu_compute";
}

const char* to_string(FacialMaskBackend v) {
  switch (v) {
    case FacialMaskBackend::GpuAtlas: return "gpu_atlas";
    case FacialMaskBackend::AnalyticalGpu: return "analytical";
  }
  return "gpu_atlas";
}

const char* to_string(DeformationBackend v) {
  switch (v) {
    case DeformationBackend::Auto: return "auto";
    case DeformationBackend::AnalyticalGpu: return "analytical";
    case DeformationBackend::GpuDisplacementMap: return "displacement_map";
  }
  return "auto";
}

const char* to_string(BeautyFilterAlgorithm v) {
  switch (v) {
    case BeautyFilterAlgorithm::OriginalBilateral: return "original_bilateral";
    case BeautyFilterAlgorithm::EnhancedBilateral: return "enhanced_bilateral";
    case BeautyFilterAlgorithm::GuidedFilter: return "guided_filter";
    case BeautyFilterAlgorithm::FastGuidedFilter: return "fast_guided_filter";
  }
  return "enhanced_bilateral";
}

GeometryBackend parse_geometry_backend(std::string_view str) {
  if (str == "cpu" || str == "cpu_compatibility") return GeometryBackend::CpuCompatibility;
  return GeometryBackend::GpuCompute;
}

FacialMaskBackend parse_facial_mask_backend(std::string_view str) {
  if (str == "analytical" || str == "analytical_gpu") return FacialMaskBackend::AnalyticalGpu;
  return FacialMaskBackend::GpuAtlas;
}

DeformationBackend parse_deformation_backend(std::string_view str) {
  if (str == "analytical" || str == "analytical_gpu") return DeformationBackend::AnalyticalGpu;
  if (str == "displacement_map" || str == "gpu_displacement_map") return DeformationBackend::GpuDisplacementMap;
  return DeformationBackend::Auto;
}

BeautyFilterAlgorithm parse_beauty_filter_algorithm(std::string_view str) {
  if (str == "original_bilateral") return BeautyFilterAlgorithm::OriginalBilateral;
  if (str == "guided_filter") return BeautyFilterAlgorithm::GuidedFilter;
  if (str == "fast_guided_filter") return BeautyFilterAlgorithm::FastGuidedFilter;
  return BeautyFilterAlgorithm::EnhancedBilateral;
}

std::string_view normalize_legacy_setting_key(std::string_view key) {
  if (key == "lock_face_size") return "lock_scale";
  if (key == "stabilize_rotation") return "lock_rotation";
  return key;
}

} // namespace face_lock
