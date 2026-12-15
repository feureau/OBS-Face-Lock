#include "filter/settings-registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace face_lock {
namespace {

constexpr std::array<SettingDescriptor, 98> kSettingsRegistry = {{
    // 1. Backend Status (1) — machine-specific SDK path excluded from portable presets
    {"maxine_root", "reset_property_maxine_root", SettingValueType::String, SettingGroup::Backend, SettingSubgroup::None, PresetDomain::None, false, false},

    // 2. Stabilization (25)
    {"enabled", "reset_property_enabled", SettingValueType::Bool, SettingGroup::Stabilization, SettingSubgroup::None, PresetDomain::None, false},
    {"lock_position", "reset_property_lock_position", SettingValueType::Bool, SettingGroup::Stabilization, SettingSubgroup::PositionLock, PresetDomain::None, false},
    {"lock_scale", "reset_property_lock_scale", SettingValueType::Bool, SettingGroup::Stabilization, SettingSubgroup::ScaleLock, PresetDomain::None, false},
    {"lock_rotation", "reset_property_lock_rotation", SettingValueType::Bool, SettingGroup::Stabilization, SettingSubgroup::RotationLock, PresetDomain::None, false},
    {"stabilization_preset", "reset_property_stabilization_preset", SettingValueType::String, SettingGroup::Stabilization, SettingSubgroup::None, PresetDomain::Stabilization, true},
    {"smoothing_algorithm", "reset_property_smoothing_algorithm", SettingValueType::String, SettingGroup::Stabilization, SettingSubgroup::None, PresetDomain::Stabilization, false},
    {"adaptive_smoothing", "reset_property_adaptive_smoothing", SettingValueType::Bool, SettingGroup::Stabilization, SettingSubgroup::None, PresetDomain::Stabilization, false},
    {"responsive_motion_boost", "reset_property_responsive_motion_boost", SettingValueType::Bool, SettingGroup::Stabilization, SettingSubgroup::None, PresetDomain::Stabilization, false},
    {"position_smoothing", "reset_property_position_smoothing", SettingValueType::FloatPct, SettingGroup::Stabilization, SettingSubgroup::PositionLock, PresetDomain::Stabilization, false},
    {"scale_smoothing", "reset_property_scale_smoothing", SettingValueType::FloatPct, SettingGroup::Stabilization, SettingSubgroup::ScaleLock, PresetDomain::Stabilization, false},
    {"rotation_smoothing", "reset_property_rotation_smoothing", SettingValueType::FloatPct, SettingGroup::Stabilization, SettingSubgroup::RotationLock, PresetDomain::Stabilization, false},
    {"motion_responsiveness", "reset_property_motion_responsiveness", SettingValueType::FloatPct, SettingGroup::Stabilization, SettingSubgroup::None, PresetDomain::Stabilization, false},
    {"derivative_cutoff_hz", "reset_property_derivative_cutoff_hz", SettingValueType::FloatRaw, SettingGroup::Stabilization, SettingSubgroup::None, PresetDomain::Stabilization, false},
    {"tracking_mode", "reset_property_tracking_mode", SettingValueType::String, SettingGroup::Stabilization, SettingSubgroup::None, PresetDomain::Stabilization, false},
    {"adaptive_min_cutoff_hz", "reset_property_adaptive_min_cutoff_hz", SettingValueType::FloatRaw, SettingGroup::Stabilization, SettingSubgroup::PositionLock, PresetDomain::None, false},
    {"adaptive_beta", "reset_property_adaptive_beta", SettingValueType::FloatRaw, SettingGroup::Stabilization, SettingSubgroup::PositionLock, PresetDomain::None, false},
    {"smooth_response_ms", "reset_property_smooth_response_ms", SettingValueType::Int, SettingGroup::Stabilization, SettingSubgroup::PositionLock, PresetDomain::None, false},
    {"deadzone", "reset_property_deadzone", SettingValueType::FloatRaw, SettingGroup::Stabilization, SettingSubgroup::PositionLock, PresetDomain::None, false},
    {"scale_reference", "reset_property_scale_reference", SettingValueType::String, SettingGroup::Stabilization, SettingSubgroup::ScaleLock, PresetDomain::None, false},
    {"target_face_height", "reset_property_target_face_height", SettingValueType::FloatPct, SettingGroup::Stabilization, SettingSubgroup::ScaleLock, PresetDomain::None, false},
    {"scale_min_correction", "reset_property_scale_min_correction", SettingValueType::FloatRaw, SettingGroup::Stabilization, SettingSubgroup::ScaleLock, PresetDomain::None, false},
    {"scale_max_correction", "reset_property_scale_max_correction", SettingValueType::FloatRaw, SettingGroup::Stabilization, SettingSubgroup::ScaleLock, PresetDomain::None, false},
    {"rotation_reference", "reset_property_rotation_reference", SettingValueType::String, SettingGroup::Stabilization, SettingSubgroup::RotationLock, PresetDomain::None, false},
    {"rotation_strength", "reset_property_rotation_strength", SettingValueType::FloatPct, SettingGroup::Stabilization, SettingSubgroup::RotationLock, PresetDomain::None, false},
    {"rotation_max_degrees", "reset_property_rotation_max_degrees", SettingValueType::FloatRaw, SettingGroup::Stabilization, SettingSubgroup::RotationLock, PresetDomain::None, false},

    // 3. Framing & Output (8)
    {"zoom", "reset_property_zoom", SettingValueType::FloatRaw, SettingGroup::Framing, SettingSubgroup::None, PresetDomain::None, false},
    {"target_x", "reset_property_target_x", SettingValueType::FloatPct, SettingGroup::Framing, SettingSubgroup::None, PresetDomain::None, false},
    {"target_y", "reset_property_target_y", SettingValueType::FloatPct, SettingGroup::Framing, SettingSubgroup::None, PresetDomain::None, false},
    {"mirror_horizontal", "reset_property_mirror_horizontal", SettingValueType::Bool, SettingGroup::Framing, SettingSubgroup::None, PresetDomain::None, false},
    {"edge_handling", "reset_property_edge_handling", SettingValueType::String, SettingGroup::Framing, SettingSubgroup::None, PresetDomain::None, false},
    {"output_resolution", "reset_property_output_resolution", SettingValueType::String, SettingGroup::Framing, SettingSubgroup::None, PresetDomain::None, false},
    {"output_width", "reset_property_output_width", SettingValueType::Int, SettingGroup::Framing, SettingSubgroup::None, PresetDomain::None, false},
    {"output_height", "reset_property_output_height", SettingValueType::Int, SettingGroup::Framing, SettingSubgroup::None, PresetDomain::None, false},

    // 4. Facial Reshaping (26)
    {"fx_reshape_enabled", "reset_property_fx_reshape_enabled", SettingValueType::Bool, SettingGroup::FacialReshaping, SettingSubgroup::None, PresetDomain::None, false},
    {"fx_reshape_preset", "reset_property_fx_reshape_preset", SettingValueType::String, SettingGroup::FacialReshaping, SettingSubgroup::None, PresetDomain::Reshaping, true},
    {"fx_reshape_strength", "reset_property_fx_reshape_strength", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::None, PresetDomain::None, false},
    {"fx_eye_size", "reset_property_fx_eye_size", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxEyes, PresetDomain::Reshaping, false},
    {"fx_eye_independent", "reset_property_fx_eye_independent", SettingValueType::Bool, SettingGroup::FacialReshaping, SettingSubgroup::FxEyes, PresetDomain::None, false},
    {"fx_eye_left_size", "reset_property_fx_eye_left_size", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxEyes, PresetDomain::Reshaping, false},
    {"fx_eye_right_size", "reset_property_fx_eye_right_size", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxEyes, PresetDomain::Reshaping, false},
    {"fx_eye_spacing", "reset_property_fx_eye_spacing", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxEyes, PresetDomain::Reshaping, false},
    {"fx_eye_vertical", "reset_property_fx_eye_vertical", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxEyes, PresetDomain::Reshaping, false},
    {"fx_eye_width", "reset_property_fx_eye_width", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxEyes, PresetDomain::Reshaping, false},
    {"fx_eye_height", "reset_property_fx_eye_height", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxEyes, PresetDomain::Reshaping, false},
    {"fx_eye_tilt", "reset_property_fx_eye_tilt", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxEyes, PresetDomain::Reshaping, false},
    {"fx_nose_size", "reset_property_fx_nose_size", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxNose, PresetDomain::Reshaping, false},
    {"fx_nose_width", "reset_property_fx_nose_width", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxNose, PresetDomain::Reshaping, false},
    {"fx_nose_length", "reset_property_fx_nose_length", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxNose, PresetDomain::Reshaping, false},
    {"fx_face_width", "reset_property_fx_face_width", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxFaceShape, PresetDomain::Reshaping, false},
    {"fx_cheek_width", "reset_property_fx_cheek_width", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxFaceShape, PresetDomain::Reshaping, false},
    {"fx_cheekbone_width", "reset_property_fx_cheekbone_width", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxFaceShape, PresetDomain::Reshaping, false},
    {"fx_lower_face_width", "reset_property_fx_lower_face_width", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxFaceShape, PresetDomain::Reshaping, false},
    {"fx_jaw_width", "reset_property_fx_jaw_width", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxJawChin, PresetDomain::Reshaping, false},
    {"fx_jaw_shape", "reset_property_fx_jaw_shape", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxJawChin, PresetDomain::Reshaping, false},
    {"fx_chin_length", "reset_property_fx_chin_length", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxJawChin, PresetDomain::Reshaping, false},
    {"fx_chin_width", "reset_property_fx_chin_width", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxJawChin, PresetDomain::Reshaping, false},
    {"fx_lip_size", "reset_property_fx_lip_size", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxLipsMouth, PresetDomain::Reshaping, false},
    {"fx_lip_thickness", "reset_property_fx_lip_thickness", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxLipsMouth, PresetDomain::Reshaping, false},
    {"fx_mouth_width", "reset_property_fx_mouth_width", SettingValueType::FloatPct, SettingGroup::FacialReshaping, SettingSubgroup::FxLipsMouth, PresetDomain::Reshaping, false},

    // 5. Beauty & Retouching (18)
    {"beauty_enabled", "reset_property_beauty_enabled", SettingValueType::Bool, SettingGroup::Beauty, SettingSubgroup::None, PresetDomain::None, false},
    {"beauty_preset", "reset_property_beauty_preset", SettingValueType::String, SettingGroup::Beauty, SettingSubgroup::None, PresetDomain::Beauty, true},
    {"beauty_quality", "reset_property_beauty_quality", SettingValueType::String, SettingGroup::Beauty, SettingSubgroup::BeautyQualityGroup, PresetDomain::None, false},
    {"beauty_filter_algorithm", "reset_property_beauty_filter_algorithm", SettingValueType::String, SettingGroup::Beauty, SettingSubgroup::BeautyQualityGroup, PresetDomain::None, false},
    {"beauty_mask_width", "reset_property_beauty_mask_width", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::BeautyQualityGroup, PresetDomain::None, false},
    {"beauty_mask_top", "reset_property_beauty_mask_top", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::BeautyQualityGroup, PresetDomain::None, false},
    {"beauty_master_strength", "reset_property_beauty_master_strength", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::None, PresetDomain::None, false},
    {"beauty_skin_smoothing", "reset_property_beauty_skin_smoothing", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::BeautySkinTexture, PresetDomain::Beauty, false},
    {"beauty_detail_preservation", "reset_property_beauty_detail_preservation", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::BeautySkinTexture, PresetDomain::Beauty, false},
    {"beauty_blemish_softening", "reset_property_beauty_blemish_softening", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::BeautySkinTexture, PresetDomain::Beauty, false},
    {"beauty_skin_brightness", "reset_property_beauty_skin_brightness", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::BeautySkinTone, PresetDomain::Beauty, false},
    {"beauty_skin_warmth", "reset_property_beauty_skin_warmth", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::BeautySkinTone, PresetDomain::Beauty, false},
    {"beauty_skin_saturation", "reset_property_beauty_skin_saturation", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::BeautySkinTone, PresetDomain::Beauty, false},
    {"beauty_tone_evenness", "reset_property_beauty_tone_evenness", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::BeautySkinTone, PresetDomain::Beauty, false},
    {"beauty_under_eye", "reset_property_beauty_under_eye", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::BeautyLocalizedRetouching, PresetDomain::Beauty, false},
    {"beauty_shine_reduction", "reset_property_beauty_shine_reduction", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::BeautyLocalizedRetouching, PresetDomain::Beauty, false},
    {"beauty_eye_brightening", "reset_property_beauty_eye_brightening", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::BeautyLocalizedRetouching, PresetDomain::Beauty, false},
    {"beauty_teeth_whitening", "reset_property_beauty_teeth_whitening", SettingValueType::FloatPct, SettingGroup::Beauty, SettingSubgroup::BeautyLocalizedRetouching, PresetDomain::Beauty, false},

    // 6. Tracking & AI (9)
    {"tracking_anchor", "reset_property_tracking_anchor", SettingValueType::String, SettingGroup::TrackingAndAI, SettingSubgroup::None, PresetDomain::None, false},
    {"detection_resolution", "reset_property_detection_resolution", SettingValueType::Int, SettingGroup::TrackingAndAI, SettingSubgroup::None, PresetDomain::None, false},
    {"detection_interval", "reset_property_detection_interval", SettingValueType::Int, SettingGroup::TrackingAndAI, SettingSubgroup::None, PresetDomain::None, false},
    {"landmark_count", "reset_property_landmark_count", SettingValueType::Int, SettingGroup::TrackingAndAI, SettingSubgroup::None, PresetDomain::None, false},
    {"stabilization_geometry", "reset_property_stabilization_geometry", SettingValueType::String, SettingGroup::TrackingAndAI, SettingSubgroup::None, PresetDomain::None, false},
    {"temporal_optimization", "reset_property_temporal_optimization", SettingValueType::Bool, SettingGroup::TrackingAndAI, SettingSubgroup::None, PresetDomain::None, false},
    {"lost_face_hold_ms", "reset_property_lost_face_hold_ms", SettingValueType::Int, SettingGroup::TrackingAndAI, SettingSubgroup::None, PresetDomain::None, false},
    {"lost_face_action", "reset_property_lost_face_action", SettingValueType::String, SettingGroup::TrackingAndAI, SettingSubgroup::None, PresetDomain::None, false},
    {"lost_face_return_ms", "reset_property_lost_face_return_ms", SettingValueType::Int, SettingGroup::TrackingAndAI, SettingSubgroup::None, PresetDomain::None, false},

    // 7. Processing Backend (4)
    {"geometry_backend", "reset_property_geometry_backend", SettingValueType::String, SettingGroup::ProcessingBackend, SettingSubgroup::None, PresetDomain::None, false},
    {"geometry_auto_fallback", "reset_property_geometry_auto_fallback", SettingValueType::Bool, SettingGroup::ProcessingBackend, SettingSubgroup::None, PresetDomain::None, false},
    {"facial_mask_backend", "reset_property_facial_mask_backend", SettingValueType::String, SettingGroup::ProcessingBackend, SettingSubgroup::None, PresetDomain::None, false},
    {"deformation_backend", "reset_property_deformation_backend", SettingValueType::String, SettingGroup::ProcessingBackend, SettingSubgroup::None, PresetDomain::None, false},

    // 8. Multi-Person & Active Speaker (3)
    {"multi_person", "reset_property_multi_person", SettingValueType::Bool, SettingGroup::MultiPerson, SettingSubgroup::None, PresetDomain::None, false},
    {"target_selection", "reset_property_target_selection", SettingValueType::String, SettingGroup::MultiPerson, SettingSubgroup::None, PresetDomain::None, false},
    {"max_tracked_people", "reset_property_max_tracked_people", SettingValueType::Int, SettingGroup::MultiPerson, SettingSubgroup::None, PresetDomain::None, false},

    // 9. Diagnostics (4)
    {"diagnostic_mode", "reset_property_diagnostic_mode", SettingValueType::String, SettingGroup::Diagnostics, SettingSubgroup::None, PresetDomain::None, false},
    {"debug_overlay", "reset_property_debug_overlay", SettingValueType::Bool, SettingGroup::Diagnostics, SettingSubgroup::None, PresetDomain::None, false},
    {"performance_logging", "reset_property_performance_logging", SettingValueType::Bool, SettingGroup::Diagnostics, SettingSubgroup::None, PresetDomain::None, false},
    {"diagnostic_csv_export", "reset_property_diagnostic_csv_export", SettingValueType::Bool, SettingGroup::Diagnostics, SettingSubgroup::None, PresetDomain::None, false},
}};

constexpr std::array<GroupResetDescriptor, 9> kGroupResets = {{
    {SettingGroup::Backend, "reset_group_backend"},
    {SettingGroup::Stabilization, "reset_group_stabilization"},
    {SettingGroup::Framing, "reset_group_framing"},
    {SettingGroup::FacialReshaping, "reset_group_facial_reshaping"},
    {SettingGroup::Beauty, "reset_group_beauty"},
    {SettingGroup::TrackingAndAI, "reset_group_tracking"},
    {SettingGroup::ProcessingBackend, "reset_group_processing"},
    {SettingGroup::MultiPerson, "reset_group_multi_person"},
    {SettingGroup::Diagnostics, "reset_group_diagnostics"},
}};

constexpr std::array<SubgroupResetDescriptor, 12> kSubgroupResets = {{
    {SettingSubgroup::PositionLock, "reset_subgroup_position_lock"},
    {SettingSubgroup::ScaleLock, "reset_subgroup_scale_lock"},
    {SettingSubgroup::RotationLock, "reset_subgroup_rotation_lock"},
    {SettingSubgroup::FxEyes, "reset_subgroup_fx_eyes"},
    {SettingSubgroup::FxNose, "reset_subgroup_fx_nose"},
    {SettingSubgroup::FxFaceShape, "reset_subgroup_fx_face_shape"},
    {SettingSubgroup::FxJawChin, "reset_subgroup_fx_jaw_chin"},
    {SettingSubgroup::FxLipsMouth, "reset_subgroup_fx_lips_mouth"},
    {SettingSubgroup::BeautyQualityGroup, "reset_subgroup_beauty_quality"},
    {SettingSubgroup::BeautySkinTexture, "reset_subgroup_beauty_skin_texture"},
    {SettingSubgroup::BeautySkinTone, "reset_subgroup_beauty_skin_tone"},
    {SettingSubgroup::BeautyLocalizedRetouching, "reset_subgroup_beauty_retouching"},
}};

bool near_f(float a, float b) {
  return std::abs(a - b) <= 1e-4f;
}

void push_unique_key(std::vector<std::string_view>* out, std::string_view key) {
  if (!out) return;
  if (std::find(out->begin(), out->end(), key) == out->end()) {
    out->push_back(key);
  }
}

void copy_single_field(FilterSettings& dst, const FilterSettings& src, std::string_view key) {
  const SettingDescriptor* desc = find_setting_descriptor(key);
  if (!desc) return;
  switch (desc->value_type) {
    case SettingValueType::Bool:
      set_setting_bool(dst, key, get_setting_bool(src, key));
      break;
    case SettingValueType::Int:
      set_setting_int(dst, key, get_setting_int(src, key));
      break;
    case SettingValueType::FloatPct:
    case SettingValueType::FloatRaw:
      set_setting_double(dst, key, get_setting_double(src, key));
      break;
    case SettingValueType::String:
      set_setting_string(dst, key, get_setting_string(src, key));
      break;
  }
}

} // namespace

const FilterSettings& factory_default_settings() {
  static const FilterSettings kDefaults{};
  return kDefaults;
}

std::span<const SettingDescriptor> all_setting_descriptors() {
  return kSettingsRegistry;
}

std::span<const GroupResetDescriptor> all_group_reset_descriptors() {
  return kGroupResets;
}

std::span<const SubgroupResetDescriptor> all_subgroup_reset_descriptors() {
  return kSubgroupResets;
}

const SettingDescriptor* find_setting_descriptor(std::string_view key) {
  for (const auto& d : kSettingsRegistry) {
    if (d.key == key) return &d;
  }
  return nullptr;
}

const SettingDescriptor* find_setting_by_reset_button(std::string_view button_id) {
  for (const auto& d : kSettingsRegistry) {
    if (d.reset_button_id == button_id) return &d;
  }
  return nullptr;
}

const GroupResetDescriptor* find_group_by_reset_button(std::string_view button_id) {
  for (const auto& g : kGroupResets) {
    if (g.reset_button_id == button_id) return &g;
  }
  return nullptr;
}

const SubgroupResetDescriptor* find_subgroup_by_reset_button(std::string_view button_id) {
  for (const auto& sg : kSubgroupResets) {
    if (sg.reset_button_id == button_id) return &sg;
  }
  return nullptr;
}

void apply_stabilization_preset(FilterSettings& s, StabilizationPreset preset) {
  s.stabilization_preset = preset;
  switch (preset) {
    case StabilizationPreset::HardLock:
      s.tracking_mode = TrackingMode::HardLock;
      s.smoothing_algorithm = SmoothingAlgorithm::None;
      s.adaptive_smoothing = false;
      s.responsive_motion_boost = false;
      s.position_smoothing = 0.0f;
      s.scale_smoothing = 0.0f;
      s.rotation_smoothing = 0.0f;
      s.motion_responsiveness = 1.0f;
      s.derivative_cutoff_hz = 1.0f;
      break;
    case StabilizationPreset::ResponsiveLock:
      s.tracking_mode = TrackingMode::HardLock;
      s.smoothing_algorithm = SmoothingAlgorithm::OneEuro;
      s.adaptive_smoothing = true;
      s.responsive_motion_boost = true;
      s.position_smoothing = 0.20f;
      s.scale_smoothing = 0.65f;
      s.rotation_smoothing = 0.60f;
      s.motion_responsiveness = 1.0f;
      s.derivative_cutoff_hz = 2.0f;
      break;
    case StabilizationPreset::BalancedLock:
      s.tracking_mode = TrackingMode::HardLock;
      s.smoothing_algorithm = SmoothingAlgorithm::OneEuro;
      s.adaptive_smoothing = true;
      s.responsive_motion_boost = false;
      s.position_smoothing = 0.20f;
      s.scale_smoothing = 0.65f;
      s.rotation_smoothing = 0.60f;
      s.motion_responsiveness = 0.85f;
      s.derivative_cutoff_hz = 1.0f;
      break;
    case StabilizationPreset::StableLock:
      s.tracking_mode = TrackingMode::HardLock;
      s.smoothing_algorithm = SmoothingAlgorithm::OneEuro;
      s.adaptive_smoothing = true;
      s.responsive_motion_boost = false;
      s.position_smoothing = 0.40f;
      s.scale_smoothing = 0.85f;
      s.rotation_smoothing = 0.85f;
      s.motion_responsiveness = 0.75f;
      s.derivative_cutoff_hz = 1.0f;
      break;
    case StabilizationPreset::SmoothFollow:
      s.tracking_mode = TrackingMode::HardLock;
      s.smoothing_algorithm = SmoothingAlgorithm::OneEuro;
      s.adaptive_smoothing = true;
      s.responsive_motion_boost = false;
      s.position_smoothing = 0.85f;
      s.scale_smoothing = 0.90f;
      s.rotation_smoothing = 0.90f;
      s.motion_responsiveness = 0.35f;
      s.derivative_cutoff_hz = 1.0f;
      break;
    case StabilizationPreset::Custom:
      break;
  }
}

void apply_reshaping_preset(FilterSettings& s, ReshapingPreset preset) {
  s.fx_reshape_preset = preset;
  auto set_fx = [&](float eye, float ew, float eh, float es, float et,
                    float nose, float nw, float nl,
                    float face, float cheek, float jaw, float chin_l, float chin_w,
                    float lip, float lip_t, float mw) {
    s.fx_eye_size = eye * 0.01f;
    s.fx_eye_width = ew * 0.01f;
    s.fx_eye_height = eh * 0.01f;
    s.fx_eye_spacing = es * 0.01f;
    s.fx_eye_vertical = 0.0f;
    s.fx_eye_tilt = et * 0.01f;
    s.fx_nose_size = nose * 0.01f;
    s.fx_nose_width = nw * 0.01f;
    s.fx_nose_length = nl * 0.01f;
    s.fx_face_width = face * 0.01f;
    s.fx_cheek_width = cheek * 0.01f;
    s.fx_lower_face_width = 0.0f;
    s.fx_jaw_width = jaw * 0.01f;
    s.fx_jaw_shape = 0.0f;
    s.fx_chin_length = chin_l * 0.01f;
    s.fx_chin_width = chin_w * 0.01f;
    s.fx_lip_size = lip * 0.01f;
    s.fx_lip_thickness = lip_t * 0.01f;
    s.fx_mouth_width = mw * 0.01f;
    s.fx_cheekbone_width = 0.0f;
  };
  switch (preset) {
    case ReshapingPreset::Neutral:
      set_fx(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
      s.fx_eye_left_size = 0.0f;
      s.fx_eye_right_size = 0.0f;
      break;
    case ReshapingPreset::Natural:
      set_fx(12, 0, 5, 0, 0, -8, -6, 0, -10, -5, -8, 0, 0, 6, 4, 0);
      break;
    case ReshapingPreset::Subtle:
      set_fx(20, 5, 8, 0, 5, -14, -10, 0, -18, -10, -12, 5, -5, 10, 8, 0);
      break;
    case ReshapingPreset::Enhanced:
      set_fx(35, 10, 15, 0, 10, -24, -18, -5, -32, -18, -22, 10, -12, 18, 14, 5);
      break;
    case ReshapingPreset::Cartoon:
      set_fx(65, 15, 25, 10, 18, -40, -30, -10, -55, -30, -35, 18, -20, 28, 22, -10);
      break;
    case ReshapingPreset::Custom:
      break;
  }
}

void apply_beauty_preset(FilterSettings& s, BeautyPreset preset) {
  s.beauty_preset = preset;
  auto set_bt = [&](float sm, float det, float blm, float br, float wm,
                    float sat, float ev, float ue, float sh, float eb, float tw) {
    s.beauty_skin_smoothing = sm * 0.01f;
    s.beauty_detail_preservation = det * 0.01f;
    s.beauty_blemish_softening = blm * 0.01f;
    s.beauty_skin_brightness = br * 0.01f;
    s.beauty_skin_warmth = wm * 0.01f;
    s.beauty_skin_saturation = sat * 0.01f;
    s.beauty_tone_evenness = ev * 0.01f;
    s.beauty_under_eye = ue * 0.01f;
    s.beauty_shine_reduction = sh * 0.01f;
    s.beauty_eye_brightening = eb * 0.01f;
    s.beauty_teeth_whitening = tw * 0.01f;
  };
  switch (preset) {
    case BeautyPreset::Neutral:
      set_bt(0, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0);
      break;
    case BeautyPreset::Natural:
      set_bt(25, 80, 15, 0, 0, 0, 10, 15, 10, 0, 0);
      break;
    case BeautyPreset::Studio:
      set_bt(45, 70, 25, 5, 0, 0, 20, 30, 20, 5, 0);
      break;
    case BeautyPreset::Glamour:
      set_bt(65, 50, 40, 10, 5, 5, 30, 45, 30, 10, 0);
      break;
    case BeautyPreset::SoftFocus:
      set_bt(80, 25, 50, 0, 0, 0, 25, 30, 10, 0, 0);
      break;
    case BeautyPreset::Custom:
      break;
  }
}

StabilizationPreset match_stabilization_preset(const FilterSettings& s) {
  constexpr std::array<StabilizationPreset, 5> kPresets = {
      StabilizationPreset::HardLock,
      StabilizationPreset::ResponsiveLock,
      StabilizationPreset::BalancedLock,
      StabilizationPreset::StableLock,
      StabilizationPreset::SmoothFollow,
  };
  for (StabilizationPreset p : kPresets) {
    FilterSettings ref = s;
    apply_stabilization_preset(ref, p);
    if (s.tracking_mode == ref.tracking_mode &&
        s.smoothing_algorithm == ref.smoothing_algorithm &&
        s.adaptive_smoothing == ref.adaptive_smoothing &&
        s.responsive_motion_boost == ref.responsive_motion_boost &&
        near_f(s.position_smoothing, ref.position_smoothing) &&
        near_f(s.scale_smoothing, ref.scale_smoothing) &&
        near_f(s.rotation_smoothing, ref.rotation_smoothing) &&
        near_f(s.motion_responsiveness, ref.motion_responsiveness) &&
        near_f(s.derivative_cutoff_hz, ref.derivative_cutoff_hz)) {
      return p;
    }
  }
  return StabilizationPreset::Custom;
}

ReshapingPreset match_reshaping_preset(const FilterSettings& s) {
  constexpr std::array<ReshapingPreset, 5> kPresets = {
      ReshapingPreset::Neutral,
      ReshapingPreset::Natural,
      ReshapingPreset::Subtle,
      ReshapingPreset::Enhanced,
      ReshapingPreset::Cartoon,
  };
  for (ReshapingPreset p : kPresets) {
    FilterSettings ref = s;
    apply_reshaping_preset(ref, p);
    if (near_f(s.fx_eye_size, ref.fx_eye_size) &&
        near_f(s.fx_eye_left_size, 0.0f) &&
        near_f(s.fx_eye_right_size, 0.0f) &&
        near_f(s.fx_eye_spacing, ref.fx_eye_spacing) &&
        near_f(s.fx_eye_vertical, ref.fx_eye_vertical) &&
        near_f(s.fx_eye_width, ref.fx_eye_width) &&
        near_f(s.fx_eye_height, ref.fx_eye_height) &&
        near_f(s.fx_eye_tilt, ref.fx_eye_tilt) &&
        near_f(s.fx_nose_size, ref.fx_nose_size) &&
        near_f(s.fx_nose_width, ref.fx_nose_width) &&
        near_f(s.fx_nose_length, ref.fx_nose_length) &&
        near_f(s.fx_face_width, ref.fx_face_width) &&
        near_f(s.fx_cheek_width, ref.fx_cheek_width) &&
        near_f(s.fx_lower_face_width, ref.fx_lower_face_width) &&
        near_f(s.fx_jaw_width, ref.fx_jaw_width) &&
        near_f(s.fx_jaw_shape, ref.fx_jaw_shape) &&
        near_f(s.fx_chin_length, ref.fx_chin_length) &&
        near_f(s.fx_chin_width, ref.fx_chin_width) &&
        near_f(s.fx_lip_size, ref.fx_lip_size) &&
        near_f(s.fx_lip_thickness, ref.fx_lip_thickness) &&
        near_f(s.fx_mouth_width, ref.fx_mouth_width) &&
        near_f(s.fx_cheekbone_width, ref.fx_cheekbone_width)) {
      return p;
    }
  }
  return ReshapingPreset::Custom;
}

BeautyPreset match_beauty_preset(const FilterSettings& s) {
  constexpr std::array<BeautyPreset, 5> kPresets = {
      BeautyPreset::Neutral,
      BeautyPreset::Natural,
      BeautyPreset::Studio,
      BeautyPreset::Glamour,
      BeautyPreset::SoftFocus,
  };
  for (BeautyPreset p : kPresets) {
    FilterSettings ref = s;
    apply_beauty_preset(ref, p);
    if (near_f(s.beauty_skin_smoothing, ref.beauty_skin_smoothing) &&
        near_f(s.beauty_detail_preservation, ref.beauty_detail_preservation) &&
        near_f(s.beauty_blemish_softening, ref.beauty_blemish_softening) &&
        near_f(s.beauty_skin_brightness, ref.beauty_skin_brightness) &&
        near_f(s.beauty_skin_warmth, ref.beauty_skin_warmth) &&
        near_f(s.beauty_skin_saturation, ref.beauty_skin_saturation) &&
        near_f(s.beauty_tone_evenness, ref.beauty_tone_evenness) &&
        near_f(s.beauty_under_eye, ref.beauty_under_eye) &&
        near_f(s.beauty_shine_reduction, ref.beauty_shine_reduction) &&
        near_f(s.beauty_eye_brightening, ref.beauty_eye_brightening) &&
        near_f(s.beauty_teeth_whitening, ref.beauty_teeth_whitening)) {
      return p;
    }
  }
  return BeautyPreset::Custom;
}

void sync_preset_after_property_change(FilterSettings& s, std::string_view key) {
  const SettingDescriptor* desc = find_setting_descriptor(key);
  if (!desc || desc->is_preset_selector) return;
  switch (desc->preset_domain) {
    case PresetDomain::Stabilization:
      s.stabilization_preset = match_stabilization_preset(s);
      break;
    case PresetDomain::Reshaping:
      s.fx_reshape_preset = match_reshaping_preset(s);
      break;
    case PresetDomain::Beauty:
      s.beauty_preset = match_beauty_preset(s);
      break;
    case PresetDomain::None:
      break;
  }
}

bool get_setting_bool(const FilterSettings& s, std::string_view key) {
  if (key == "enabled") return s.enabled;
  if (key == "lock_position") return s.lock_position;
  if (key == "lock_scale") return s.lock_scale;
  if (key == "lock_rotation") return s.lock_rotation;
  if (key == "adaptive_smoothing") return s.adaptive_smoothing;
  if (key == "responsive_motion_boost") return s.responsive_motion_boost;
  if (key == "mirror_horizontal") return s.mirror_horizontal;
  if (key == "fx_reshape_enabled") return s.fx_reshape_enabled;
  if (key == "fx_eye_independent") return s.fx_eye_independent;
  if (key == "beauty_enabled") return s.beauty_enabled;
  if (key == "temporal_optimization") return s.temporal_optimization;
  if (key == "geometry_auto_fallback") return s.geometry_auto_fallback;
  if (key == "multi_person") return s.multi_person;
  if (key == "debug_overlay") return s.debug_overlay;
  if (key == "performance_logging") return s.performance_logging;
  if (key == "diagnostic_csv_export") return s.diagnostic_csv_export;
  return false;
}

int get_setting_int(const FilterSettings& s, std::string_view key) {
  if (key == "smooth_response_ms") return s.smooth_response_ms;
  if (key == "output_width") return s.output_width;
  if (key == "output_height") return s.output_height;
  if (key == "detection_resolution") return s.detection_resolution;
  if (key == "detection_interval") return s.detection_interval;
  if (key == "landmark_count") return s.landmark_count;
  if (key == "lost_face_hold_ms") return s.lost_face_hold_ms;
  if (key == "lost_face_return_ms") return s.lost_face_return_ms;
  if (key == "max_tracked_people") return s.max_tracked_people;
  return 0;
}

double get_setting_double(const FilterSettings& s, std::string_view key) {
  if (key == "position_smoothing") return static_cast<double>(s.position_smoothing) * 100.0;
  if (key == "scale_smoothing") return static_cast<double>(s.scale_smoothing) * 100.0;
  if (key == "rotation_smoothing") return static_cast<double>(s.rotation_smoothing) * 100.0;
  if (key == "motion_responsiveness") return static_cast<double>(s.motion_responsiveness) * 100.0;
  if (key == "derivative_cutoff_hz") return static_cast<double>(s.derivative_cutoff_hz);
  if (key == "adaptive_min_cutoff_hz") return static_cast<double>(s.adaptive_min_cutoff_hz);
  if (key == "adaptive_beta") return static_cast<double>(s.adaptive_beta);
  if (key == "deadzone") return static_cast<double>(s.deadzone);
  if (key == "target_face_height") return static_cast<double>(s.target_face_height) * 100.0;
  if (key == "scale_min_correction") return static_cast<double>(s.scale_min_correction);
  if (key == "scale_max_correction") return static_cast<double>(s.scale_max_correction);
  if (key == "rotation_strength") return static_cast<double>(s.rotation_strength) * 100.0;
  if (key == "rotation_max_degrees") return static_cast<double>(s.rotation_max_degrees);
  if (key == "zoom") return static_cast<double>(s.zoom);
  if (key == "target_x") return static_cast<double>(s.target_x) * 100.0;
  if (key == "target_y") return static_cast<double>(s.target_y) * 100.0;
  if (key == "fx_reshape_strength") return static_cast<double>(s.fx_reshape_strength) * 100.0;
  if (key == "fx_eye_size") return static_cast<double>(s.fx_eye_size) * 100.0;
  if (key == "fx_eye_left_size") return static_cast<double>(s.fx_eye_left_size) * 100.0;
  if (key == "fx_eye_right_size") return static_cast<double>(s.fx_eye_right_size) * 100.0;
  if (key == "fx_eye_spacing") return static_cast<double>(s.fx_eye_spacing) * 100.0;
  if (key == "fx_eye_vertical") return static_cast<double>(s.fx_eye_vertical) * 100.0;
  if (key == "fx_eye_width") return static_cast<double>(s.fx_eye_width) * 100.0;
  if (key == "fx_eye_height") return static_cast<double>(s.fx_eye_height) * 100.0;
  if (key == "fx_eye_tilt") return static_cast<double>(s.fx_eye_tilt) * 100.0;
  if (key == "fx_nose_size") return static_cast<double>(s.fx_nose_size) * 100.0;
  if (key == "fx_nose_width") return static_cast<double>(s.fx_nose_width) * 100.0;
  if (key == "fx_nose_length") return static_cast<double>(s.fx_nose_length) * 100.0;
  if (key == "fx_face_width") return static_cast<double>(s.fx_face_width) * 100.0;
  if (key == "fx_cheek_width") return static_cast<double>(s.fx_cheek_width) * 100.0;
  if (key == "fx_cheekbone_width") return static_cast<double>(s.fx_cheekbone_width) * 100.0;
  if (key == "fx_lower_face_width") return static_cast<double>(s.fx_lower_face_width) * 100.0;
  if (key == "fx_jaw_width") return static_cast<double>(s.fx_jaw_width) * 100.0;
  if (key == "fx_jaw_shape") return static_cast<double>(s.fx_jaw_shape) * 100.0;
  if (key == "fx_chin_length") return static_cast<double>(s.fx_chin_length) * 100.0;
  if (key == "fx_chin_width") return static_cast<double>(s.fx_chin_width) * 100.0;
  if (key == "fx_lip_size") return static_cast<double>(s.fx_lip_size) * 100.0;
  if (key == "fx_lip_thickness") return static_cast<double>(s.fx_lip_thickness) * 100.0;
  if (key == "fx_mouth_width") return static_cast<double>(s.fx_mouth_width) * 100.0;
  if (key == "beauty_master_strength") return static_cast<double>(s.beauty_master_strength) * 100.0;
  if (key == "beauty_skin_smoothing") return static_cast<double>(s.beauty_skin_smoothing) * 100.0;
  if (key == "beauty_detail_preservation") return static_cast<double>(s.beauty_detail_preservation) * 100.0;
  if (key == "beauty_blemish_softening") return static_cast<double>(s.beauty_blemish_softening) * 100.0;
  if (key == "beauty_skin_brightness") return static_cast<double>(s.beauty_skin_brightness) * 100.0;
  if (key == "beauty_skin_warmth") return static_cast<double>(s.beauty_skin_warmth) * 100.0;
  if (key == "beauty_skin_saturation") return static_cast<double>(s.beauty_skin_saturation) * 100.0;
  if (key == "beauty_tone_evenness") return static_cast<double>(s.beauty_tone_evenness) * 100.0;
  if (key == "beauty_under_eye") return static_cast<double>(s.beauty_under_eye) * 100.0;
  if (key == "beauty_shine_reduction") return static_cast<double>(s.beauty_shine_reduction) * 100.0;
  if (key == "beauty_eye_brightening") return static_cast<double>(s.beauty_eye_brightening) * 100.0;
  if (key == "beauty_teeth_whitening") return static_cast<double>(s.beauty_teeth_whitening) * 100.0;
  if (key == "beauty_mask_width") return static_cast<double>(s.beauty_mask_width) * 100.0;
  if (key == "beauty_mask_top") return static_cast<double>(s.beauty_mask_top) * 100.0;
  return 0.0;
}

std::string get_setting_string(const FilterSettings& s, std::string_view key) {
  if (key == "maxine_root") return s.maxine_root;
  if (key == "stabilization_preset") return to_string(s.stabilization_preset);
  if (key == "smoothing_algorithm") return to_string(s.smoothing_algorithm);
  if (key == "tracking_mode") return to_string(s.tracking_mode);
  if (key == "scale_reference") return to_string(s.scale_reference);
  if (key == "rotation_reference") return to_string(s.rotation_reference);
  if (key == "edge_handling") return to_string(s.edge_handling);
  if (key == "output_resolution") return to_string(s.output_resolution);
  if (key == "fx_reshape_preset") return to_string(s.fx_reshape_preset);
  if (key == "beauty_preset") return to_string(s.beauty_preset);
  if (key == "beauty_quality") return to_string(s.beauty_quality);
  if (key == "beauty_filter_algorithm") return to_string(s.beauty_filter_algorithm);
  if (key == "tracking_anchor") return to_string(s.tracking_anchor);
  if (key == "stabilization_geometry") return to_string(s.stabilization_geometry);
  if (key == "lost_face_action") return to_string(s.lost_face_action);
  if (key == "geometry_backend") return to_string(s.geometry_backend);
  if (key == "facial_mask_backend") return to_string(s.facial_mask_backend);
  if (key == "deformation_backend") return to_string(s.deformation_backend);
  if (key == "target_selection") return to_string(s.target_selection);
  if (key == "diagnostic_mode") return to_string(s.diagnostic_mode);
  return {};
}

void set_setting_bool(FilterSettings& s, std::string_view key, bool v) {
  if (key == "enabled") s.enabled = v;
  else if (key == "lock_position") s.lock_position = v;
  else if (key == "lock_scale") s.lock_scale = v;
  else if (key == "lock_rotation") s.lock_rotation = v;
  else if (key == "adaptive_smoothing") s.adaptive_smoothing = v;
  else if (key == "responsive_motion_boost") s.responsive_motion_boost = v;
  else if (key == "mirror_horizontal") s.mirror_horizontal = v;
  else if (key == "fx_reshape_enabled") s.fx_reshape_enabled = v;
  else if (key == "fx_eye_independent") s.fx_eye_independent = v;
  else if (key == "beauty_enabled") s.beauty_enabled = v;
  else if (key == "temporal_optimization") s.temporal_optimization = v;
  else if (key == "geometry_auto_fallback") s.geometry_auto_fallback = v;
  else if (key == "multi_person") s.multi_person = v;
  else if (key == "debug_overlay") s.debug_overlay = v;
  else if (key == "performance_logging") s.performance_logging = v;
  else if (key == "diagnostic_csv_export") s.diagnostic_csv_export = v;
}

void set_setting_int(FilterSettings& s, std::string_view key, int v) {
  if (key == "smooth_response_ms") s.smooth_response_ms = v;
  else if (key == "output_width") s.output_width = v;
  else if (key == "output_height") s.output_height = v;
  else if (key == "detection_resolution") s.detection_resolution = v;
  else if (key == "detection_interval") s.detection_interval = v;
  else if (key == "landmark_count") s.landmark_count = v;
  else if (key == "lost_face_hold_ms") s.lost_face_hold_ms = v;
  else if (key == "lost_face_return_ms") s.lost_face_return_ms = v;
  else if (key == "max_tracked_people") s.max_tracked_people = v;
}

void set_setting_double(FilterSettings& s, std::string_view key, double v) {
  const float fv = static_cast<float>(v);
  if (key == "position_smoothing") s.position_smoothing = fv * 0.01f;
  else if (key == "scale_smoothing") s.scale_smoothing = fv * 0.01f;
  else if (key == "rotation_smoothing") s.rotation_smoothing = fv * 0.01f;
  else if (key == "motion_responsiveness") s.motion_responsiveness = fv * 0.01f;
  else if (key == "derivative_cutoff_hz") s.derivative_cutoff_hz = fv;
  else if (key == "adaptive_min_cutoff_hz") s.adaptive_min_cutoff_hz = fv;
  else if (key == "adaptive_beta") s.adaptive_beta = fv;
  else if (key == "deadzone") s.deadzone = fv;
  else if (key == "target_face_height") s.target_face_height = fv * 0.01f;
  else if (key == "scale_min_correction") s.scale_min_correction = fv;
  else if (key == "scale_max_correction") s.scale_max_correction = fv;
  else if (key == "rotation_strength") s.rotation_strength = fv * 0.01f;
  else if (key == "rotation_max_degrees") s.rotation_max_degrees = fv;
  else if (key == "zoom") s.zoom = fv;
  else if (key == "target_x") s.target_x = fv * 0.01f;
  else if (key == "target_y") s.target_y = fv * 0.01f;
  else if (key == "fx_reshape_strength") s.fx_reshape_strength = fv * 0.01f;
  else if (key == "fx_eye_size") s.fx_eye_size = fv * 0.01f;
  else if (key == "fx_eye_left_size") s.fx_eye_left_size = fv * 0.01f;
  else if (key == "fx_eye_right_size") s.fx_eye_right_size = fv * 0.01f;
  else if (key == "fx_eye_spacing") s.fx_eye_spacing = fv * 0.01f;
  else if (key == "fx_eye_vertical") s.fx_eye_vertical = fv * 0.01f;
  else if (key == "fx_eye_width") s.fx_eye_width = fv * 0.01f;
  else if (key == "fx_eye_height") s.fx_eye_height = fv * 0.01f;
  else if (key == "fx_eye_tilt") s.fx_eye_tilt = fv * 0.01f;
  else if (key == "fx_nose_size") s.fx_nose_size = fv * 0.01f;
  else if (key == "fx_nose_width") s.fx_nose_width = fv * 0.01f;
  else if (key == "fx_nose_length") s.fx_nose_length = fv * 0.01f;
  else if (key == "fx_face_width") s.fx_face_width = fv * 0.01f;
  else if (key == "fx_cheek_width") s.fx_cheek_width = fv * 0.01f;
  else if (key == "fx_cheekbone_width") s.fx_cheekbone_width = fv * 0.01f;
  else if (key == "fx_lower_face_width") s.fx_lower_face_width = fv * 0.01f;
  else if (key == "fx_jaw_width") s.fx_jaw_width = fv * 0.01f;
  else if (key == "fx_jaw_shape") s.fx_jaw_shape = fv * 0.01f;
  else if (key == "fx_chin_length") s.fx_chin_length = fv * 0.01f;
  else if (key == "fx_chin_width") s.fx_chin_width = fv * 0.01f;
  else if (key == "fx_lip_size") s.fx_lip_size = fv * 0.01f;
  else if (key == "fx_lip_thickness") s.fx_lip_thickness = fv * 0.01f;
  else if (key == "fx_mouth_width") s.fx_mouth_width = fv * 0.01f;
  else if (key == "beauty_master_strength") s.beauty_master_strength = fv * 0.01f;
  else if (key == "beauty_skin_smoothing") s.beauty_skin_smoothing = fv * 0.01f;
  else if (key == "beauty_detail_preservation") s.beauty_detail_preservation = fv * 0.01f;
  else if (key == "beauty_blemish_softening") s.beauty_blemish_softening = fv * 0.01f;
  else if (key == "beauty_skin_brightness") s.beauty_skin_brightness = fv * 0.01f;
  else if (key == "beauty_skin_warmth") s.beauty_skin_warmth = fv * 0.01f;
  else if (key == "beauty_skin_saturation") s.beauty_skin_saturation = fv * 0.01f;
  else if (key == "beauty_tone_evenness") s.beauty_tone_evenness = fv * 0.01f;
  else if (key == "beauty_under_eye") s.beauty_under_eye = fv * 0.01f;
  else if (key == "beauty_shine_reduction") s.beauty_shine_reduction = fv * 0.01f;
  else if (key == "beauty_eye_brightening") s.beauty_eye_brightening = fv * 0.01f;
  else if (key == "beauty_teeth_whitening") s.beauty_teeth_whitening = fv * 0.01f;
  else if (key == "beauty_mask_width") s.beauty_mask_width = fv * 0.01f;
  else if (key == "beauty_mask_top") s.beauty_mask_top = fv * 0.01f;
}

void set_setting_string(FilterSettings& s, std::string_view key, std::string_view v) {
  if (key == "maxine_root") s.maxine_root = std::string(v);
  else if (key == "stabilization_preset") s.stabilization_preset = parse_stabilization_preset(v);
  else if (key == "smoothing_algorithm") s.smoothing_algorithm = parse_smoothing_algorithm(v);
  else if (key == "tracking_mode") s.tracking_mode = parse_tracking_mode(v);
  else if (key == "scale_reference") s.scale_reference = parse_scale_reference(v);
  else if (key == "rotation_reference") s.rotation_reference = parse_rotation_reference(v);
  else if (key == "edge_handling") s.edge_handling = parse_edge_handling(v);
  else if (key == "output_resolution") s.output_resolution = parse_output_resolution(v);
  else if (key == "fx_reshape_preset") s.fx_reshape_preset = parse_reshaping_preset(v);
  else if (key == "beauty_preset") s.beauty_preset = parse_beauty_preset(v);
  else if (key == "beauty_quality") s.beauty_quality = parse_beauty_quality(v);
  else if (key == "beauty_filter_algorithm") s.beauty_filter_algorithm = parse_beauty_filter_algorithm(v);
  else if (key == "tracking_anchor") s.tracking_anchor = parse_tracking_anchor(v);
  else if (key == "stabilization_geometry") s.stabilization_geometry = parse_stabilization_geometry(v);
  else if (key == "lost_face_action") s.lost_face_action = parse_lost_face_action(v);
  else if (key == "geometry_backend") s.geometry_backend = parse_geometry_backend(v);
  else if (key == "facial_mask_backend") s.facial_mask_backend = parse_facial_mask_backend(v);
  else if (key == "deformation_backend") s.deformation_backend = parse_deformation_backend(v);
  else if (key == "target_selection") s.target_selection = parse_target_selection(v);
  else if (key == "diagnostic_mode") s.diagnostic_mode = parse_diagnostic_mode(v);
}

bool reset_preset(FilterSettings& s,
                  PresetDomain domain,
                  std::vector<std::string_view>* modified_keys) {
  const FilterSettings& def = factory_default_settings();
  switch (domain) {
    case PresetDomain::Stabilization:
      apply_stabilization_preset(s, def.stabilization_preset);
      break;
    case PresetDomain::Reshaping:
      apply_reshaping_preset(s, def.fx_reshape_preset);
      break;
    case PresetDomain::Beauty:
      apply_beauty_preset(s, def.beauty_preset);
      break;
    case PresetDomain::None:
      return false;
  }
  for (const auto& d : kSettingsRegistry) {
    if (d.preset_domain == domain) {
      push_unique_key(modified_keys, d.key);
    }
  }
  sanitize_settings(s);
  return true;
}

bool reset_setting(FilterSettings& s,
                   std::string_view key,
                   std::vector<std::string_view>* modified_keys) {
  const SettingDescriptor* desc = find_setting_descriptor(key);
  if (!desc) return false;
  if (desc->is_preset_selector) {
    return reset_preset(s, desc->preset_domain, modified_keys);
  }
  copy_single_field(s, factory_default_settings(), key);
  push_unique_key(modified_keys, key);
  sync_preset_after_property_change(s, key);
  if (desc->preset_domain == PresetDomain::Stabilization) {
    push_unique_key(modified_keys, "stabilization_preset");
  } else if (desc->preset_domain == PresetDomain::Reshaping) {
    push_unique_key(modified_keys, "fx_reshape_preset");
  } else if (desc->preset_domain == PresetDomain::Beauty) {
    push_unique_key(modified_keys, "beauty_preset");
  }
  sanitize_settings(s);
  return true;
}

bool reset_group(FilterSettings& s,
                 SettingGroup group,
                 std::vector<std::string_view>* modified_keys) {
  const FilterSettings& def = factory_default_settings();
  bool any = false;
  for (const auto& d : kSettingsRegistry) {
    if (d.group == group) {
      copy_single_field(s, def, d.key);
      push_unique_key(modified_keys, d.key);
      any = true;
    }
  }
  if (!any) return false;
  if (group == SettingGroup::Stabilization) {
    apply_stabilization_preset(s, def.stabilization_preset);
  } else if (group == SettingGroup::FacialReshaping) {
    apply_reshaping_preset(s, def.fx_reshape_preset);
  } else if (group == SettingGroup::Beauty) {
    apply_beauty_preset(s, def.beauty_preset);
  }
  sanitize_settings(s);
  return true;
}

bool reset_subgroup(FilterSettings& s,
                    SettingSubgroup subgroup,
                    std::vector<std::string_view>* modified_keys) {
  if (subgroup == SettingSubgroup::None) return false;
  const FilterSettings& def = factory_default_settings();
  bool any = false;
  PresetDomain touched_domain = PresetDomain::None;
  for (const auto& d : kSettingsRegistry) {
    if (d.subgroup == subgroup) {
      copy_single_field(s, def, d.key);
      push_unique_key(modified_keys, d.key);
      if (d.preset_domain != PresetDomain::None) {
        touched_domain = d.preset_domain;
      }
      any = true;
    }
  }
  if (!any) return false;
  if (touched_domain == PresetDomain::Stabilization) {
    s.stabilization_preset = match_stabilization_preset(s);
    push_unique_key(modified_keys, "stabilization_preset");
  } else if (touched_domain == PresetDomain::Reshaping) {
    s.fx_reshape_preset = match_reshaping_preset(s);
    push_unique_key(modified_keys, "fx_reshape_preset");
  } else if (touched_domain == PresetDomain::Beauty) {
    s.beauty_preset = match_beauty_preset(s);
    push_unique_key(modified_keys, "beauty_preset");
  }
  sanitize_settings(s);
  return true;
}

void reset_all_settings(FilterSettings& s,
                        std::vector<std::string_view>* modified_keys) {
  s = factory_default_settings();
  for (const auto& d : kSettingsRegistry) {
    push_unique_key(modified_keys, d.key);
  }
}

namespace {

bool is_single_field_at_default(const FilterSettings& s, const SettingDescriptor& d) {
  const FilterSettings& def = factory_default_settings();
  switch (d.value_type) {
    case SettingValueType::Bool:
      return get_setting_bool(s, d.key) == get_setting_bool(def, d.key);
    case SettingValueType::Int:
      return get_setting_int(s, d.key) == get_setting_int(def, d.key);
    case SettingValueType::FloatPct:
    case SettingValueType::FloatRaw:
      return std::abs(get_setting_double(s, d.key) - get_setting_double(def, d.key)) <= 1e-3;
    case SettingValueType::String:
      return get_setting_string(s, d.key) == get_setting_string(def, d.key);
  }
  return true;
}

} // namespace

bool is_preset_at_default(const FilterSettings& s, PresetDomain domain) {
  if (domain == PresetDomain::None) return true;
  for (const auto& d : kSettingsRegistry) {
    if (d.preset_domain == domain && !is_single_field_at_default(s, d)) {
      return false;
    }
  }
  return true;
}

bool is_setting_at_default(const FilterSettings& s, std::string_view key) {
  const SettingDescriptor* desc = find_setting_descriptor(key);
  if (!desc) return true;
  if (desc->is_preset_selector) {
    return is_preset_at_default(s, desc->preset_domain);
  }
  return is_single_field_at_default(s, *desc);
}

bool is_group_at_default(const FilterSettings& s, SettingGroup group) {
  for (const auto& d : kSettingsRegistry) {
    if (d.group == group && !is_single_field_at_default(s, d)) {
      return false;
    }
  }
  return true;
}

bool is_subgroup_at_default(const FilterSettings& s, SettingSubgroup subgroup) {
  if (subgroup == SettingSubgroup::None) return true;
  for (const auto& d : kSettingsRegistry) {
    if (d.subgroup == subgroup && !is_single_field_at_default(s, d)) {
      return false;
    }
  }
  return true;
}

bool are_exportable_settings_equal(const FilterSettings& a, const FilterSettings& b) {
  for (const auto& d : kSettingsRegistry) {
    if (!d.exportable_in_preset) continue;
    switch (d.value_type) {
      case SettingValueType::Bool:
        if (get_setting_bool(a, d.key) != get_setting_bool(b, d.key)) return false;
        break;
      case SettingValueType::Int:
        if (get_setting_int(a, d.key) != get_setting_int(b, d.key)) return false;
        break;
      case SettingValueType::FloatPct:
      case SettingValueType::FloatRaw:
        if (std::abs(get_setting_double(a, d.key) - get_setting_double(b, d.key)) > 1e-3) return false;
        break;
      case SettingValueType::String:
        if (get_setting_string(a, d.key) != get_setting_string(b, d.key)) return false;
        break;
    }
  }
  return true;
}

std::string format_setting_default_value(std::string_view key) {
  const SettingDescriptor* desc = find_setting_descriptor(key);
  if (!desc) return {};
  const FilterSettings& def = factory_default_settings();
  switch (desc->value_type) {
    case SettingValueType::Bool:
      return get_setting_bool(def, key) ? "Enabled" : "Disabled";
    case SettingValueType::Int: {
      const int v = get_setting_int(def, key);
      if (key == "landmark_count") return std::to_string(v) + " points";
      if (key == "detection_resolution") return (v == 0) ? "Native" : (std::to_string(v) + " px");
      if (key == "smooth_response_ms" || key == "lost_face_hold_ms" || key == "lost_face_return_ms") {
        return std::to_string(v) + " ms";
      }
      return std::to_string(v);
    }
    case SettingValueType::FloatPct: {
      const long long pct = std::llround(get_setting_double(def, key));
      return std::to_string(pct) + "%";
    }
    case SettingValueType::FloatRaw: {
      const double v = get_setting_double(def, key);
      char buf[64];
      if (key == "zoom" || key == "scale_min_correction" || key == "scale_max_correction") {
        std::snprintf(buf, sizeof(buf), "%.2fx", v);
      } else if (key == "derivative_cutoff_hz" || key == "adaptive_min_cutoff_hz") {
        std::snprintf(buf, sizeof(buf), "%.1f Hz", v);
      } else if (key == "rotation_max_degrees") {
        std::snprintf(buf, sizeof(buf), "%.0f deg", v);
      } else if (key == "deadzone") {
        std::snprintf(buf, sizeof(buf), "%.3f", v);
      } else {
        std::snprintf(buf, sizeof(buf), "%.1f", v);
      }
      return std::string(buf);
    }
    case SettingValueType::String: {
      const std::string val = get_setting_string(def, key);
      if (key == "maxine_root" && val.empty()) return "Auto-detect";
      if (val == "hard_lock") return "Hard Lock";
      if (val == "none") return "None (Raw)";
      if (val == "capture_current") return "Capture Current Face Size";
      if (val == "upright") return "Upright (0 deg)";
      if (val == "transparent") return "Transparent borders";
      if (val == "source") return "Same as Source";
      if (val == "neutral") return "Neutral";
      if (val == "balanced") return "Balanced";
      if (val == "enhanced_bilateral") return "Enhanced Bilateral";
      if (val == "weighted_landmarks") return "Weighted Rigid Landmarks";
      if (val == "extended_rigid") return "Extended Rigid (17 points)";
      if (val == "return_to_baseline") return "Return to Baseline";
      if (val == "gpu_compute") return "GPU Compute";
      if (val == "gpu_atlas") return "GPU Atlas";
      if (val == "auto") return "Auto";
      if (val == "active_speaker") return "Active Speaker";
      if (val == "full_stabilization") return "Full Stabilization";
      return val;
    }
  }
  return {};
}

} // namespace face_lock
