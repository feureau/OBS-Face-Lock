#include "ui/properties.hpp"

#include <algorithm>

namespace face_lock {
namespace {

const char* text(const char* key, const char* fallback) {
  const char* val = obs_module_text(key);
  return (val && *val) ? val : fallback;
}

void add_string_list_item(obs_property_t* p, const char* label_key, const char* fallback, const char* value) {
  obs_property_list_add_string(p, text(label_key, fallback), value);
}

void set_visible(obs_properties_t* props, const char* name, bool visible) {
  if (obs_property_t* p = obs_properties_get(props, name)) {
    obs_property_set_visible(p, visible);
  }
}

bool on_property_modified(obs_properties_t* props, obs_property_t* property, obs_data_t* settings) {
  const char* prop_name = property ? obs_property_name(property) : nullptr;
  if (prop_name && std::string_view(prop_name) == "stabilization_preset") {
    const StabilizationPreset preset =
        parse_stabilization_preset(obs_data_get_string(settings, "stabilization_preset"));
    if (preset == StabilizationPreset::HardLock) {
      obs_data_set_string(settings, "tracking_mode", "hard_lock");
      obs_data_set_string(settings, "smoothing_algorithm", "none");
      obs_data_set_bool(settings, "adaptive_smoothing", false);
      obs_data_set_bool(settings, "responsive_motion_boost", false);
      obs_data_set_double(settings, "position_smoothing", 0.0);
      obs_data_set_double(settings, "scale_smoothing", 0.0);
      obs_data_set_double(settings, "rotation_smoothing", 0.0);
      obs_data_set_double(settings, "motion_responsiveness", 100.0);
      obs_data_set_double(settings, "derivative_cutoff_hz", 1.0);
    } else if (preset == StabilizationPreset::ResponsiveLock) {
      obs_data_set_string(settings, "tracking_mode", "hard_lock");
      obs_data_set_string(settings, "smoothing_algorithm", "one_euro");
      obs_data_set_bool(settings, "adaptive_smoothing", true);
      obs_data_set_bool(settings, "responsive_motion_boost", true);
      obs_data_set_double(settings, "position_smoothing", 20.0);
      obs_data_set_double(settings, "scale_smoothing", 65.0);
      obs_data_set_double(settings, "rotation_smoothing", 60.0);
      obs_data_set_double(settings, "motion_responsiveness", 100.0);
      obs_data_set_double(settings, "derivative_cutoff_hz", 2.0);
    } else if (preset == StabilizationPreset::BalancedLock) {
      obs_data_set_string(settings, "tracking_mode", "hard_lock");
      obs_data_set_string(settings, "smoothing_algorithm", "one_euro");
      obs_data_set_bool(settings, "adaptive_smoothing", true);
      obs_data_set_bool(settings, "responsive_motion_boost", false);
      obs_data_set_double(settings, "position_smoothing", 20.0);
      obs_data_set_double(settings, "scale_smoothing", 65.0);
      obs_data_set_double(settings, "rotation_smoothing", 60.0);
      obs_data_set_double(settings, "motion_responsiveness", 85.0);
      obs_data_set_double(settings, "derivative_cutoff_hz", 1.0);
    } else if (preset == StabilizationPreset::StableLock) {
      obs_data_set_string(settings, "tracking_mode", "hard_lock");
      obs_data_set_string(settings, "smoothing_algorithm", "one_euro");
      obs_data_set_bool(settings, "adaptive_smoothing", true);
      obs_data_set_bool(settings, "responsive_motion_boost", false);
      obs_data_set_double(settings, "position_smoothing", 40.0);
      obs_data_set_double(settings, "scale_smoothing", 85.0);
      obs_data_set_double(settings, "rotation_smoothing", 85.0);
      obs_data_set_double(settings, "motion_responsiveness", 75.0);
      obs_data_set_double(settings, "derivative_cutoff_hz", 1.0);
    } else if (preset == StabilizationPreset::SmoothFollow) {
      obs_data_set_string(settings, "tracking_mode", "hard_lock");
      obs_data_set_string(settings, "smoothing_algorithm", "one_euro");
      obs_data_set_bool(settings, "adaptive_smoothing", true);
      obs_data_set_bool(settings, "responsive_motion_boost", false);
      obs_data_set_double(settings, "position_smoothing", 85.0);
      obs_data_set_double(settings, "scale_smoothing", 90.0);
      obs_data_set_double(settings, "rotation_smoothing", 90.0);
      obs_data_set_double(settings, "motion_responsiveness", 35.0);
      obs_data_set_double(settings, "derivative_cutoff_hz", 1.0);
    }
  } else if (prop_name &&
             (std::string_view(prop_name) == "smoothing_algorithm" ||
              std::string_view(prop_name) == "adaptive_smoothing" ||
              std::string_view(prop_name) == "responsive_motion_boost" ||
              std::string_view(prop_name) == "position_smoothing" ||
              std::string_view(prop_name) == "scale_smoothing" ||
              std::string_view(prop_name) == "rotation_smoothing" ||
              std::string_view(prop_name) == "motion_responsiveness")) {
    obs_data_set_string(settings, "stabilization_preset", "custom");
  }

  const FilterSettings s = read_filter_settings(settings);

  const bool has_algo = (s.smoothing_algorithm != SmoothingAlgorithm::None &&
                         s.smoothing_algorithm != SmoothingAlgorithm::FixedDiagnostic01Hz);
  set_visible(props, "adaptive_smoothing", s.smoothing_algorithm == SmoothingAlgorithm::OneEuro);
  set_visible(props, "responsive_motion_boost",
              s.smoothing_algorithm == SmoothingAlgorithm::OneEuro && s.adaptive_smoothing);
  set_visible(props, "position_smoothing", has_algo);
  set_visible(props, "scale_smoothing", has_algo);
  set_visible(props, "rotation_smoothing", has_algo);
  set_visible(props, "motion_responsiveness",
              s.smoothing_algorithm == SmoothingAlgorithm::OneEuro && s.adaptive_smoothing);
  set_visible(props, "derivative_cutoff_hz",
              s.smoothing_algorithm == SmoothingAlgorithm::OneEuro && s.adaptive_smoothing);

  const bool adaptive = (s.tracking_mode == TrackingMode::AdaptiveLock);
  const bool smooth = (s.tracking_mode == TrackingMode::SmoothFollow);
  set_visible(props, "adaptive_min_cutoff_hz", adaptive);
  set_visible(props, "adaptive_beta", adaptive);
  set_visible(props, "smooth_response_ms", smooth);
  set_visible(props, "deadzone", adaptive || smooth || has_algo);

  set_visible(props, "scale_reference", s.lock_scale);
  set_visible(props, "target_face_height", s.lock_scale && s.scale_reference == ScaleReference::CustomFaceSize);
  set_visible(props, "scale_min_correction", s.lock_scale);
  set_visible(props, "scale_max_correction", s.lock_scale);

  set_visible(props, "rotation_reference", s.lock_rotation);
  set_visible(props, "rotation_strength", s.lock_rotation);
  set_visible(props, "rotation_max_degrees", s.lock_rotation);

  const bool custom_out = (s.output_resolution == OutputResolutionPreset::Custom);
  set_visible(props, "output_width", custom_out);
  set_visible(props, "output_height", custom_out);

  set_visible(props, "fx_reshape_strength", s.fx_reshape_enabled);
  set_visible(props, "fx_eye_size", s.fx_reshape_enabled && !s.fx_eye_independent);
  set_visible(props, "fx_eye_independent", s.fx_reshape_enabled);
  set_visible(props, "fx_eye_left_size", s.fx_reshape_enabled && s.fx_eye_independent);
  set_visible(props, "fx_eye_right_size", s.fx_reshape_enabled && s.fx_eye_independent);
  set_visible(props, "fx_nose_size", s.fx_reshape_enabled);
  set_visible(props, "fx_nose_width", s.fx_reshape_enabled);
  set_visible(props, "fx_nose_length", s.fx_reshape_enabled);
  set_visible(props, "fx_face_width", s.fx_reshape_enabled);
  set_visible(props, "fx_cheek_width", s.fx_reshape_enabled);
  set_visible(props, "fx_lower_face_width", s.fx_reshape_enabled);

  const bool return_action = (s.lost_face_action == LostFaceAction::ReturnToBaseline);
  set_visible(props, "lost_face_return_ms", return_action);

  set_visible(props, "target_selection", s.multi_person);
  set_visible(props, "max_tracked_people", s.multi_person);

  return true;
}

void migrate_legacy_keys(obs_data_t* data) {
  if (!data) return;
  if (obs_data_has_user_value(data, "lock_face_size") && !obs_data_has_user_value(data, "lock_scale")) {
    obs_data_set_bool(data, "lock_scale", obs_data_get_bool(data, "lock_face_size"));
  }
  if (obs_data_has_user_value(data, "stabilize_rotation") && !obs_data_has_user_value(data, "lock_rotation")) {
    obs_data_set_bool(data, "lock_rotation", obs_data_get_bool(data, "stabilize_rotation"));
  }
}

} // namespace

void populate_filter_defaults(obs_data_t* settings) {
  const FilterSettings def{};
  obs_data_set_default_int(settings, "schema_version", def.schema_version);
  obs_data_set_default_bool(settings, "enabled", def.enabled);
  obs_data_set_default_bool(settings, "lock_position", def.lock_position);
  obs_data_set_default_bool(settings, "lock_scale", def.lock_scale);
  obs_data_set_default_bool(settings, "lock_rotation", def.lock_rotation);
  obs_data_set_default_string(settings, "tracking_mode", to_string(def.tracking_mode));

  obs_data_set_default_double(settings, "adaptive_min_cutoff_hz", def.adaptive_min_cutoff_hz);
  obs_data_set_default_double(settings, "adaptive_beta", def.adaptive_beta);
  obs_data_set_default_int(settings, "smooth_response_ms", def.smooth_response_ms);
  obs_data_set_default_double(settings, "deadzone", def.deadzone);

  obs_data_set_default_string(settings, "stabilization_preset", to_string(def.stabilization_preset));
  obs_data_set_default_string(settings, "smoothing_algorithm", to_string(def.smoothing_algorithm));
  obs_data_set_default_bool(settings, "adaptive_smoothing", def.adaptive_smoothing);
  obs_data_set_default_bool(settings, "responsive_motion_boost", def.responsive_motion_boost);
  obs_data_set_default_double(settings, "position_smoothing", def.position_smoothing * 100.0);
  obs_data_set_default_double(settings, "scale_smoothing", def.scale_smoothing * 100.0);
  obs_data_set_default_double(settings, "rotation_smoothing", def.rotation_smoothing * 100.0);
  obs_data_set_default_double(settings, "motion_responsiveness", def.motion_responsiveness * 100.0);
  obs_data_set_default_double(settings, "derivative_cutoff_hz", def.derivative_cutoff_hz);

  obs_data_set_default_string(settings, "scale_reference", to_string(def.scale_reference));
  obs_data_set_default_double(settings, "target_face_height", def.target_face_height * 100.0);
  obs_data_set_default_double(settings, "scale_min_correction", def.scale_min_correction);
  obs_data_set_default_double(settings, "scale_max_correction", def.scale_max_correction);

  obs_data_set_default_string(settings, "rotation_reference", to_string(def.rotation_reference));
  obs_data_set_default_double(settings, "rotation_strength", def.rotation_strength * 100.0);
  obs_data_set_default_double(settings, "rotation_max_degrees", def.rotation_max_degrees);

  obs_data_set_default_double(settings, "zoom", def.zoom);
  obs_data_set_default_double(settings, "target_x", def.target_x * 100.0);
  obs_data_set_default_double(settings, "target_y", def.target_y * 100.0);
  obs_data_set_default_bool(settings, "mirror_horizontal", def.mirror_horizontal);
  obs_data_set_default_string(settings, "edge_handling", to_string(def.edge_handling));
  obs_data_set_default_string(settings, "output_resolution", to_string(def.output_resolution));
  obs_data_set_default_int(settings, "output_width", def.output_width);
  obs_data_set_default_int(settings, "output_height", def.output_height);

  obs_data_set_default_string(settings, "tracking_anchor", to_string(def.tracking_anchor));
  obs_data_set_default_int(settings, "detection_resolution", def.detection_resolution);
  obs_data_set_default_int(settings, "detection_interval", def.detection_interval);
  obs_data_set_default_int(settings, "landmark_count", def.landmark_count);
  obs_data_set_default_string(settings, "stabilization_geometry", to_string(def.stabilization_geometry));
  obs_data_set_default_bool(settings, "temporal_optimization", def.temporal_optimization);
  obs_data_set_default_bool(settings, "fx_reshape_enabled", def.fx_reshape_enabled);
  obs_data_set_default_double(settings, "fx_reshape_strength", def.fx_reshape_strength * 100.0);
  obs_data_set_default_double(settings, "fx_eye_size", def.fx_eye_size * 100.0);
  obs_data_set_default_bool(settings, "fx_eye_independent", def.fx_eye_independent);
  obs_data_set_default_double(settings, "fx_eye_left_size", def.fx_eye_left_size * 100.0);
  obs_data_set_default_double(settings, "fx_eye_right_size", def.fx_eye_right_size * 100.0);
  obs_data_set_default_double(settings, "fx_nose_size", def.fx_nose_size * 100.0);
  obs_data_set_default_double(settings, "fx_nose_width", def.fx_nose_width * 100.0);
  obs_data_set_default_double(settings, "fx_nose_length", def.fx_nose_length * 100.0);
  obs_data_set_default_double(settings, "fx_face_width", def.fx_face_width * 100.0);
  obs_data_set_default_double(settings, "fx_cheek_width", def.fx_cheek_width * 100.0);
  obs_data_set_default_double(settings, "fx_lower_face_width", def.fx_lower_face_width * 100.0);
  obs_data_set_default_int(settings, "lost_face_hold_ms", def.lost_face_hold_ms);
  obs_data_set_default_string(settings, "lost_face_action", to_string(def.lost_face_action));
  obs_data_set_default_int(settings, "lost_face_return_ms", def.lost_face_return_ms);

  obs_data_set_default_bool(settings, "multi_person", def.multi_person);
  obs_data_set_default_string(settings, "target_selection", to_string(def.target_selection));
  obs_data_set_default_int(settings, "max_tracked_people", def.max_tracked_people);

  obs_data_set_default_bool(settings, "debug_overlay", def.debug_overlay);
  obs_data_set_default_bool(settings, "performance_logging", def.performance_logging);
  obs_data_set_default_bool(settings, "diagnostic_csv_export", def.diagnostic_csv_export);
  obs_data_set_default_string(settings, "diagnostic_mode", to_string(def.diagnostic_mode));
  obs_data_set_default_string(settings, "maxine_root", "");
}

FilterSettings read_filter_settings(obs_data_t* settings) {
  FilterSettings s{};
  if (!settings) {
    return s;
  }
  migrate_legacy_keys(settings);

  s.enabled = obs_data_get_bool(settings, "enabled");
  s.lock_position = obs_data_get_bool(settings, "lock_position");
  s.lock_scale = obs_data_get_bool(settings, "lock_scale");
  s.lock_rotation = obs_data_get_bool(settings, "lock_rotation");
  s.tracking_mode = parse_tracking_mode(obs_data_get_string(settings, "tracking_mode"));

  s.adaptive_min_cutoff_hz = static_cast<float>(obs_data_get_double(settings, "adaptive_min_cutoff_hz"));
  s.adaptive_beta = static_cast<float>(obs_data_get_double(settings, "adaptive_beta"));
  s.smooth_response_ms = static_cast<int>(obs_data_get_int(settings, "smooth_response_ms"));
  s.deadzone = static_cast<float>(obs_data_get_double(settings, "deadzone"));

  s.stabilization_preset = parse_stabilization_preset(obs_data_get_string(settings, "stabilization_preset"));
  s.smoothing_algorithm = parse_smoothing_algorithm(obs_data_get_string(settings, "smoothing_algorithm"));
  s.adaptive_smoothing = obs_data_get_bool(settings, "adaptive_smoothing");
  s.responsive_motion_boost = obs_data_get_bool(settings, "responsive_motion_boost");
  s.position_smoothing = static_cast<float>(obs_data_get_double(settings, "position_smoothing") * 0.01);
  s.scale_smoothing = static_cast<float>(obs_data_get_double(settings, "scale_smoothing") * 0.01);
  s.rotation_smoothing = static_cast<float>(obs_data_get_double(settings, "rotation_smoothing") * 0.01);
  s.motion_responsiveness = static_cast<float>(obs_data_get_double(settings, "motion_responsiveness") * 0.01);
  s.derivative_cutoff_hz = static_cast<float>(obs_data_get_double(settings, "derivative_cutoff_hz"));

  s.scale_reference = parse_scale_reference(obs_data_get_string(settings, "scale_reference"));
  s.target_face_height = static_cast<float>(obs_data_get_double(settings, "target_face_height") * 0.01);
  s.scale_min_correction = static_cast<float>(obs_data_get_double(settings, "scale_min_correction"));
  s.scale_max_correction = static_cast<float>(obs_data_get_double(settings, "scale_max_correction"));

  s.rotation_reference = parse_rotation_reference(obs_data_get_string(settings, "rotation_reference"));
  s.rotation_strength = static_cast<float>(obs_data_get_double(settings, "rotation_strength") * 0.01);
  s.rotation_max_degrees = static_cast<float>(obs_data_get_double(settings, "rotation_max_degrees"));

  s.zoom = static_cast<float>(obs_data_get_double(settings, "zoom"));
  s.target_x = static_cast<float>(obs_data_get_double(settings, "target_x") * 0.01);
  s.target_y = static_cast<float>(obs_data_get_double(settings, "target_y") * 0.01);
  s.mirror_horizontal = obs_data_get_bool(settings, "mirror_horizontal");
  s.edge_handling = parse_edge_handling(obs_data_get_string(settings, "edge_handling"));
  s.output_resolution = parse_output_resolution(obs_data_get_string(settings, "output_resolution"));
  s.output_width = static_cast<int>(obs_data_get_int(settings, "output_width"));
  s.output_height = static_cast<int>(obs_data_get_int(settings, "output_height"));

  s.tracking_anchor = parse_tracking_anchor(obs_data_get_string(settings, "tracking_anchor"));
  s.detection_resolution = static_cast<int>(obs_data_get_int(settings, "detection_resolution"));
  s.detection_interval = static_cast<int>(obs_data_get_int(settings, "detection_interval"));
  s.landmark_count = static_cast<int>(obs_data_get_int(settings, "landmark_count"));
  s.stabilization_geometry = parse_stabilization_geometry(obs_data_get_string(settings, "stabilization_geometry"));
  s.temporal_optimization = obs_data_get_bool(settings, "temporal_optimization");
  s.fx_reshape_enabled = obs_data_get_bool(settings, "fx_reshape_enabled");
  s.fx_reshape_strength = static_cast<float>(obs_data_get_double(settings, "fx_reshape_strength") * 0.01);
  s.fx_eye_size = static_cast<float>(obs_data_get_double(settings, "fx_eye_size") * 0.01);
  s.fx_eye_independent = obs_data_get_bool(settings, "fx_eye_independent");
  s.fx_eye_left_size = static_cast<float>(obs_data_get_double(settings, "fx_eye_left_size") * 0.01);
  s.fx_eye_right_size = static_cast<float>(obs_data_get_double(settings, "fx_eye_right_size") * 0.01);
  s.fx_nose_size = static_cast<float>(obs_data_get_double(settings, "fx_nose_size") * 0.01);
  s.fx_nose_width = static_cast<float>(obs_data_get_double(settings, "fx_nose_width") * 0.01);
  s.fx_nose_length = static_cast<float>(obs_data_get_double(settings, "fx_nose_length") * 0.01);
  s.fx_face_width = static_cast<float>(obs_data_get_double(settings, "fx_face_width") * 0.01);
  s.fx_cheek_width = static_cast<float>(obs_data_get_double(settings, "fx_cheek_width") * 0.01);
  s.fx_lower_face_width = static_cast<float>(obs_data_get_double(settings, "fx_lower_face_width") * 0.01);
  s.lost_face_hold_ms = static_cast<int>(obs_data_get_int(settings, "lost_face_hold_ms"));
  s.lost_face_action = parse_lost_face_action(obs_data_get_string(settings, "lost_face_action"));
  s.lost_face_return_ms = static_cast<int>(obs_data_get_int(settings, "lost_face_return_ms"));

  s.multi_person = obs_data_get_bool(settings, "multi_person");
  s.target_selection = parse_target_selection(obs_data_get_string(settings, "target_selection"));
  s.max_tracked_people = static_cast<int>(obs_data_get_int(settings, "max_tracked_people"));

  s.debug_overlay = obs_data_get_bool(settings, "debug_overlay");
  s.performance_logging = obs_data_get_bool(settings, "performance_logging");
  s.diagnostic_csv_export = obs_data_get_bool(settings, "diagnostic_csv_export");
  s.diagnostic_mode = parse_diagnostic_mode(obs_data_get_string(settings, "diagnostic_mode"));
  if (const char* mr = obs_data_get_string(settings, "maxine_root")) {
    s.maxine_root = mr;
  }

  sanitize_settings(s);
  return s;
}

obs_properties_t* create_filter_properties(const RuntimeStatus& status) {
  obs_properties_t* props = obs_properties_create();

  // 1. Backend Status
  obs_properties_t* backend_grp = obs_properties_create();
  obs_property_t* status_prop = obs_properties_add_text(
      backend_grp, "backend_status", text("FaceLock.BackendStatus", "Status"), OBS_TEXT_INFO);
  obs_property_set_long_description(
      status_prop,
      status.backend_message.empty()
          ? text("FaceLock.BackendStatus.G1Baseline",
                 "Maxine AR SDK not configured (G1 baseline mode)")
          : status.backend_message.c_str());
  obs_properties_add_path(
      backend_grp, "maxine_root",
      text("FaceLock.MaxineRoot", "Maxine AR SDK Root (optional override)"),
      OBS_PATH_DIRECTORY, nullptr, nullptr);
  obs_properties_add_group(props, "group_backend",
                           text("FaceLock.Group.Backend", "Backend Status"),
                           OBS_GROUP_NORMAL, backend_grp);

  // 2. Stabilization
  obs_properties_t* stab_grp = obs_properties_create();
  obs_properties_add_bool(stab_grp, "enabled", text("FaceLock.Enabled", "Enable Face Lock"));
  obs_properties_add_bool(stab_grp, "lock_position", text("FaceLock.LockPosition", "Lock Position"));
  obs_property_t* p_scale = obs_properties_add_bool(
      stab_grp, "lock_scale", text("FaceLock.LockScale", "Lock Scale (Face Size)"));
  obs_property_set_modified_callback(p_scale, on_property_modified);
  obs_property_t* p_rot = obs_properties_add_bool(
      stab_grp, "lock_rotation", text("FaceLock.LockRotation", "Lock Rotation (Head Roll)"));
  obs_property_set_modified_callback(p_rot, on_property_modified);

  obs_property_t* p_preset = obs_properties_add_list(
      stab_grp, "stabilization_preset", text("FaceLock.StabilizationPreset", "Stabilization Preset"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_preset, "FaceLock.Preset.HardLock", "Hard Lock (0% Smoothing)", "hard_lock");
  add_string_list_item(p_preset, "FaceLock.Preset.ResponsiveLock", "Responsive Lock (Low Lag)", "responsive_lock");
  add_string_list_item(p_preset, "FaceLock.Preset.BalancedLock", "Balanced Lock", "balanced_lock");
  add_string_list_item(p_preset, "FaceLock.Preset.StableLock", "Stable Lock", "stable_lock");
  add_string_list_item(p_preset, "FaceLock.Preset.SmoothFollow", "Smooth Follow", "smooth_follow");
  add_string_list_item(p_preset, "FaceLock.Preset.Custom", "Custom", "custom");
  obs_property_set_modified_callback(p_preset, on_property_modified);

  obs_property_t* p_algo = obs_properties_add_list(
      stab_grp, "smoothing_algorithm", text("FaceLock.SmoothingAlgorithm", "Smoothing Algorithm"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_algo, "FaceLock.SmoothingAlgorithm.None", "None (Raw)", "none");
  add_string_list_item(p_algo, "FaceLock.SmoothingAlgorithm.LowPass", "Low-Pass Filter", "low_pass");
  add_string_list_item(p_algo, "FaceLock.SmoothingAlgorithm.OneEuro", "One Euro Filter (Adaptive)", "one_euro");
  add_string_list_item(p_algo, "FaceLock.SmoothingAlgorithm.Fixed01Hz", "Diagnostic Fixed 0.1 Hz", "fixed_01hz");
  obs_property_set_modified_callback(p_algo, on_property_modified);

  obs_property_t* p_adapt = obs_properties_add_bool(
      stab_grp, "adaptive_smoothing", text("FaceLock.AdaptiveSmoothing", "Adaptive Smoothing"));
  obs_property_set_modified_callback(p_adapt, on_property_modified);

  obs_property_t* p_boost = obs_properties_add_bool(
      stab_grp, "responsive_motion_boost",
      text("FaceLock.ResponsiveMotionBoost", "Adaptive Motion Boost (Fast Attack)"));
  obs_property_set_modified_callback(p_boost, on_property_modified);

  obs_property_t* p_pos_sm = obs_properties_add_float_slider(
      stab_grp, "position_smoothing", text("FaceLock.PositionSmoothing", "Position Smoothing (%)"),
      0.0, 100.0, 1.0);
  obs_property_set_modified_callback(p_pos_sm, on_property_modified);
  obs_property_t* p_scl_sm = obs_properties_add_float_slider(
      stab_grp, "scale_smoothing", text("FaceLock.ScaleSmoothing", "Scale Smoothing (%)"),
      0.0, 100.0, 1.0);
  obs_property_set_modified_callback(p_scl_sm, on_property_modified);
  obs_property_t* p_rot_sm = obs_properties_add_float_slider(
      stab_grp, "rotation_smoothing", text("FaceLock.RotationSmoothing", "Rotation Smoothing (%)"),
      0.0, 100.0, 1.0);
  obs_property_set_modified_callback(p_rot_sm, on_property_modified);
  obs_property_t* p_resp = obs_properties_add_float_slider(
      stab_grp, "motion_responsiveness", text("FaceLock.MotionResponsiveness", "Motion Responsiveness (%)"),
      0.0, 100.0, 1.0);
  obs_property_set_modified_callback(p_resp, on_property_modified);
  obs_properties_add_float_slider(stab_grp, "derivative_cutoff_hz",
                                  text("FaceLock.DerivativeCutoff", "Derivative Cutoff (Hz)"),
                                  0.2, 10.0, 0.1);

  obs_property_t* p_mode = obs_properties_add_list(
      stab_grp, "tracking_mode", text("FaceLock.TrackingMode", "Tracking Mode"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_mode, "FaceLock.TrackingMode.HardLock", "Hard Lock (Same-Frame, Zero Smoothing)", "hard_lock");
  add_string_list_item(p_mode, "FaceLock.TrackingMode.AdaptiveLock", "Adaptive Lock (One Euro Filter)", "adaptive_lock");
  add_string_list_item(p_mode, "FaceLock.TrackingMode.SmoothFollow", "Smooth Follow (Damped Spring)", "smooth_follow");
  obs_property_set_modified_callback(p_mode, on_property_modified);

  obs_properties_add_float_slider(stab_grp, "adaptive_min_cutoff_hz",
                                  text("FaceLock.AdaptiveMinCutoff", "Adaptive Min Cutoff (Hz)"),
                                  0.1, 15.0, 0.1);
  obs_properties_add_float_slider(stab_grp, "adaptive_beta",
                                  text("FaceLock.AdaptiveBeta", "Adaptive Speed Beta"),
                                  0.0, 25.0, 0.1);
  obs_properties_add_int_slider(stab_grp, "smooth_response_ms",
                                text("FaceLock.SmoothResponseMs", "Smooth Response Time (ms)"),
                                20, 1500, 10);
  obs_properties_add_float_slider(stab_grp, "deadzone",
                                  text("FaceLock.Deadzone", "Deadzone (Fraction of Frame)"),
                                  0.0, 0.10, 0.002);

  obs_property_t* p_scale_ref = obs_properties_add_list(
      stab_grp, "scale_reference", text("FaceLock.ScaleReference", "Scale Reference"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_scale_ref, "FaceLock.ScaleReference.CaptureCurrent", "Capture Current Face Size", "capture_current");
  add_string_list_item(p_scale_ref, "FaceLock.ScaleReference.CustomFaceSize", "Custom Face Height", "custom_face_size");
  obs_property_set_modified_callback(p_scale_ref, on_property_modified);

  obs_properties_add_float_slider(stab_grp, "target_face_height",
                                  text("FaceLock.TargetFaceHeight", "Target Face Height (%)"),
                                  5.0, 90.0, 1.0);
  obs_properties_add_float_slider(stab_grp, "scale_min_correction",
                                  text("FaceLock.ScaleMinCorrection", "Min Scale Correction"),
                                  0.1, 1.0, 0.05);
  obs_properties_add_float_slider(stab_grp, "scale_max_correction",
                                  text("FaceLock.ScaleMaxCorrection", "Max Scale Correction"),
                                  1.0, 5.0, 0.05);

  obs_property_t* p_rot_ref = obs_properties_add_list(
      stab_grp, "rotation_reference", text("FaceLock.RotationReference", "Rotation Reference"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_rot_ref, "FaceLock.RotationReference.Upright", "Upright (0 deg)", "upright");
  add_string_list_item(p_rot_ref, "FaceLock.RotationReference.CaptureCurrent", "Capture Current Angle", "capture_current");
  obs_properties_add_float_slider(stab_grp, "rotation_strength",
                                  text("FaceLock.RotationStrength", "Rotation Strength (%)"),
                                  0.0, 100.0, 1.0);
  obs_properties_add_float_slider(stab_grp, "rotation_max_degrees",
                                  text("FaceLock.RotationMaxDegrees", "Max Roll Correction (deg)"),
                                  0.0, 180.0, 1.0);

  obs_properties_add_group(props, "group_stabilization",
                           text("FaceLock.Group.Stabilization", "Stabilization"),
                           OBS_GROUP_NORMAL, stab_grp);

  // 3. Framing & Output
  obs_properties_t* frame_grp = obs_properties_create();
  obs_properties_add_float_slider(frame_grp, "zoom", text("FaceLock.Zoom", "Manual Zoom"),
                                  1.0, 4.0, 0.01);
  obs_properties_add_float_slider(frame_grp, "target_x", text("FaceLock.TargetX", "Target X (%)"),
                                  0.0, 100.0, 0.5);
  obs_properties_add_float_slider(frame_grp, "target_y", text("FaceLock.TargetY", "Target Y (%)"),
                                  0.0, 100.0, 0.5);
  obs_properties_add_bool(frame_grp, "mirror_horizontal",
                          text("FaceLock.MirrorHorizontal", "Mirror horizontally"));

  obs_property_t* p_edge = obs_properties_add_list(
      frame_grp, "edge_handling", text("FaceLock.EdgeHandling", "Edge Handling"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_edge, "FaceLock.EdgeHandling.Transparent", "Transparent borders", "transparent");
  add_string_list_item(p_edge, "FaceLock.EdgeHandling.Black", "Black borders", "black");
  add_string_list_item(p_edge, "FaceLock.EdgeHandling.Clamp", "Clamp to source", "clamp");
  obs_property_set_long_description(
      p_edge,
      text("FaceLock.EdgeHandling.Clamp.Tooltip",
           "Keeps the viewport inside the source image. At 1.00x zoom with matching aspect ratio, clamping allows zero translation."));

  obs_property_t* p_out_res = obs_properties_add_list(
      frame_grp, "output_resolution", text("FaceLock.OutputResolution", "Output Resolution"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_out_res, "FaceLock.OutputResolution.Source", "Same as Source", "source");
  add_string_list_item(p_out_res, "FaceLock.OutputResolution.1080p", "1920x1080 (1080p)", "1080p");
  add_string_list_item(p_out_res, "FaceLock.OutputResolution.1440p", "2560x1440 (1440p)", "1440p");
  add_string_list_item(p_out_res, "FaceLock.OutputResolution.2160p", "3840x2160 (4K)", "2160p");
  add_string_list_item(p_out_res, "FaceLock.OutputResolution.Vertical1080", "1080x1920 (Vertical)", "vertical_1080");
  add_string_list_item(p_out_res, "FaceLock.OutputResolution.Custom", "Custom", "custom");
  obs_property_set_modified_callback(p_out_res, on_property_modified);

  obs_properties_add_int(frame_grp, "output_width", text("FaceLock.OutputWidth", "Custom Output Width"), 16, 7680, 2);
  obs_properties_add_int(frame_grp, "output_height", text("FaceLock.OutputHeight", "Custom Output Height"), 16, 7680, 2);

  obs_properties_add_group(props, "group_framing",
                           text("FaceLock.Group.Framing", "Framing & Output"),
                           OBS_GROUP_NORMAL, frame_grp);

  // 3b. Facial Reshaping (FX1 - FX3)
  obs_properties_t* fx_grp = obs_properties_create();
  obs_property_t* p_fx_en = obs_properties_add_bool(
      fx_grp, "fx_reshape_enabled", text("FaceLock.FxReshapeEnabled", "Enable Facial Reshaping"));
  obs_property_set_modified_callback(p_fx_en, on_property_modified);

  obs_properties_add_float_slider(fx_grp, "fx_reshape_strength",
                                  text("FaceLock.FxReshapeStrength", "Master Reshaping Strength (%)"),
                                  0.0, 100.0, 1.0);
  obs_properties_add_float_slider(fx_grp, "fx_eye_size",
                                  text("FaceLock.FxEyeSize", "Eye Size (%)"),
                                  -100.0, 100.0, 1.0);
  obs_property_t* p_eye_ind = obs_properties_add_bool(
      fx_grp, "fx_eye_independent", text("FaceLock.FxEyeIndependent", "Independent Eye Adjustment"));
  obs_property_set_modified_callback(p_eye_ind, on_property_modified);

  obs_properties_add_float_slider(fx_grp, "fx_eye_left_size",
                                  text("FaceLock.FxEyeLeftSize", "Left Eye Size (%)"),
                                  -100.0, 100.0, 1.0);
  obs_properties_add_float_slider(fx_grp, "fx_eye_right_size",
                                  text("FaceLock.FxEyeRightSize", "Right Eye Size (%)"),
                                  -100.0, 100.0, 1.0);
  obs_properties_add_float_slider(fx_grp, "fx_nose_size",
                                  text("FaceLock.FxNoseSize", "Nose Size (%)"),
                                  -100.0, 100.0, 1.0);
  obs_properties_add_float_slider(fx_grp, "fx_nose_width",
                                  text("FaceLock.FxNoseWidth", "Nose Width (%)"),
                                  -100.0, 100.0, 1.0);
  obs_properties_add_float_slider(fx_grp, "fx_nose_length",
                                  text("FaceLock.FxNoseLength", "Nose Length (%)"),
                                  -100.0, 100.0, 1.0);
  obs_properties_add_float_slider(fx_grp, "fx_face_width",
                                  text("FaceLock.FxFaceWidth", "Face Width (%)"),
                                  -100.0, 100.0, 1.0);
  obs_properties_add_float_slider(fx_grp, "fx_cheek_width",
                                  text("FaceLock.FxCheekWidth", "Cheek Width (%)"),
                                  -100.0, 100.0, 1.0);
  obs_properties_add_float_slider(fx_grp, "fx_lower_face_width",
                                  text("FaceLock.FxLowerFaceWidth", "Lower Face Width (%)"),
                                  -100.0, 100.0, 1.0);
  obs_properties_add_group(props, "group_facial_reshaping",
                           text("FaceLock.Group.FacialReshaping", "Facial Reshaping"),
                           OBS_GROUP_NORMAL, fx_grp);

  // 4. Tracking Quality & Lost Face
  obs_properties_t* qual_grp = obs_properties_create();
  obs_property_t* p_anchor = obs_properties_add_list(
      qual_grp, "tracking_anchor", text("FaceLock.TrackingAnchor", "Facial Anchor"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_anchor, "FaceLock.TrackingAnchor.WeightedLandmarks", "Weighted Rigid Landmarks (Default)", "weighted_landmarks");
  add_string_list_item(p_anchor, "FaceLock.TrackingAnchor.NoseBridge", "Nose Bridge", "nose_bridge");
  add_string_list_item(p_anchor, "FaceLock.TrackingAnchor.EyeMidpoint", "Eye Midpoint", "eye_midpoint");
  add_string_list_item(p_anchor, "FaceLock.TrackingAnchor.BoundingBoxCenter", "Bounding Box Center", "bounding_box_center");

  obs_property_t* p_det_res = obs_properties_add_list(
      qual_grp, "detection_resolution", text("FaceLock.DetectionResolution", "Detection Resolution (Long Edge)"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
  obs_property_list_add_int(p_det_res, "320 px", 320);
  obs_property_list_add_int(p_det_res, "640 px (Default)", 640);
  obs_property_list_add_int(p_det_res, "960 px", 960);
  obs_property_list_add_int(p_det_res, "1280 px", 1280);
  obs_property_list_add_int(p_det_res, "Native", 0);

  obs_properties_add_int_slider(qual_grp, "detection_interval",
                                text("FaceLock.DetectionInterval", "Detection Interval (Frames)"),
                                1, 10, 1);

  obs_property_t* p_lm = obs_properties_add_list(
      qual_grp, "landmark_count", text("FaceLock.LandmarkCount", "Landmark Model"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
  obs_property_list_add_int(p_lm, text("FaceLock.LandmarkModel.68", "68 points (Performance)"), 68);
  obs_property_list_add_int(p_lm, text("FaceLock.LandmarkModel.126", "126 points (High Detail)"), 126);

  obs_property_t* p_geom = obs_properties_add_list(
      qual_grp, "stabilization_geometry", text("FaceLock.StabilizationGeometry", "Stabilization Geometry"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_geom, "FaceLock.StabilizationGeometry.Rigid10", "Rigid (10 points)", "rigid_10");
  add_string_list_item(p_geom, "FaceLock.StabilizationGeometry.ExtendedRigid", "Extended Rigid (17 points)", "extended_rigid");
  add_string_list_item(p_geom, "FaceLock.StabilizationGeometry.AdaptiveFullFace", "Adaptive Full Face", "adaptive_full_face");
  add_string_list_item(p_geom, "FaceLock.StabilizationGeometry.FullFaceExperimental", "Full Face (Experimental)", "full_face_experimental");

  obs_properties_add_bool(qual_grp, "temporal_optimization",
                          text("FaceLock.TemporalOptimization", "Maxine Temporal Optimization"));
  obs_properties_add_int_slider(qual_grp, "lost_face_hold_ms",
                                text("FaceLock.LostFaceHoldMs", "Lost Face Hold (ms)"),
                                0, 5000, 50);

  obs_property_t* p_lost_act = obs_properties_add_list(
      qual_grp, "lost_face_action", text("FaceLock.LostFaceAction", "After Hold Expires"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_lost_act, "FaceLock.LostFaceAction.ReturnToBaseline", "Return to Baseline", "return_to_baseline");
  add_string_list_item(p_lost_act, "FaceLock.LostFaceAction.HoldForever", "Hold Last Position", "hold_forever");
  obs_property_set_modified_callback(p_lost_act, on_property_modified);

  obs_properties_add_int_slider(qual_grp, "lost_face_return_ms",
                                text("FaceLock.LostFaceReturnMs", "Return Duration (ms)"),
                                0, 2000, 50);

  obs_properties_add_group(props, "group_quality",
                           text("FaceLock.Group.TrackingQuality", "Tracking Quality & Lost Face"),
                           OBS_GROUP_NORMAL, qual_grp);

  // 5. Multi-Person & Active Speaker (G4)
  obs_properties_t* multi_grp = obs_properties_create();
  obs_property_t* p_multi = obs_properties_add_bool(
      multi_grp, "multi_person", text("FaceLock.MultiPerson", "Enable Multi-Person Tracking"));
  obs_property_set_modified_callback(p_multi, on_property_modified);

  obs_property_t* p_sel = obs_properties_add_list(
      multi_grp, "target_selection", text("FaceLock.TargetSelection", "Target Selection"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_sel, "FaceLock.TargetSelection.ActiveSpeaker", "Active Speaker (NVIDIA AI)", "active_speaker");
  add_string_list_item(p_sel, "FaceLock.TargetSelection.Manual", "Manual Track ID", "manual");
  add_string_list_item(p_sel, "FaceLock.TargetSelection.LargestFace", "Largest Face", "largest_face");
  add_string_list_item(p_sel, "FaceLock.TargetSelection.ClosestToCenter", "Closest to Center", "closest_to_center");
  add_string_list_item(p_sel, "FaceLock.TargetSelection.Leftmost", "Leftmost Face", "leftmost");
  add_string_list_item(p_sel, "FaceLock.TargetSelection.Rightmost", "Rightmost Face", "rightmost");

  obs_properties_add_int_slider(multi_grp, "max_tracked_people",
                                text("FaceLock.MaxTrackedPeople", "Max Tracked People"),
                                2, 8, 1);

  obs_properties_add_group(props, "group_multi",
                           text("FaceLock.Group.MultiPerson", "Multi-Person & Active Speaker (Gate G4)"),
                           OBS_GROUP_NORMAL, multi_grp);

  // 6. Diagnostics
  obs_properties_t* diag_grp = obs_properties_create();
  obs_property_t* p_diag = obs_properties_add_list(
      diag_grp, "diagnostic_mode", text("FaceLock.DiagnosticMode", "Diagnostic Mode"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_diag, "FaceLock.DiagnosticMode.FullStabilization",
                       "Full Stabilization (Normal)", "full_stabilization");
  add_string_list_item(p_diag, "FaceLock.DiagnosticMode.NativePassthrough",
                       "Native OBS Passthrough", "native_passthrough");
  add_string_list_item(p_diag, "FaceLock.DiagnosticMode.CapturedPassthrough",
                       "Captured Texture Passthrough", "captured_passthrough");
  add_string_list_item(p_diag, "FaceLock.DiagnosticMode.DownscaledPreview",
                       "Downscaled Inference Input Preview", "downscaled_preview");
  add_string_list_item(p_diag, "FaceLock.DiagnosticMode.ForcedTranslation200",
                       "Forced +200 px Horizontal Shift", "forced_translation_200px");
  add_string_list_item(p_diag, "FaceLock.DiagnosticMode.LandmarkOverlay",
                       "Face Box & Landmark Overlay (Unstabilized)", "landmark_overlay");
  add_string_list_item(p_diag, "FaceLock.DiagnosticMode.AnchorOverlay",
                       "Anchor & Target Overlay (Unstabilized)", "anchor_overlay");
  obs_properties_add_bool(diag_grp, "debug_overlay",
                          text("FaceLock.DebugOverlay", "Show Debug Overlay"));
  obs_properties_add_bool(diag_grp, "performance_logging",
                          text("FaceLock.PerformanceLogging", "Enable Detailed Diagnostics Logging"));
  obs_properties_add_bool(diag_grp, "diagnostic_csv_export",
                          text("FaceLock.DiagnosticCsvExport", "Export Telemetry CSV (%TEMP%/obs-face-lock-diag.csv)"));
  obs_properties_add_group(props, "group_diagnostics",
                           text("FaceLock.Group.Diagnostics", "Diagnostics"),
                           OBS_GROUP_NORMAL, diag_grp);

  return props;
}

} // namespace face_lock
