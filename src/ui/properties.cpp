#include "ui/properties.hpp"

#include "filter/settings-registry.hpp"
#include "presets/configuration-preset.hpp"
#ifdef FACE_LOCK_ENABLE_QT_COMPACT_UI
#include "ui/compact-reset-layout.hpp"
#include "ui/preset-file-dialogs.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace face_lock {
namespace {

enum class ConfigStatus {
  Unsaved,
  Loaded,
  Saved,
  Modified,
};

struct FilterInstanceUiState {
  FilterSettings settings{};
  std::string config_name = "Unsaved Configuration";
  ConfigStatus status = ConfigStatus::Unsaved;
  FilterSettings baseline_settings{};
  bool has_baseline = false;
  FilterSettings undo_settings{};
  std::string undo_config_name;
  bool has_undo_import = false;
};

std::mutex g_instance_mutex;
std::unordered_map<uint64_t, FilterInstanceUiState> g_instance_states;
std::atomic<uint64_t> g_next_instance_id{1};

const char* config_status_label(ConfigStatus st) {
  switch (st) {
    case ConfigStatus::Unsaved: return "Unsaved Configuration";
    case ConfigStatus::Loaded: return "Loaded";
    case ConfigStatus::Saved: return "Saved";
    case ConfigStatus::Modified: return "Modified";
  }
  return "Unsaved Configuration";
}

const char* text(const char* key, const char* fallback) {
  const char* val = obs_module_text(key);
  return (val && *val && std::string_view(val) != key) ? val : fallback;
}

std::string wrap_reset_tooltip(const std::string& visible_tip,
                               uint64_t instance_id,
                               std::string_view btn_id) {
  std::string out = "<span>";
  for (char c : visible_tip) {
    if (c == '&') out += "&amp;";
    else if (c == '<') out += "&lt;";
    else if (c == '>') out += "&gt;";
    else out.push_back(c);
  }
  out += "<!--fl:inst=" + std::to_string(instance_id) + ";id=";
  out.append(btn_id);
  out += "--></span>";
  return out;
}

void add_string_list_item(obs_property_t* p, const char* label_key, const char* fallback, const char* value) {
  obs_property_list_add_string(p, text(label_key, fallback), value);
}

bool set_visible(obs_properties_t* props, const char* name, bool visible) {
  if (obs_property_t* p = obs_properties_get(props, name)) {
    const bool was_visible = obs_property_visible(p);
    if (was_visible != visible) {
      obs_property_set_visible(p, visible);
      return true;
    }
  }
  return false;
}

bool set_prop_visible(obs_properties_t* props, std::string_view key, bool visible) {
  std::string key_str(key);
  bool changed = set_visible(props, key_str.c_str(), visible);
  if (const SettingDescriptor* desc = find_setting_descriptor(key)) {
    std::string btn_str(desc->reset_button_id);
    if (set_visible(props, btn_str.c_str(), visible)) {
      changed = true;
    }
  }
  return changed;
}

void write_setting_to_obs(obs_data_t* data, std::string_view key, const FilterSettings& s, bool as_default) {
  if (!data) return;
  const SettingDescriptor* desc = find_setting_descriptor(key);
  if (!desc) return;
  std::string key_str(key);
  const char* k = key_str.c_str();
  switch (desc->value_type) {
    case SettingValueType::Bool: {
      const bool v = get_setting_bool(s, key);
      if (as_default) obs_data_set_default_bool(data, k, v);
      else obs_data_set_bool(data, k, v);
      break;
    }
    case SettingValueType::Int: {
      const int v = get_setting_int(s, key);
      if (as_default) obs_data_set_default_int(data, k, v);
      else obs_data_set_int(data, k, v);
      break;
    }
    case SettingValueType::FloatPct:
    case SettingValueType::FloatRaw: {
      const double v = get_setting_double(s, key);
      if (as_default) obs_data_set_default_double(data, k, v);
      else obs_data_set_double(data, k, v);
      break;
    }
    case SettingValueType::String: {
      const std::string v = get_setting_string(s, key);
      if (as_default) obs_data_set_default_string(data, k, v.c_str());
      else obs_data_set_string(data, k, v.c_str());
      break;
    }
  }
}

void read_setting_from_obs(obs_data_t* data, std::string_view key, FilterSettings& s) {
  if (!data) return;
  const SettingDescriptor* desc = find_setting_descriptor(key);
  if (!desc) return;
  std::string key_str(key);
  const char* k = key_str.c_str();
  if (!obs_data_has_user_value(data, k) && !obs_data_has_default_value(data, k)) {
    return;
  }
  switch (desc->value_type) {
    case SettingValueType::Bool:
      set_setting_bool(s, key, obs_data_get_bool(data, k));
      break;
    case SettingValueType::Int:
      set_setting_int(s, key, static_cast<int>(obs_data_get_int(data, k)));
      break;
    case SettingValueType::FloatPct:
    case SettingValueType::FloatRaw:
      set_setting_double(s, key, obs_data_get_double(data, k));
      break;
    case SettingValueType::String:
      if (const char* str = obs_data_get_string(data, k)) {
        set_setting_string(s, key, str);
      }
      break;
  }
}

void refresh_reset_icon_state(obs_properties_t* props, const FilterSettings& settings) {
#ifdef FACE_LOCK_ENABLE_QT_COMPACT_UI
  auto* instance_id = static_cast<const uint64_t*>(obs_properties_get_param(props));
  if (instance_id && *instance_id) {
    // OBS can rebuild the properties view before the video thread applies the update.
    update_filter_instance_settings(*instance_id, settings);
    notify_compact_reset_settings_changed(*instance_id);
  }
#else
  (void)props;
  (void)settings;
#endif
}

bool update_property_visibility(obs_properties_t* props, const FilterSettings& s) {
  if (!props) return false;
  bool changed = false;

  const bool has_algo = (s.smoothing_algorithm != SmoothingAlgorithm::None &&
                         s.smoothing_algorithm != SmoothingAlgorithm::FixedDiagnostic01Hz);
  changed |= set_prop_visible(props, "adaptive_smoothing", s.smoothing_algorithm == SmoothingAlgorithm::OneEuro);
  changed |= set_prop_visible(props, "responsive_motion_boost",
                              s.smoothing_algorithm == SmoothingAlgorithm::OneEuro && s.adaptive_smoothing);
  changed |= set_prop_visible(props, "position_smoothing", has_algo);
  changed |= set_prop_visible(props, "scale_smoothing", has_algo);
  changed |= set_prop_visible(props, "rotation_smoothing", has_algo);
  changed |= set_prop_visible(props, "motion_responsiveness",
                              s.smoothing_algorithm == SmoothingAlgorithm::OneEuro && s.adaptive_smoothing);
  changed |= set_prop_visible(props, "derivative_cutoff_hz",
                              s.smoothing_algorithm == SmoothingAlgorithm::OneEuro && s.adaptive_smoothing);

  const bool adaptive = (s.tracking_mode == TrackingMode::AdaptiveLock);
  const bool smooth = (s.tracking_mode == TrackingMode::SmoothFollow);
  changed |= set_prop_visible(props, "adaptive_min_cutoff_hz", adaptive);
  changed |= set_prop_visible(props, "adaptive_beta", adaptive);
  changed |= set_prop_visible(props, "smooth_response_ms", smooth);
  changed |= set_prop_visible(props, "deadzone", adaptive || smooth || has_algo);

  changed |= set_prop_visible(props, "scale_reference", s.lock_scale);
  changed |= set_prop_visible(props, "target_face_height",
                              s.lock_scale && s.scale_reference == ScaleReference::CustomFaceSize);
  changed |= set_prop_visible(props, "scale_min_correction", s.lock_scale);
  changed |= set_prop_visible(props, "scale_max_correction", s.lock_scale);

  changed |= set_prop_visible(props, "rotation_reference", s.lock_rotation);
  changed |= set_prop_visible(props, "rotation_strength", s.lock_rotation);
  changed |= set_prop_visible(props, "rotation_max_degrees", s.lock_rotation);

  const bool custom_out = (s.output_resolution == OutputResolutionPreset::Custom);
  changed |= set_prop_visible(props, "output_width", custom_out);
  changed |= set_prop_visible(props, "output_height", custom_out);

  // Group resets remain visible even when Facial Reshaping or Beauty is disabled.
  changed |= set_visible(props, "reset_group_facial_reshaping", true);
  changed |= set_visible(props, "reset_group_beauty", true);

  changed |= set_prop_visible(props, "fx_reshape_preset", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_reshape_strength", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_eye_size", s.fx_reshape_enabled && !s.fx_eye_independent);
  changed |= set_prop_visible(props, "fx_eye_independent", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_eye_left_size", s.fx_reshape_enabled && s.fx_eye_independent);
  changed |= set_prop_visible(props, "fx_eye_right_size", s.fx_reshape_enabled && s.fx_eye_independent);
  changed |= set_prop_visible(props, "fx_eye_spacing", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_eye_vertical", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_eye_width", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_eye_height", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_eye_tilt", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_nose_size", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_nose_width", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_nose_length", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_face_width", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_cheek_width", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_lower_face_width", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_jaw_width", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_jaw_shape", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_chin_length", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_chin_width", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_lip_size", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_lip_thickness", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_mouth_width", s.fx_reshape_enabled);
  changed |= set_prop_visible(props, "fx_cheekbone_width", s.fx_reshape_enabled);

  changed |= set_visible(props, "reset_subgroup_fx_eyes", s.fx_reshape_enabled);
  changed |= set_visible(props, "reset_subgroup_fx_nose", s.fx_reshape_enabled);
  changed |= set_visible(props, "reset_subgroup_fx_face_shape", s.fx_reshape_enabled);
  changed |= set_visible(props, "reset_subgroup_fx_jaw_chin", s.fx_reshape_enabled);
  changed |= set_visible(props, "reset_subgroup_fx_lips_mouth", s.fx_reshape_enabled);

  changed |= set_prop_visible(props, "beauty_preset", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_master_strength", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_quality", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_filter_algorithm", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_mask_width", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_mask_top", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_skin_smoothing", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_detail_preservation", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_blemish_softening", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_skin_brightness", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_skin_warmth", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_skin_saturation", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_tone_evenness", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_under_eye", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_shine_reduction", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_eye_brightening", s.beauty_enabled);
  changed |= set_prop_visible(props, "beauty_teeth_whitening", s.beauty_enabled);

  changed |= set_visible(props, "reset_subgroup_beauty_quality", s.beauty_enabled);
  changed |= set_visible(props, "reset_subgroup_beauty_skin_texture", s.beauty_enabled);
  changed |= set_visible(props, "reset_subgroup_beauty_skin_tone", s.beauty_enabled);
  changed |= set_visible(props, "reset_subgroup_beauty_retouching", s.beauty_enabled);

  const bool return_action = (s.lost_face_action == LostFaceAction::ReturnToBaseline);
  changed |= set_prop_visible(props, "lost_face_return_ms", return_action);

  changed |= set_prop_visible(props, "target_selection", s.multi_person);
  changed |= set_prop_visible(props, "max_tracked_people", s.multi_person);
  return changed;
}

bool on_property_modified(obs_properties_t* props, obs_property_t* property, obs_data_t* settings) {
  const char* prop_name = property ? obs_property_name(property) : nullptr;
  FilterSettings s = read_filter_settings(settings);
  bool needs_refresh = false;

  if (prop_name) {
    const std::string_view pname(prop_name);
    if (pname == "stabilization_preset") {
      if (s.stabilization_preset != StabilizationPreset::Custom) {
        apply_stabilization_preset(s, s.stabilization_preset);
        for (const auto& d : all_setting_descriptors()) {
          if (d.preset_domain == PresetDomain::Stabilization) {
            write_setting_to_obs(settings, d.key, s, false);
          }
        }
        needs_refresh = true;
      }
    } else if (pname == "fx_reshape_preset") {
      if (s.fx_reshape_preset != ReshapingPreset::Custom) {
        apply_reshaping_preset(s, s.fx_reshape_preset);
        for (const auto& d : all_setting_descriptors()) {
          if (d.preset_domain == PresetDomain::Reshaping) {
            write_setting_to_obs(settings, d.key, s, false);
          }
        }
        needs_refresh = true;
      }
    } else if (pname == "beauty_preset") {
      if (s.beauty_preset != BeautyPreset::Custom) {
        apply_beauty_preset(s, s.beauty_preset);
        for (const auto& d : all_setting_descriptors()) {
          if (d.preset_domain == PresetDomain::Beauty) {
            write_setting_to_obs(settings, d.key, s, false);
          }
        }
        needs_refresh = true;
      }
    } else if (const SettingDescriptor* desc = find_setting_descriptor(pname)) {
      if (desc->preset_domain != PresetDomain::None && !desc->is_preset_selector) {
        const auto* instance_id = static_cast<const uint64_t*>(obs_properties_get_param(props));
        const uint64_t iid = instance_id ? *instance_id : 0;
        std::string_view preset_key;
        std::string prev_preset;
        std::string next_preset;
        if (desc->preset_domain == PresetDomain::Stabilization) {
          preset_key = "stabilization_preset";
          prev_preset = to_string(s.stabilization_preset);
        } else if (desc->preset_domain == PresetDomain::Reshaping) {
          preset_key = "fx_reshape_preset";
          prev_preset = to_string(s.fx_reshape_preset);
        } else if (desc->preset_domain == PresetDomain::Beauty) {
          preset_key = "beauty_preset";
          prev_preset = to_string(s.beauty_preset);
        }

        sync_preset_after_property_change(s, pname);

        if (desc->preset_domain == PresetDomain::Stabilization) {
          next_preset = to_string(s.stabilization_preset);
        } else if (desc->preset_domain == PresetDomain::Reshaping) {
          next_preset = to_string(s.fx_reshape_preset);
        } else if (desc->preset_domain == PresetDomain::Beauty) {
          next_preset = to_string(s.beauty_preset);
        }

        if (!preset_key.empty() && prev_preset != next_preset) {
          write_setting_to_obs(settings, preset_key, s, false);
#ifdef FACE_LOCK_ENABLE_QT_COMPACT_UI
          if (!sync_preset_combobox_in_place(iid, preset_key, next_preset)) {
            needs_refresh = true;
          }
#else
          (void)iid;
          needs_refresh = true;
#endif
        }
      }
    }
  }

  const bool vis_changed = update_property_visibility(props, s);
  refresh_reset_icon_state(props, s);
  return needs_refresh || vis_changed;
}

bool on_reset_button_clicked(obs_properties_t* props, obs_property_t* property, void* data) {
  auto* src = static_cast<obs_source_t*>(data);
  if (!src || !property) return false;
  const char* btn_name = obs_property_name(property);
  if (!btn_name) return false;

  obs_data_t* st = obs_source_get_settings(src);
  if (!st) return false;

  FilterSettings s = read_filter_settings(st);
  std::vector<std::string_view> modified;
  const std::string_view btn_id(btn_name);

  if (btn_id == "reset_all_settings") {
    reset_all_settings(s, &modified);
  } else if (const GroupResetDescriptor* grp = find_group_by_reset_button(btn_id)) {
    reset_group(s, grp->group, &modified);
  } else if (const SubgroupResetDescriptor* subgrp = find_subgroup_by_reset_button(btn_id)) {
    reset_subgroup(s, subgrp->subgroup, &modified);
  } else if (const SettingDescriptor* desc = find_setting_by_reset_button(btn_id)) {
    reset_setting(s, desc->key, &modified);
  } else {
    obs_data_release(st);
    return false;
  }

  for (std::string_view k : modified) {
    write_setting_to_obs(st, k, s, false);
  }
  obs_source_update(src, st);
  update_property_visibility(props, s);
  refresh_reset_icon_state(props, s);
  obs_data_release(st);
  return true;
}

bool on_export_preset_clicked(obs_properties_t* props, obs_property_t*, void* data) {
  auto* src = static_cast<obs_source_t*>(data);
  if (!src) return false;
  obs_data_t* st = obs_source_get_settings(src);
  if (!st) return false;

  const FilterSettings current = read_filter_settings(st);
  obs_data_release(st);

  const auto* instance_id_ptr = static_cast<const uint64_t*>(obs_properties_get_param(props));
  const uint64_t iid = instance_id_ptr ? *instance_id_ptr : 0;

  std::string suggested_name = "Face Lock Preset";
  {
    std::lock_guard<std::mutex> lock(g_instance_mutex);
    auto it = g_instance_states.find(iid);
    if (it != g_instance_states.end() && !it->second.config_name.empty()) {
      suggested_name = it->second.config_name;
    }
  }

  PresetMetadata meta;
  meta.name = (suggested_name == "Unsaved Configuration") ? "Face Lock Preset" : suggested_name;
  const std::string json = export_configuration_preset_json(current, meta, "0.1.0");

#ifdef FACE_LOCK_ENABLE_QT_COMPACT_UI
  std::string saved_name;
  std::string err;
  const FileDialogStatus dlg = show_export_preset_dialog(meta.name, json, saved_name, err);
  if (dlg == FileDialogStatus::Cancelled) {
    return false;
  }
  if (dlg == FileDialogStatus::Error) {
    show_preset_feedback_dialog(
        true, text("FaceLock.Preset.ExportErrorTitle", "Unable to Write Preset"), err);
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(g_instance_mutex);
    auto& state = g_instance_states[iid];
    state.settings = current;
    state.baseline_settings = current;
    state.has_baseline = true;
    state.config_name = saved_name.empty() ? meta.name : saved_name;
    state.status = ConfigStatus::Saved;
  }
  notify_compact_reset_settings_changed(iid);
  show_preset_feedback_dialog(
      false,
      text("FaceLock.Preset.ExportSuccessTitle", "Preset Exported Successfully"),
      std::string("Exported configuration preset '") +
          (saved_name.empty() ? meta.name : saved_name) + "'.");
#else
  (void)json;
#endif
  return false;
}

bool on_import_preset_clicked(obs_properties_t* props, obs_property_t*, void* data) {
  auto* src = static_cast<obs_source_t*>(data);
  if (!src) return false;
#ifdef FACE_LOCK_ENABLE_QT_COMPACT_UI
  std::string json;
  std::string default_name;
  std::string err;
  const FileDialogStatus dlg = show_import_preset_dialog(kMaxPresetFileBytes, json, default_name, err);
  if (dlg == FileDialogStatus::Cancelled) {
    return false;
  }
  if (dlg == FileDialogStatus::Error) {
    show_preset_feedback_dialog(
        true, text("FaceLock.Preset.ImportErrorTitle", "Unable to Read Preset"), err);
    return false;
  }

  obs_data_t* st = obs_source_get_settings(src);
  if (!st) return false;
  const FilterSettings prev = read_filter_settings(st);

  const PresetImportResult res = import_configuration_preset_json(json, &prev);
  if (!res.ok) {
    obs_data_release(st);
    show_preset_feedback_dialog(
        true, text("FaceLock.Preset.InvalidTitle", "Invalid Preset File"), res.error);
    return false;
  }

  const auto* instance_id_ptr = static_cast<const uint64_t*>(obs_properties_get_param(props));
  const uint64_t iid = instance_id_ptr ? *instance_id_ptr : 0;

  {
    std::lock_guard<std::mutex> lock(g_instance_mutex);
    auto& state = g_instance_states[iid];
    state.undo_settings = prev;
    state.undo_config_name = state.config_name;
    state.has_undo_import = true;
    state.settings = res.settings;
    state.baseline_settings = res.settings;
    state.has_baseline = true;
    state.config_name = !res.metadata.name.empty()
                            ? res.metadata.name
                            : (!default_name.empty() ? default_name : "Imported Preset");
    state.status = ConfigStatus::Loaded;
  }

  for (const auto& d : all_setting_descriptors()) {
    if (!d.exportable_in_preset) continue;
    write_setting_to_obs(st, d.key, res.settings, false);
  }
  obs_source_update(src, st);
  update_property_visibility(props, res.settings);
  refresh_reset_icon_state(props, res.settings);
  obs_data_release(st);

  std::string summary = "Imported configuration preset '";
  summary += (!res.metadata.name.empty() ? res.metadata.name : default_name);
  summary += "'.";
  if (!res.migrated_keys.empty()) {
    summary += "\nMigrated legacy settings: " + std::to_string(res.migrated_keys.size()) + ".";
  }
  if (!res.ignored_keys.empty()) {
    summary += "\nIgnored unsupported settings: " + std::to_string(res.ignored_keys.size()) + ".";
  }
  show_preset_feedback_dialog(
      false, text("FaceLock.Preset.ImportSuccessTitle", "Preset Imported Successfully"), summary);
  return true;
#else
  (void)props;
  return false;
#endif
}

bool on_undo_import_clicked(obs_properties_t* props, obs_property_t*, void* data) {
  auto* src = static_cast<obs_source_t*>(data);
  if (!src) return false;

  const auto* instance_id_ptr = static_cast<const uint64_t*>(obs_properties_get_param(props));
  const uint64_t iid = instance_id_ptr ? *instance_id_ptr : 0;

  FilterSettings restore{};
  std::string restore_name;
  {
    std::lock_guard<std::mutex> lock(g_instance_mutex);
    auto it = g_instance_states.find(iid);
    if (it == g_instance_states.end() || !it->second.has_undo_import) {
      return false;
    }
    restore = it->second.undo_settings;
    restore_name = it->second.undo_config_name;
    it->second.has_undo_import = false;
    it->second.settings = restore;
    it->second.config_name = restore_name.empty() ? "Unsaved Configuration" : restore_name;
    it->second.status = (it->second.has_baseline &&
                         are_exportable_settings_equal(restore, it->second.baseline_settings))
                            ? ConfigStatus::Loaded
                            : (it->second.has_baseline ? ConfigStatus::Modified : ConfigStatus::Unsaved);
  }

  obs_data_t* st = obs_source_get_settings(src);
  if (!st) return false;
  for (const auto& d : all_setting_descriptors()) {
    if (!d.exportable_in_preset) continue;
    write_setting_to_obs(st, d.key, restore, false);
  }
  obs_source_update(src, st);
  update_property_visibility(props, restore);
  refresh_reset_icon_state(props, restore);
  obs_data_release(st);
  return true;
}

void add_property_reset_btn(obs_properties_t* grp,
                            const char* key,
                            const char* display_label,
                            obs_source_t* source,
                            uint64_t instance_id) {
  const SettingDescriptor* desc = find_setting_descriptor(key);
  if (!desc || !grp) return;

  std::string btn_id(desc->reset_button_id);
  std::string loc_key = std::string("FaceLock.ResetProp.") + key;
  std::string fallback_label = std::string(text("FaceLock.ResetPrefix", "Reset")) + " " + display_label;
  const char* label = text(loc_key.c_str(), fallback_label.c_str());

  obs_property_t* btn = obs_properties_add_button2(
      grp, btn_id.c_str(), label, on_reset_button_clicked, source);

  std::string visible_tip;
  const std::string def_val = format_setting_default_value(key);
  if (desc->is_preset_selector) {
    visible_tip = std::string("Reset ") + display_label + " to " + def_val;
  } else if (!def_val.empty()) {
    visible_tip = std::string("Reset ") + display_label + " to default (" + def_val + ")";
  } else {
    visible_tip = std::string("Restore ") + display_label + " to its factory default";
  }
  const std::string meta_tip = wrap_reset_tooltip(visible_tip, instance_id, btn_id);
  obs_property_set_long_description(btn, meta_tip.c_str());
}

void add_group_reset_btn(obs_properties_t* grp,
                         const char* btn_id,
                         const char* label_key,
                         const char* fallback_label,
                         const char* tip_key,
                         const char* fallback_tip,
                         obs_source_t* source,
                         uint64_t instance_id) {
  obs_property_t* btn = obs_properties_add_button2(
      grp, btn_id, text(label_key, fallback_label), on_reset_button_clicked, source);
  const std::string meta_tip = wrap_reset_tooltip(text(tip_key, fallback_tip), instance_id, btn_id);
  obs_property_set_long_description(btn, meta_tip.c_str());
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
  const FilterSettings& def = factory_default_settings();
  obs_data_set_default_int(settings, "schema_version", def.schema_version);
  for (const auto& d : all_setting_descriptors()) {
    write_setting_to_obs(settings, d.key, def, true);
  }
}

FilterSettings read_filter_settings(obs_data_t* settings) {
  FilterSettings s = factory_default_settings();
  if (!settings) {
    return s;
  }
  migrate_legacy_keys(settings);
  for (const auto& d : all_setting_descriptors()) {
    read_setting_from_obs(settings, d.key, s);
  }
  sanitize_settings(s);
  return s;
}

uint64_t allocate_filter_instance_id() {
  return g_next_instance_id.fetch_add(1, std::memory_order_relaxed);
}

void register_filter_instance(uint64_t instance_id, const FilterSettings& settings) {
  std::lock_guard<std::mutex> lock(g_instance_mutex);
  FilterInstanceUiState& st = g_instance_states[instance_id];
  st.settings = settings;
  st.baseline_settings = settings;
  st.has_baseline = false;
  st.config_name = "Unsaved Configuration";
  st.status = ConfigStatus::Unsaved;
}

void update_filter_instance_settings(uint64_t instance_id, const FilterSettings& settings) {
  std::lock_guard<std::mutex> lock(g_instance_mutex);
  FilterInstanceUiState& st = g_instance_states[instance_id];
  st.settings = settings;
  if (st.has_baseline) {
    if (are_exportable_settings_equal(settings, st.baseline_settings)) {
      if (st.status == ConfigStatus::Modified) {
        st.status = ConfigStatus::Loaded;
      }
    } else {
      st.status = ConfigStatus::Modified;
    }
  } else {
    st.status = are_exportable_settings_equal(settings, factory_default_settings())
                    ? ConfigStatus::Unsaved
                    : ConfigStatus::Modified;
  }
}

void unregister_filter_instance(uint64_t instance_id) {
  std::lock_guard<std::mutex> lock(g_instance_mutex);
  g_instance_states.erase(instance_id);
}

bool get_filter_instance_settings(uint64_t instance_id, FilterSettings& out_settings) {
  std::lock_guard<std::mutex> lock(g_instance_mutex);
  auto it = g_instance_states.find(instance_id);
  if (it == g_instance_states.end()) return false;
  out_settings = it->second.settings;
  return true;
}

bool get_filter_instance_preset_ui_state(uint64_t instance_id,
                                         std::string& out_config_name,
                                         std::string& out_status_text,
                                         bool& out_has_undo) {
  std::lock_guard<std::mutex> lock(g_instance_mutex);
  auto it = g_instance_states.find(instance_id);
  if (it == g_instance_states.end()) {
    out_config_name = "Unsaved Configuration";
    out_status_text = config_status_label(ConfigStatus::Unsaved);
    out_has_undo = false;
    return false;
  }
  out_config_name = it->second.config_name;
  out_status_text = config_status_label(it->second.status);
  out_has_undo = it->second.has_undo_import;
  return true;
}

obs_properties_t* create_filter_properties(const RuntimeStatus& status,
                                           obs_source_t* source,
                                           uint64_t instance_id) {
  obs_properties_t* props = obs_properties_create_param(
      new uint64_t(instance_id), [](void* id) { delete static_cast<uint64_t*>(id); });

  auto add_bool_r = [&](obs_properties_t* g, const char* k, const char* lk, const char* fb, bool modified_cb = false) {
    obs_property_t* p = obs_properties_add_bool(g, k, text(lk, fb));
    if (modified_cb) obs_property_set_modified_callback(p, on_property_modified);
    add_property_reset_btn(g, k, text(lk, fb), source, instance_id);
    return p;
  };
  auto add_int_slider_r = [&](obs_properties_t* g, const char* k, const char* lk, const char* fb, int mn, int mx, int step) {
    obs_property_t* p = obs_properties_add_int_slider(g, k, text(lk, fb), mn, mx, step);
    add_property_reset_btn(g, k, text(lk, fb), source, instance_id);
    return p;
  };
  auto add_float_slider_r = [&](obs_properties_t* g, const char* k, const char* lk, const char* fb, double mn, double mx, double step, bool modified_cb = false) {
    obs_property_t* p = obs_properties_add_float_slider(g, k, text(lk, fb), mn, mx, step);
    if (modified_cb) obs_property_set_modified_callback(p, on_property_modified);
    add_property_reset_btn(g, k, text(lk, fb), source, instance_id);
    return p;
  };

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
  add_property_reset_btn(backend_grp, "maxine_root",
                         text("FaceLock.MaxineRoot", "Maxine AR SDK Root (optional override)"), source, instance_id);
  add_group_reset_btn(backend_grp, "reset_group_backend",
                      "FaceLock.ResetGroup.Backend", "Reset Backend Status Settings",
                      "FaceLock.ResetGroup.Backend.Tip",
                      "Restore Backend Status settings to their factory defaults.", source, instance_id);
  obs_properties_add_group(props, "group_backend",
                           text("FaceLock.Group.Backend", "Backend Status"),
                           OBS_GROUP_NORMAL, backend_grp);

  // 1b. Configuration Presets (Portable JSON Import/Export)
  obs_properties_t* cfg_grp = obs_properties_create();
  std::string cfg_name = "Unsaved Configuration";
  std::string cfg_status = "Unsaved Configuration";
  bool has_undo = false;
  get_filter_instance_preset_ui_state(instance_id, cfg_name, cfg_status, has_undo);

  obs_property_t* p_imp = obs_properties_add_button2(
      cfg_grp, "preset_import_btn",
      text("FaceLock.Preset.Import", "Import Preset..."),
      on_import_preset_clicked, source);
  obs_property_t* p_exp = obs_properties_add_button2(
      cfg_grp, "preset_export_btn",
      text("FaceLock.Preset.Export", "Export Preset..."),
      on_export_preset_clicked, source);
  obs_property_t* p_undo = obs_properties_add_button2(
      cfg_grp, "preset_undo_btn",
      text("FaceLock.Preset.UndoImport", "Undo Last Import"),
      on_undo_import_clicked, source);

#ifdef FACE_LOCK_ENABLE_QT_COMPACT_UI
  obs_property_set_long_description(
      p_imp, wrap_reset_tooltip("Import a complete Face Lock configuration preset (.json).",
                                instance_id, "preset_action_import").c_str());
  obs_property_set_long_description(
      p_exp, wrap_reset_tooltip("Export the complete Face Lock configuration to a portable .json preset.",
                                instance_id, "preset_action_export").c_str());
  obs_property_set_long_description(
      p_undo, wrap_reset_tooltip("Restore the configuration snapshot from before the last import.",
                                 instance_id, "preset_action_undo").c_str());
  obs_property_set_enabled(p_undo, has_undo);
#else
  obs_property_set_enabled(p_imp, false);
  obs_property_set_enabled(p_exp, false);
  obs_property_set_enabled(p_undo, false);
  obs_property_set_long_description(
      p_imp, "Interactive preset file dialogs require a Qt-enabled build (ENABLE_QT=ON).");
  obs_property_set_long_description(
      p_exp, "Interactive preset file dialogs require a Qt-enabled build (ENABLE_QT=ON).");
#endif

  obs_property_t* p_cfg_name = obs_properties_add_text(
      cfg_grp, "preset_current_name",
      text("FaceLock.Preset.CurrentConfig", "Configuration"), OBS_TEXT_INFO);
  obs_property_set_long_description(
      p_cfg_name, wrap_reset_tooltip(cfg_name, instance_id, "preset_info_name").c_str());

  obs_property_t* p_cfg_status = obs_properties_add_text(
      cfg_grp, "preset_current_status",
      text("FaceLock.Preset.Status", "Status"), OBS_TEXT_INFO);
  obs_property_set_long_description(
      p_cfg_status, wrap_reset_tooltip(cfg_status, instance_id, "preset_info_status").c_str());

  obs_properties_add_group(props, "group_config_presets",
                           text("FaceLock.Group.ConfigPresets", "Configuration Presets"),
                           OBS_GROUP_NORMAL, cfg_grp);

  // 2. Stabilization
  obs_properties_t* stab_grp = obs_properties_create();
  add_group_reset_btn(stab_grp, "reset_group_stabilization",
                      "FaceLock.ResetGroup.Stabilization", "Reset Stabilization",
                      "FaceLock.ResetGroup.Stabilization.Tip",
                      "Restore all Stabilization locks, presets, and smoothing parameters to factory defaults.", source, instance_id);
  add_bool_r(stab_grp, "enabled", "FaceLock.Enabled", "Enable Face Lock");

  add_bool_r(stab_grp, "lock_position", "FaceLock.LockPosition", "Lock Position");
  add_bool_r(stab_grp, "lock_scale", "FaceLock.LockScale", "Lock Scale (Face Size)", true);
  add_bool_r(stab_grp, "lock_rotation", "FaceLock.LockRotation", "Lock Rotation (Head Roll)", true);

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
  add_property_reset_btn(stab_grp, "stabilization_preset",
                         text("FaceLock.StabilizationPreset", "Stabilization Preset"), source, instance_id);

  obs_property_t* p_algo = obs_properties_add_list(
      stab_grp, "smoothing_algorithm", text("FaceLock.SmoothingAlgorithm", "Smoothing Algorithm"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_algo, "FaceLock.SmoothingAlgorithm.None", "None (Raw)", "none");
  add_string_list_item(p_algo, "FaceLock.SmoothingAlgorithm.LowPass", "Low-Pass Filter", "low_pass");
  add_string_list_item(p_algo, "FaceLock.SmoothingAlgorithm.OneEuro", "One Euro Filter (Adaptive)", "one_euro");
  add_string_list_item(p_algo, "FaceLock.SmoothingAlgorithm.Fixed01Hz", "Diagnostic Fixed 0.1 Hz", "fixed_01hz");
  obs_property_set_modified_callback(p_algo, on_property_modified);
  add_property_reset_btn(stab_grp, "smoothing_algorithm",
                         text("FaceLock.SmoothingAlgorithm", "Smoothing Algorithm"), source, instance_id);

  add_bool_r(stab_grp, "adaptive_smoothing", "FaceLock.AdaptiveSmoothing", "Adaptive Smoothing", true);
  add_bool_r(stab_grp, "responsive_motion_boost", "FaceLock.ResponsiveMotionBoost", "Adaptive Motion Boost (Fast Attack)", true);

  add_float_slider_r(stab_grp, "position_smoothing", "FaceLock.PositionSmoothing", "Position Smoothing (%)", 0.0, 100.0, 1.0, true);
  add_float_slider_r(stab_grp, "scale_smoothing", "FaceLock.ScaleSmoothing", "Scale Smoothing (%)", 0.0, 100.0, 1.0, true);
  add_float_slider_r(stab_grp, "rotation_smoothing", "FaceLock.RotationSmoothing", "Rotation Smoothing (%)", 0.0, 100.0, 1.0, true);
  add_float_slider_r(stab_grp, "motion_responsiveness", "FaceLock.MotionResponsiveness", "Motion Responsiveness (%)", 0.0, 100.0, 1.0, true);
  add_float_slider_r(stab_grp, "derivative_cutoff_hz", "FaceLock.DerivativeCutoff", "Derivative Cutoff (Hz)", 0.2, 10.0, 0.1);

  add_group_reset_btn(stab_grp, "reset_subgroup_position_lock",
                      "FaceLock.ResetSubgroup.PositionLock", "Reset Position Lock Settings",
                      "FaceLock.ResetSubgroup.PositionLock.Tip",
                      "Restore Position Lock settings to factory defaults.", source, instance_id);
  obs_property_t* p_mode = obs_properties_add_list(
      stab_grp, "tracking_mode", text("FaceLock.TrackingMode", "Tracking Mode"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_mode, "FaceLock.TrackingMode.HardLock", "Hard Lock (Same-Frame, Zero Smoothing)", "hard_lock");
  add_string_list_item(p_mode, "FaceLock.TrackingMode.AdaptiveLock", "Adaptive Lock (One Euro Filter)", "adaptive_lock");
  add_string_list_item(p_mode, "FaceLock.TrackingMode.SmoothFollow", "Smooth Follow (Damped Spring)", "smooth_follow");
  obs_property_set_modified_callback(p_mode, on_property_modified);
  add_property_reset_btn(stab_grp, "tracking_mode",
                         text("FaceLock.TrackingMode", "Tracking Mode"), source, instance_id);

  add_float_slider_r(stab_grp, "adaptive_min_cutoff_hz", "FaceLock.AdaptiveMinCutoff", "Adaptive Min Cutoff (Hz)", 0.1, 15.0, 0.1);
  add_float_slider_r(stab_grp, "adaptive_beta", "FaceLock.AdaptiveBeta", "Adaptive Speed Beta", 0.0, 25.0, 0.1);
  add_int_slider_r(stab_grp, "smooth_response_ms", "FaceLock.SmoothResponseMs", "Smooth Response Time (ms)", 20, 1500, 10);
  add_float_slider_r(stab_grp, "deadzone", "FaceLock.Deadzone", "Deadzone (Fraction of Frame)", 0.0, 0.10, 0.002);

  add_group_reset_btn(stab_grp, "reset_subgroup_scale_lock",
                      "FaceLock.ResetSubgroup.ScaleLock", "Reset Scale Lock Settings",
                      "FaceLock.ResetSubgroup.ScaleLock.Tip",
                      "Restore Scale Lock settings to factory defaults.", source, instance_id);
  obs_property_t* p_scale_ref = obs_properties_add_list(
      stab_grp, "scale_reference", text("FaceLock.ScaleReference", "Scale Reference"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_scale_ref, "FaceLock.ScaleReference.CaptureCurrent", "Capture Current Face Size", "capture_current");
  add_string_list_item(p_scale_ref, "FaceLock.ScaleReference.CustomFaceSize", "Custom Face Height", "custom_face_size");
  obs_property_set_modified_callback(p_scale_ref, on_property_modified);
  add_property_reset_btn(stab_grp, "scale_reference",
                         text("FaceLock.ScaleReference", "Scale Reference"), source, instance_id);

  add_float_slider_r(stab_grp, "target_face_height", "FaceLock.TargetFaceHeight", "Target Face Height (%)", 5.0, 90.0, 1.0);
  add_float_slider_r(stab_grp, "scale_min_correction", "FaceLock.ScaleMinCorrection", "Min Scale Correction", 0.1, 1.0, 0.05);
  add_float_slider_r(stab_grp, "scale_max_correction", "FaceLock.ScaleMaxCorrection", "Max Scale Correction", 1.0, 5.0, 0.05);

  add_group_reset_btn(stab_grp, "reset_subgroup_rotation_lock",
                      "FaceLock.ResetSubgroup.RotationLock", "Reset Rotation Lock Settings",
                      "FaceLock.ResetSubgroup.RotationLock.Tip",
                      "Restore Rotation Lock settings to factory defaults.", source, instance_id);
  obs_property_t* p_rot_ref = obs_properties_add_list(
      stab_grp, "rotation_reference", text("FaceLock.RotationReference", "Rotation Reference"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_rot_ref, "FaceLock.RotationReference.Upright", "Upright (0 deg)", "upright");
  add_string_list_item(p_rot_ref, "FaceLock.RotationReference.CaptureCurrent", "Capture Current Angle", "capture_current");
  add_property_reset_btn(stab_grp, "rotation_reference",
                         text("FaceLock.RotationReference", "Rotation Reference"), source, instance_id);

  add_float_slider_r(stab_grp, "rotation_strength", "FaceLock.RotationStrength", "Rotation Strength (%)", 0.0, 100.0, 1.0);
  add_float_slider_r(stab_grp, "rotation_max_degrees", "FaceLock.RotationMaxDegrees", "Max Roll Correction (deg)", 0.0, 180.0, 1.0);

  obs_properties_add_group(props, "group_stabilization",
                           text("FaceLock.Group.Stabilization", "Stabilization"),
                           OBS_GROUP_NORMAL, stab_grp);

  // 3. Framing & Output
  obs_properties_t* frame_grp = obs_properties_create();
  add_group_reset_btn(frame_grp, "reset_group_framing",
                      "FaceLock.ResetGroup.Framing", "Reset Framing",
                      "FaceLock.ResetGroup.Framing.Tip",
                      "Restore Manual Zoom, Target X/Y, Mirroring, Edge Handling, and Output Resolution to factory defaults.", source, instance_id);
  add_float_slider_r(frame_grp, "zoom", "FaceLock.Zoom", "Manual Zoom", 1.0, 4.0, 0.01);
  add_float_slider_r(frame_grp, "target_x", "FaceLock.TargetX", "Target X (%)", 0.0, 100.0, 0.5);
  add_float_slider_r(frame_grp, "target_y", "FaceLock.TargetY", "Target Y (%)", 0.0, 100.0, 0.5);
  add_bool_r(frame_grp, "mirror_horizontal", "FaceLock.MirrorHorizontal", "Mirror horizontally");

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
  add_property_reset_btn(frame_grp, "edge_handling",
                         text("FaceLock.EdgeHandling", "Edge Handling"), source, instance_id);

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
  add_property_reset_btn(frame_grp, "output_resolution",
                         text("FaceLock.OutputResolution", "Output Resolution"), source, instance_id);

  obs_properties_add_int(frame_grp, "output_width", text("FaceLock.OutputWidth", "Custom Output Width"), 16, 7680, 2);
  add_property_reset_btn(frame_grp, "output_width",
                         text("FaceLock.OutputWidth", "Custom Output Width"), source, instance_id);
  obs_properties_add_int(frame_grp, "output_height", text("FaceLock.OutputHeight", "Custom Output Height"), 16, 7680, 2);
  add_property_reset_btn(frame_grp, "output_height",
                         text("FaceLock.OutputHeight", "Custom Output Height"), source, instance_id);

  obs_properties_add_group(props, "group_framing",
                           text("FaceLock.Group.Framing", "Framing & Output"),
                           OBS_GROUP_NORMAL, frame_grp);

  // 4. Facial Reshaping (FX1 - FX4)
  obs_properties_t* fx_grp = obs_properties_create();
  add_group_reset_btn(fx_grp, "reset_group_facial_reshaping",
                      "FaceLock.FxResetReshape", "Reset Facial Reshaping",
                      "FaceLock.ResetGroup.FacialReshaping.Tip",
                      "Restore all Facial Reshaping settings (including enable state and master strength) to factory defaults.", source, instance_id);
  add_bool_r(fx_grp, "fx_reshape_enabled", "FaceLock.FxReshapeEnabled", "Enable Facial Reshaping", true);

  obs_property_t* p_fx_pre = obs_properties_add_list(
      fx_grp, "fx_reshape_preset", text("FaceLock.FxReshapePreset", "Reshaping Preset"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_fx_pre, "FaceLock.FxReshapePreset.Neutral", "Neutral (0%)", "neutral");
  add_string_list_item(p_fx_pre, "FaceLock.FxReshapePreset.Natural", "Natural", "natural");
  add_string_list_item(p_fx_pre, "FaceLock.FxReshapePreset.Subtle", "Subtle", "subtle");
  add_string_list_item(p_fx_pre, "FaceLock.FxReshapePreset.Enhanced", "Enhanced", "enhanced");
  add_string_list_item(p_fx_pre, "FaceLock.FxReshapePreset.Cartoon", "Cartoon", "cartoon");
  add_string_list_item(p_fx_pre, "FaceLock.FxReshapePreset.Custom", "Custom", "custom");
  obs_property_set_modified_callback(p_fx_pre, on_property_modified);
  add_property_reset_btn(fx_grp, "fx_reshape_preset",
                         text("FaceLock.FxReshapePreset", "Reshaping Preset"), source, instance_id);

  add_float_slider_r(fx_grp, "fx_reshape_strength", "FaceLock.FxReshapeStrength", "Master Reshaping Strength (%)", 0.0, 100.0, 1.0);

  auto add_fx_slider = [&](const char* key, const char* lkey, const char* fb) {
    add_float_slider_r(fx_grp, key, lkey, fb, -100.0, 100.0, 1.0, true);
  };
  add_group_reset_btn(fx_grp, "reset_subgroup_fx_eyes",
                      "FaceLock.ResetSubgroup.FxEyes", "Reset Eyes",
                      "FaceLock.ResetSubgroup.FxEyes.Tip",
                      "Restore all Eye reshaping settings to factory defaults.", source, instance_id);
  add_fx_slider("fx_eye_size", "FaceLock.FxEyeSize", "Eye Size (%)");
  add_bool_r(fx_grp, "fx_eye_independent", "FaceLock.FxEyeIndependent", "Independent Eye Adjustment", true);
  add_fx_slider("fx_eye_left_size", "FaceLock.FxEyeLeftSize", "Left Eye Size (%)");
  add_fx_slider("fx_eye_right_size", "FaceLock.FxEyeRightSize", "Right Eye Size (%)");
  add_fx_slider("fx_eye_spacing", "FaceLock.FxEyeSpacing", "Eye Spacing (%)");
  add_fx_slider("fx_eye_vertical", "FaceLock.FxEyeVertical", "Eye Vertical Position (%)");
  add_fx_slider("fx_eye_width", "FaceLock.FxEyeWidth", "Eye Width (%)");
  add_fx_slider("fx_eye_height", "FaceLock.FxEyeHeight", "Eye Height (%)");
  add_fx_slider("fx_eye_tilt", "FaceLock.FxEyeTilt", "Eye Tilt (%)");

  add_group_reset_btn(fx_grp, "reset_subgroup_fx_nose",
                      "FaceLock.ResetSubgroup.FxNose", "Reset Nose",
                      "FaceLock.ResetSubgroup.FxNose.Tip",
                      "Restore all Nose reshaping settings to factory defaults.", source, instance_id);
  add_fx_slider("fx_nose_size", "FaceLock.FxNoseSize", "Nose Size (%)");
  add_fx_slider("fx_nose_width", "FaceLock.FxNoseWidth", "Nose Width (%)");
  add_fx_slider("fx_nose_length", "FaceLock.FxNoseLength", "Nose Length (%)");

  add_group_reset_btn(fx_grp, "reset_subgroup_fx_face_shape",
                      "FaceLock.ResetSubgroup.FxFaceShape", "Reset Face Shape",
                      "FaceLock.ResetSubgroup.FxFaceShape.Tip",
                      "Restore all Face Shape settings to factory defaults.", source, instance_id);
  add_fx_slider("fx_face_width", "FaceLock.FxFaceWidth", "Face Width (%)");
  add_fx_slider("fx_cheek_width", "FaceLock.FxCheekWidth", "Cheek Width (%)");
  add_fx_slider("fx_cheekbone_width", "FaceLock.FxCheekboneWidth", "Cheekbone Width (%)");
  add_fx_slider("fx_lower_face_width", "FaceLock.FxLowerFaceWidth", "Lower Face Width (%)");

  add_group_reset_btn(fx_grp, "reset_subgroup_fx_jaw_chin",
                      "FaceLock.ResetSubgroup.FxJawChin", "Reset Jaw and Chin",
                      "FaceLock.ResetSubgroup.FxJawChin.Tip",
                      "Restore all Jaw and Chin settings to factory defaults.", source, instance_id);
  add_fx_slider("fx_jaw_width", "FaceLock.FxJawWidth", "Jaw Width (%)");
  add_fx_slider("fx_jaw_shape", "FaceLock.FxJawShape", "Jaw Shape (%)");
  add_fx_slider("fx_chin_length", "FaceLock.FxChinLength", "Chin Length (%)");
  add_fx_slider("fx_chin_width", "FaceLock.FxChinWidth", "Chin Width (%)");

  add_group_reset_btn(fx_grp, "reset_subgroup_fx_lips_mouth",
                      "FaceLock.ResetSubgroup.FxLipsMouth", "Reset Lips and Mouth",
                      "FaceLock.ResetSubgroup.FxLipsMouth.Tip",
                      "Restore all Lips and Mouth settings to factory defaults.", source, instance_id);
  add_fx_slider("fx_lip_size", "FaceLock.FxLipSize", "Lip Size (%)");
  add_fx_slider("fx_lip_thickness", "FaceLock.FxLipThickness", "Lip Thickness (%)");
  add_fx_slider("fx_mouth_width", "FaceLock.FxMouthWidth", "Mouth Width (%)");

  obs_properties_add_group(props, "group_facial_reshaping",
                           text("FaceLock.Group.FacialReshaping", "Facial Reshaping"),
                           OBS_GROUP_NORMAL, fx_grp);

  // 5. Beauty & Retouching (FX5)
  obs_properties_t* bt_grp = obs_properties_create();
  add_group_reset_btn(bt_grp, "reset_group_beauty",
                      "FaceLock.BeautyReset", "Reset Beauty Settings",
                      "FaceLock.ResetGroup.Beauty.Tip",
                      "Restore all Beauty & Retouching settings (including enable state, quality, and master strength) to factory defaults.", source, instance_id);
  add_bool_r(bt_grp, "beauty_enabled", "FaceLock.BeautyEnabled", "Enable Beauty", true);

  obs_property_t* p_bt_pre = obs_properties_add_list(
      bt_grp, "beauty_preset", text("FaceLock.BeautyPreset", "Beauty Preset"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_bt_pre, "FaceLock.BeautyPreset.Neutral", "Neutral", "neutral");
  add_string_list_item(p_bt_pre, "FaceLock.BeautyPreset.Natural", "Natural", "natural");
  add_string_list_item(p_bt_pre, "FaceLock.BeautyPreset.Studio", "Studio", "studio");
  add_string_list_item(p_bt_pre, "FaceLock.BeautyPreset.Glamour", "Glamour", "glamour");
  add_string_list_item(p_bt_pre, "FaceLock.BeautyPreset.SoftFocus", "Soft Focus", "soft_focus");
  add_string_list_item(p_bt_pre, "FaceLock.BeautyPreset.Custom", "Custom", "custom");
  obs_property_set_modified_callback(p_bt_pre, on_property_modified);
  add_property_reset_btn(bt_grp, "beauty_preset",
                         text("FaceLock.BeautyPreset", "Beauty Preset"), source, instance_id);

  add_float_slider_r(bt_grp, "beauty_master_strength", "FaceLock.BeautyMasterStrength", "Master Beauty Strength (%)", 0.0, 100.0, 1.0);

  add_group_reset_btn(bt_grp, "reset_subgroup_beauty_quality",
                      "FaceLock.ResetSubgroup.BeautyQuality", "Reset Beauty Quality",
                      "FaceLock.ResetSubgroup.BeautyQuality.Tip",
                      "Restore Beauty Processing Quality and Filtering Algorithm to factory defaults.", source, instance_id);

  obs_property_t* p_bt_qual = obs_properties_add_list(
      bt_grp, "beauty_quality", text("FaceLock.BeautyQuality", "Processing Quality"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_bt_qual, "FaceLock.BeautyQuality.Performance", "Performance", "performance");
  add_string_list_item(p_bt_qual, "FaceLock.BeautyQuality.Balanced", "Balanced", "balanced");
  add_string_list_item(p_bt_qual, "FaceLock.BeautyQuality.High", "High", "high");
  add_property_reset_btn(bt_grp, "beauty_quality",
                         text("FaceLock.BeautyQuality", "Processing Quality"), source, instance_id);

  obs_property_t* p_bt_algo = obs_properties_add_list(
      bt_grp, "beauty_filter_algorithm", text("FaceLock.BeautyFilterAlgorithm", "Beauty Filtering Algorithm"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_bt_algo, "FaceLock.BeautyAlgo.OriginalBilateral", "Original Bilateral", "original_bilateral");
  add_string_list_item(p_bt_algo, "FaceLock.BeautyAlgo.EnhancedBilateral", "Enhanced Bilateral (Default)", "enhanced_bilateral");
  add_string_list_item(p_bt_algo, "FaceLock.BeautyAlgo.GuidedFilter", "Guided Filter", "guided_filter");
  add_string_list_item(p_bt_algo, "FaceLock.BeautyAlgo.FastGuidedFilter", "Fast Guided Filter", "fast_guided_filter");
  add_property_reset_btn(bt_grp, "beauty_filter_algorithm",
                         text("FaceLock.BeautyFilterAlgorithm", "Beauty Filtering Algorithm"), source, instance_id);

  add_float_slider_r(bt_grp, "beauty_mask_width", "FaceLock.BeautyMaskWidth", "Mask Width (Sides) (%)", -50.0, 50.0, 1.0);
  add_float_slider_r(bt_grp, "beauty_mask_top", "FaceLock.BeautyMaskTop", "Mask Height (Top) (%)", -50.0, 50.0, 1.0);

  auto add_bt_slider = [&](const char* key, const char* lkey, const char* fb, double mn, double mx) {
    add_float_slider_r(bt_grp, key, lkey, fb, mn, mx, 1.0, true);
  };
  add_group_reset_btn(bt_grp, "reset_subgroup_beauty_skin_texture",
                      "FaceLock.ResetSubgroup.BeautySkinTexture", "Reset Skin Texture",
                      "FaceLock.ResetSubgroup.BeautySkinTexture.Tip",
                      "Restore Skin Smoothing, Detail Preservation, and Blemish Softening to factory defaults.", source, instance_id);
  add_bt_slider("beauty_skin_smoothing", "FaceLock.BeautySkinSmoothing", "Skin Smoothing (%)", 0.0, 100.0);
  add_bt_slider("beauty_detail_preservation", "FaceLock.BeautyDetailPreservation", "Detail Preservation (%)", 0.0, 100.0);
  add_bt_slider("beauty_blemish_softening", "FaceLock.BeautyBlemishSoftening", "Blemish / Texture Softening (%)", 0.0, 100.0);

  add_group_reset_btn(bt_grp, "reset_subgroup_beauty_skin_tone",
                      "FaceLock.ResetSubgroup.BeautySkinTone", "Reset Skin Tone and Lighting",
                      "FaceLock.ResetSubgroup.BeautySkinTone.Tip",
                      "Restore Skin Brightness, Warmth, Saturation, and Tone Evenness to factory defaults.", source, instance_id);
  add_bt_slider("beauty_skin_brightness", "FaceLock.BeautySkinBrightness", "Skin Brightness (%)", -100.0, 100.0);
  add_bt_slider("beauty_skin_warmth", "FaceLock.BeautySkinWarmth", "Skin Warmth (%)", -100.0, 100.0);
  add_bt_slider("beauty_skin_saturation", "FaceLock.BeautySkinSaturation", "Skin Saturation (%)", -100.0, 100.0);
  add_bt_slider("beauty_tone_evenness", "FaceLock.BeautyToneEvenness", "Tone Evenness (%)", 0.0, 100.0);

  add_group_reset_btn(bt_grp, "reset_subgroup_beauty_retouching",
                      "FaceLock.ResetSubgroup.BeautyRetouching", "Reset Localized Retouching",
                      "FaceLock.ResetSubgroup.BeautyRetouching.Tip",
                      "Restore Under-Eye Correction, Highlight Softening, Eye Brightening, and Teeth Whitening to factory defaults.", source, instance_id);
  add_bt_slider("beauty_under_eye", "FaceLock.BeautyUnderEye", "Under-Eye Correction (%)", 0.0, 100.0);
  add_bt_slider("beauty_shine_reduction", "FaceLock.BeautyShineReduction", "Highlight Softening / Shine (%)", 0.0, 100.0);
  add_bt_slider("beauty_eye_brightening", "FaceLock.BeautyEyeBrightening", "Eye Brightening (%)", 0.0, 100.0);
  add_bt_slider("beauty_teeth_whitening", "FaceLock.BeautyTeethWhitening", "Teeth Whitening (%)", 0.0, 100.0);

  obs_properties_add_group(props, "group_beauty",
                           text("FaceLock.Group.Beauty", "Beauty & Retouching"),
                           OBS_GROUP_NORMAL, bt_grp);

  // 6. Tracking & AI (Lost Face & Model)
  obs_properties_t* qual_grp = obs_properties_create();
  add_group_reset_btn(qual_grp, "reset_group_tracking",
                      "FaceLock.ResetGroup.Tracking", "Reset Tracking and AI",
                      "FaceLock.ResetGroup.Tracking.Tip",
                      "Restore Landmark Model, Stabilization Geometry, Detection settings, and Lost Face behavior to factory defaults.", source, instance_id);

  obs_property_t* p_anchor = obs_properties_add_list(
      qual_grp, "tracking_anchor", text("FaceLock.TrackingAnchor", "Facial Anchor"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_anchor, "FaceLock.TrackingAnchor.WeightedLandmarks", "Weighted Rigid Landmarks (Default)", "weighted_landmarks");
  add_string_list_item(p_anchor, "FaceLock.TrackingAnchor.NoseBridge", "Nose Bridge", "nose_bridge");
  add_string_list_item(p_anchor, "FaceLock.TrackingAnchor.EyeMidpoint", "Eye Midpoint", "eye_midpoint");
  add_string_list_item(p_anchor, "FaceLock.TrackingAnchor.BoundingBoxCenter", "Bounding Box Center", "bounding_box_center");
  add_property_reset_btn(qual_grp, "tracking_anchor",
                         text("FaceLock.TrackingAnchor", "Facial Anchor"), source, instance_id);

  obs_property_t* p_det_res = obs_properties_add_list(
      qual_grp, "detection_resolution", text("FaceLock.DetectionResolution", "Detection Resolution (Long Edge)"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
  obs_property_list_add_int(p_det_res, "320 px", 320);
  obs_property_list_add_int(p_det_res, "640 px (Default)", 640);
  obs_property_list_add_int(p_det_res, "960 px", 960);
  obs_property_list_add_int(p_det_res, "1280 px", 1280);
  obs_property_list_add_int(p_det_res, "Native", 0);
  add_property_reset_btn(qual_grp, "detection_resolution",
                         text("FaceLock.DetectionResolution", "Detection Resolution (Long Edge)"), source, instance_id);

  add_int_slider_r(qual_grp, "detection_interval", "FaceLock.DetectionInterval", "Detection Interval (Frames)", 1, 10, 1);

  obs_property_t* p_lm = obs_properties_add_list(
      qual_grp, "landmark_count", text("FaceLock.LandmarkCount", "Landmark Model"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
  obs_property_list_add_int(p_lm, text("FaceLock.LandmarkModel.68", "68 points (Performance)"), 68);
  obs_property_list_add_int(p_lm, text("FaceLock.LandmarkModel.126", "126 points (High Detail, Default)"), 126);
  add_property_reset_btn(qual_grp, "landmark_count",
                         text("FaceLock.LandmarkCount", "Landmark Model"), source, instance_id);

  obs_property_t* p_geom = obs_properties_add_list(
      qual_grp, "stabilization_geometry", text("FaceLock.StabilizationGeometry", "Stabilization Geometry"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_geom, "FaceLock.StabilizationGeometry.Rigid10", "Rigid (10 points)", "rigid_10");
  add_string_list_item(p_geom, "FaceLock.StabilizationGeometry.ExtendedRigid", "Extended Rigid (17 points, Default)", "extended_rigid");
  add_string_list_item(p_geom, "FaceLock.StabilizationGeometry.AdaptiveFullFace", "Adaptive Full Face", "adaptive_full_face");
  add_string_list_item(p_geom, "FaceLock.StabilizationGeometry.FullFaceExperimental", "Full Face (Experimental)", "full_face_experimental");
  add_property_reset_btn(qual_grp, "stabilization_geometry",
                         text("FaceLock.StabilizationGeometry", "Stabilization Geometry"), source, instance_id);

  add_bool_r(qual_grp, "temporal_optimization", "FaceLock.TemporalOptimization", "Maxine Temporal Optimization");

  add_int_slider_r(qual_grp, "lost_face_hold_ms", "FaceLock.LostFaceHoldMs", "Lost Face Hold (ms)", 0, 5000, 50);

  obs_property_t* p_lost_act = obs_properties_add_list(
      qual_grp, "lost_face_action", text("FaceLock.LostFaceAction", "After Hold Expires"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_lost_act, "FaceLock.LostFaceAction.ReturnToBaseline", "Return to Baseline", "return_to_baseline");
  add_string_list_item(p_lost_act, "FaceLock.LostFaceAction.HoldForever", "Hold Last Position", "hold_forever");
  obs_property_set_modified_callback(p_lost_act, on_property_modified);
  add_property_reset_btn(qual_grp, "lost_face_action",
                         text("FaceLock.LostFaceAction", "After Hold Expires"), source, instance_id);

  add_int_slider_r(qual_grp, "lost_face_return_ms", "FaceLock.LostFaceReturnMs", "Return Duration (ms)", 0, 2000, 50);

  obs_properties_add_group(props, "group_quality",
                           text("FaceLock.Group.TrackingQuality", "Tracking & AI"),
                           OBS_GROUP_NORMAL, qual_grp);

  // 7. Processing Backend
  obs_properties_t* proc_grp = obs_properties_create();
  add_group_reset_btn(proc_grp, "reset_group_processing",
                      "FaceLock.ResetGroup.Processing", "Reset Processing Backend",
                      "FaceLock.ResetGroup.Processing.Tip",
                      "Restore Geometry Backend, Automatic Fallback, Mask Backend, and Deformation Backend to factory defaults.", source, instance_id);

  obs_property_t* p_geom_be = obs_properties_add_list(
      proc_grp, "geometry_backend", text("FaceLock.GeometryBackend", "Geometry Processing Backend"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_geom_be, "FaceLock.GeometryBackend.GpuCompute", "GPU Compute (Default)", "gpu_compute");
  add_string_list_item(p_geom_be, "FaceLock.GeometryBackend.Cpu", "CPU (Compatibility)", "cpu");
  add_property_reset_btn(proc_grp, "geometry_backend",
                         text("FaceLock.GeometryBackend", "Geometry Processing Backend"), source, instance_id);

  add_bool_r(proc_grp, "geometry_auto_fallback", "FaceLock.GeometryAutoFallback", "Automatic CPU Fallback");

  obs_property_t* p_mask_be = obs_properties_add_list(
      proc_grp, "facial_mask_backend", text("FaceLock.FacialMaskBackend", "Facial Mask Backend"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_mask_be, "FaceLock.FacialMaskBackend.GpuAtlas", "GPU Atlas (Default)", "gpu_atlas");
  add_string_list_item(p_mask_be, "FaceLock.FacialMaskBackend.Analytical", "Analytical GPU (Compatibility)", "analytical");
  add_property_reset_btn(proc_grp, "facial_mask_backend",
                         text("FaceLock.FacialMaskBackend", "Facial Mask Backend"), source, instance_id);

  obs_property_t* p_def_be = obs_properties_add_list(
      proc_grp, "deformation_backend", text("FaceLock.DeformationBackend", "Deformation Backend"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_def_be, "FaceLock.DeformationBackend.Auto", "Auto (Default)", "auto");
  add_string_list_item(p_def_be, "FaceLock.DeformationBackend.Analytical", "Analytical GPU", "analytical");
  add_string_list_item(p_def_be, "FaceLock.DeformationBackend.DisplacementMap", "GPU Displacement Map", "displacement_map");
  add_property_reset_btn(proc_grp, "deformation_backend",
                         text("FaceLock.DeformationBackend", "Deformation Backend"), source, instance_id);

  obs_properties_add_group(props, "group_processing",
                           text("FaceLock.Group.ProcessingBackend", "Processing Backend"),
                           OBS_GROUP_NORMAL, proc_grp);

  // 8. Multi-Person & Active Speaker (G4)
  obs_properties_t* multi_grp = obs_properties_create();
  add_group_reset_btn(multi_grp, "reset_group_multi_person",
                      "FaceLock.ResetGroup.MultiPerson", "Reset Multi-Person Settings",
                      "FaceLock.ResetGroup.MultiPerson.Tip",
                      "Restore Multi-Person & Active Speaker settings to factory defaults.", source, instance_id);
  add_bool_r(multi_grp, "multi_person", "FaceLock.MultiPerson", "Enable Multi-Person Tracking", true);

  obs_property_t* p_sel = obs_properties_add_list(
      multi_grp, "target_selection", text("FaceLock.TargetSelection", "Target Selection"),
      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
  add_string_list_item(p_sel, "FaceLock.TargetSelection.ActiveSpeaker", "Active Speaker (NVIDIA AI)", "active_speaker");
  add_string_list_item(p_sel, "FaceLock.TargetSelection.Manual", "Manual Track ID", "manual");
  add_string_list_item(p_sel, "FaceLock.TargetSelection.LargestFace", "Largest Face", "largest_face");
  add_string_list_item(p_sel, "FaceLock.TargetSelection.ClosestToCenter", "Closest to Center", "closest_to_center");
  add_string_list_item(p_sel, "FaceLock.TargetSelection.Leftmost", "Leftmost Face", "leftmost");
  add_string_list_item(p_sel, "FaceLock.TargetSelection.Rightmost", "Rightmost Face", "rightmost");
  add_property_reset_btn(multi_grp, "target_selection",
                         text("FaceLock.TargetSelection", "Target Selection"), source, instance_id);

  add_int_slider_r(multi_grp, "max_tracked_people", "FaceLock.MaxTrackedPeople", "Max Tracked People", 2, 8, 1);

  obs_properties_add_group(props, "group_multi",
                           text("FaceLock.Group.MultiPerson", "Multi-Person & Active Speaker (Gate G4)"),
                           OBS_GROUP_NORMAL, multi_grp);

  // 9. Diagnostics
  obs_properties_t* diag_grp = obs_properties_create();
  add_group_reset_btn(diag_grp, "reset_group_diagnostics",
                      "FaceLock.ResetGroup.Diagnostics", "Reset Diagnostics",
                      "FaceLock.ResetGroup.Diagnostics.Tip",
                      "Restore Diagnostic Mode, Overlay, Logging, and CSV Export settings to factory defaults.", source, instance_id);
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
  add_string_list_item(p_diag, "FaceLock.DiagnosticMode.BeautyMaskPreview",
                       "Beauty Mask Preview (Skin=Green, Under-Eye=Cyan, Excl=Red)", "beauty_mask_preview");
  add_string_list_item(p_diag, "FaceLock.DiagnosticMode.FaceMeshOverlay",
                       "3D Face Mesh Wireframe Overlay", "face_mesh_overlay");
  add_property_reset_btn(diag_grp, "diagnostic_mode",
                         text("FaceLock.DiagnosticMode", "Diagnostic Mode"), source, instance_id);

  add_bool_r(diag_grp, "debug_overlay", "FaceLock.DebugOverlay", "Show Debug Overlay");
  add_bool_r(diag_grp, "performance_logging", "FaceLock.PerformanceLogging", "Enable Detailed Diagnostics Logging");
  add_bool_r(diag_grp, "diagnostic_csv_export", "FaceLock.DiagnosticCsvExport", "Export Telemetry CSV (%TEMP%/obs-face-lock-diag.csv)");

  obs_properties_add_group(props, "group_diagnostics",
                           text("FaceLock.Group.Diagnostics", "Diagnostics"),
                           OBS_GROUP_NORMAL, diag_grp);

  // Level 4: Complete Filter Reset
  add_group_reset_btn(props, "reset_all_settings",
                      "FaceLock.ResetAllSettings", "Reset All Settings",
                      "FaceLock.ResetAllSettings.Tip",
                      "Restore every OBS Face Lock setting to its factory default.", source, instance_id);

  return props;
}

} // namespace face_lock
