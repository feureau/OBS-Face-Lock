#include "presets/configuration-preset.hpp"

#include "filter/settings-registry.hpp"
#include "presets/preset-json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <unordered_set>

namespace face_lock {
namespace {

std::string current_utc_iso8601() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
#ifdef _WIN32
  gmtime_s(&utc, &now);
#else
  gmtime_r(&now, &utc);
#endif
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                utc.tm_year + 1900, utc.tm_mon + 1, utc.tm_mday,
                utc.tm_hour, utc.tm_min, utc.tm_sec);
  return std::string(buf);
}

bool validate_int_setting(std::string_view key, int64_t val, std::string& err) {
  if (key == "detection_resolution") {
    if (val != 0 && val != 320 && val != 640 && val != 960 && val != 1280) {
      err = "Invalid value for 'detection_resolution' (expected 0, 320, 640, 960, or 1280)";
      return false;
    }
    return true;
  }
  if (key == "landmark_count") {
    if (val != 68 && val != 126) {
      err = "Invalid value for 'landmark_count' (expected 68 or 126)";
      return false;
    }
    return true;
  }
  int64_t lo = 0, hi = 0;
  if (key == "smooth_response_ms") { lo = 20; hi = 5000; }
  else if (key == "output_width" || key == "output_height") { lo = 16; hi = 16384; }
  else if (key == "detection_interval") { lo = 1; hi = 30; }
  else if (key == "lost_face_hold_ms") { lo = 0; hi = 10000; }
  else if (key == "lost_face_return_ms") { lo = 0; hi = 5000; }
  else if (key == "max_tracked_people") { lo = 2; hi = 8; }
  else { return true; }

  if (val < lo || val > hi) {
    err = "Out-of-range integer for '" + std::string(key) + "' (allowed " +
          std::to_string(lo) + ".." + std::to_string(hi) + ")";
    return false;
  }
  return true;
}

bool validate_double_setting(std::string_view key, double val, std::string& err) {
  if (!std::isfinite(val)) {
    err = "Non-finite numeric value for '" + std::string(key) + "'";
    return false;
  }
  double lo = -1e9, hi = 1e9;
  if (key == "position_smoothing" || key == "scale_smoothing" || key == "rotation_smoothing" ||
      key == "motion_responsiveness" || key == "rotation_strength" ||
      key == "target_x" || key == "target_y" ||
      key == "fx_reshape_strength" ||
      key == "beauty_master_strength" || key == "beauty_skin_smoothing" ||
      key == "beauty_detail_preservation" || key == "beauty_blemish_softening" ||
      key == "beauty_tone_evenness" || key == "beauty_under_eye" ||
      key == "beauty_shine_reduction" || key == "beauty_eye_brightening" ||
      key == "beauty_teeth_whitening") {
    lo = 0.0; hi = 100.0;
  } else if (key.starts_with("fx_")) {
    lo = -100.0; hi = 100.0;
  } else if (key == "beauty_skin_brightness" || key == "beauty_skin_warmth" ||
             key == "beauty_skin_saturation") {
    lo = -100.0; hi = 100.0;
  } else if (key == "target_face_height") {
    lo = 5.0; hi = 90.0;
  } else if (key == "derivative_cutoff_hz" || key == "adaptive_min_cutoff_hz") {
    lo = 0.1; hi = 30.0;
  } else if (key == "adaptive_beta") {
    lo = 0.0; hi = 50.0;
  } else if (key == "deadzone") {
    lo = 0.0; hi = 0.25;
  } else if (key == "scale_min_correction") {
    lo = 0.1; hi = 1.0;
  } else if (key == "scale_max_correction") {
    lo = 1.0; hi = 10.0;
  } else if (key == "rotation_max_degrees") {
    lo = 0.0; hi = 180.0;
  } else if (key == "zoom") {
    lo = 1.0; hi = 4.0;
  }

  if (val < lo || val > hi) {
    err = "Out-of-range value for '" + std::string(key) + "'";
    return false;
  }
  return true;
}

bool validate_string_enum_setting(std::string_view key, std::string_view val, std::string& err) {
  if (val.size() > 512) {
    err = "String value too long for '" + std::string(key) + "'";
    return false;
  }
  bool valid = true;
  if (key == "stabilization_preset") {
    valid = (to_string(parse_stabilization_preset(val)) == val);
  } else if (key == "smoothing_algorithm") {
    valid = (to_string(parse_smoothing_algorithm(val)) == val);
  } else if (key == "tracking_mode") {
    valid = (to_string(parse_tracking_mode(val)) == val);
  } else if (key == "scale_reference") {
    valid = (to_string(parse_scale_reference(val)) == val);
  } else if (key == "rotation_reference") {
    valid = (to_string(parse_rotation_reference(val)) == val);
  } else if (key == "edge_handling") {
    valid = (to_string(parse_edge_handling(val)) == val);
  } else if (key == "output_resolution") {
    valid = (to_string(parse_output_resolution(val)) == val);
  } else if (key == "fx_reshape_preset") {
    valid = (to_string(parse_reshaping_preset(val)) == val);
  } else if (key == "beauty_preset") {
    valid = (to_string(parse_beauty_preset(val)) == val);
  } else if (key == "beauty_quality") {
    valid = (to_string(parse_beauty_quality(val)) == val);
  } else if (key == "beauty_filter_algorithm") {
    valid = (to_string(parse_beauty_filter_algorithm(val)) == val);
  } else if (key == "tracking_anchor") {
    valid = (to_string(parse_tracking_anchor(val)) == val);
  } else if (key == "stabilization_geometry") {
    valid = (to_string(parse_stabilization_geometry(val)) == val);
  } else if (key == "lost_face_action") {
    valid = (to_string(parse_lost_face_action(val)) == val);
  } else if (key == "geometry_backend") {
    valid = (to_string(parse_geometry_backend(val)) == val || val == "cpu_compatibility");
  } else if (key == "facial_mask_backend") {
    valid = (to_string(parse_facial_mask_backend(val)) == val || val == "analytical_gpu");
  } else if (key == "deformation_backend") {
    valid = (to_string(parse_deformation_backend(val)) == val ||
             val == "analytical_gpu" || val == "gpu_displacement_map");
  } else if (key == "target_selection") {
    valid = (to_string(parse_target_selection(val)) == val);
  } else if (key == "diagnostic_mode") {
    valid = (to_string(parse_diagnostic_mode(val)) == val);
  }
  if (!valid) {
    err = "Invalid enum value '" + std::string(val) + "' for '" + std::string(key) + "'";
    return false;
  }
  return true;
}

} // namespace

std::string export_configuration_preset_json(const FilterSettings& settings,
                                             const PresetMetadata& metadata,
                                             std::string_view plugin_version) {
  FilterSettings sanitized = settings;
  sanitize_settings(sanitized);

  JsonObject meta_obj;
  meta_obj.emplace_back("name", JsonValue::make_string(metadata.name));
  meta_obj.emplace_back("author", JsonValue::make_string(metadata.author));
  meta_obj.emplace_back("description", JsonValue::make_string(metadata.description));
  meta_obj.emplace_back("created_utc",
                        JsonValue::make_string(metadata.created_utc.empty()
                                                   ? current_utc_iso8601()
                                                   : metadata.created_utc));

  JsonObject settings_obj;
  for (const auto& d : all_setting_descriptors()) {
    if (!d.exportable_in_preset) continue;
    std::string k(d.key);
    switch (d.value_type) {
      case SettingValueType::Bool:
        settings_obj.emplace_back(std::move(k), JsonValue::make_bool(get_setting_bool(sanitized, d.key)));
        break;
      case SettingValueType::Int:
        settings_obj.emplace_back(std::move(k), JsonValue::make_int(get_setting_int(sanitized, d.key)));
        break;
      case SettingValueType::FloatPct:
      case SettingValueType::FloatRaw:
        settings_obj.emplace_back(std::move(k), JsonValue::make_double(get_setting_double(sanitized, d.key)));
        break;
      case SettingValueType::String:
        settings_obj.emplace_back(std::move(k), JsonValue::make_string(get_setting_string(sanitized, d.key)));
        break;
    }
  }

  JsonObject root;
  root.emplace_back("format", JsonValue::make_string(std::string(kPresetFormatId)));
  root.emplace_back("schema_version", JsonValue::make_int(kPresetSchemaVersion));
  root.emplace_back("plugin_version",
                    JsonValue::make_string(metadata.plugin_version.empty()
                                               ? std::string(plugin_version)
                                               : metadata.plugin_version));
  root.emplace_back("metadata", JsonValue::make_object(std::move(meta_obj)));
  root.emplace_back("settings", JsonValue::make_object(std::move(settings_obj)));

  return serialize_json_pretty(JsonValue::make_object(std::move(root)), 2);
}

PresetImportResult import_configuration_preset_json(
    std::string_view json_text,
    const FilterSettings* preserve_non_exportable) {
  PresetImportResult res;
  if (json_text.empty()) {
    res.error = "Preset file is empty.";
    return res;
  }
  if (json_text.size() > kMaxPresetFileBytes) {
    res.error = "Preset file exceeds maximum allowed size (1 MiB).";
    return res;
  }

  JsonValue root;
  if (!parse_json_strict(json_text, root, res.error)) {
    return res;
  }
  if (root.type != JsonValue::Type::Object) {
    res.error = "Preset root must be a JSON object.";
    return res;
  }

  const JsonValue* fmt = root.find("format");
  if (!fmt || fmt->type != JsonValue::Type::String || fmt->str_val != kPresetFormatId) {
    res.error = "Invalid preset 'format' identifier (expected 'obs-face-lock-preset').";
    return res;
  }

  const JsonValue* sv = root.find("schema_version");
  if (!sv || sv->type != JsonValue::Type::Int) {
    res.error = "Missing or non-integer 'schema_version'.";
    return res;
  }
  if (sv->int_val < 1) {
    res.error = "Invalid 'schema_version' (must be >= 1).";
    return res;
  }
  if (sv->int_val > kPresetSchemaVersion) {
    res.error = "Unsupported preset schema_version (" + std::to_string(sv->int_val) +
                "). This preset requires a newer version of OBS Face Lock.";
    return res;
  }
  res.schema_version = static_cast<int>(sv->int_val);

  if (const JsonValue* pv = root.find("plugin_version")) {
    if (pv->type != JsonValue::Type::String || pv->str_val.size() > 128) {
      res.error = "Invalid 'plugin_version' field.";
      return res;
    }
    res.metadata.plugin_version = pv->str_val;
  }

  if (const JsonValue* meta = root.find("metadata")) {
    if (meta->type != JsonValue::Type::Object) {
      res.error = "Invalid 'metadata' field (expected JSON object).";
      return res;
    }
    auto read_meta_str = [&](std::string_view k, std::string& dst) -> bool {
      if (const JsonValue* mv = meta->find(k)) {
        if (mv->type != JsonValue::Type::String || mv->str_val.size() > 4096) {
          res.error = "Invalid metadata string for '" + std::string(k) + "'.";
          return false;
        }
        dst = mv->str_val;
      }
      return true;
    };
    if (!read_meta_str("name", res.metadata.name) ||
        !read_meta_str("author", res.metadata.author) ||
        !read_meta_str("description", res.metadata.description) ||
        !read_meta_str("created_utc", res.metadata.created_utc)) {
      return res;
    }
  }

  const JsonValue* settings_val = root.find("settings");
  if (!settings_val || settings_val->type != JsonValue::Type::Object) {
    res.error = "Missing or invalid 'settings' JSON object.";
    return res;
  }

  FilterSettings candidate = factory_default_settings();
  if (preserve_non_exportable) {
    candidate.maxine_root = preserve_non_exportable->maxine_root;
  }

  std::unordered_set<std::string_view> seen_canonical;
  for (const auto& [raw_key, val] : settings_val->obj_val) {
    const std::string_view canonical_key = normalize_legacy_setting_key(raw_key);
    if (canonical_key != raw_key) {
      res.migrated_keys.push_back(raw_key + " -> " + std::string(canonical_key));
    }

    const SettingDescriptor* desc = find_setting_descriptor(canonical_key);
    if (!desc) {
      res.ignored_keys.push_back(raw_key);
      res.warnings.push_back("Ignored unsupported setting '" + raw_key + "'.");
      continue;
    }
    if (!desc->exportable_in_preset) {
      res.ignored_keys.push_back(raw_key);
      res.warnings.push_back("Ignored machine-specific setting '" + raw_key + "'.");
      continue;
    }
    if (!seen_canonical.insert(desc->key).second) {
      res.error = "Conflicting duplicate setting '" + std::string(desc->key) + "'.";
      return res;
    }

    switch (desc->value_type) {
      case SettingValueType::Bool:
        if (val.type != JsonValue::Type::Bool) {
          res.error = "Expected boolean for setting '" + std::string(desc->key) + "'.";
          return res;
        }
        set_setting_bool(candidate, desc->key, val.bool_val);
        break;
      case SettingValueType::Int:
        if (val.type != JsonValue::Type::Int) {
          res.error = "Expected integer for setting '" + std::string(desc->key) + "'.";
          return res;
        }
        if (!validate_int_setting(desc->key, val.int_val, res.error)) {
          return res;
        }
        set_setting_int(candidate, desc->key, static_cast<int>(val.int_val));
        break;
      case SettingValueType::FloatPct:
      case SettingValueType::FloatRaw: {
        double dv = 0.0;
        if (val.type == JsonValue::Type::Int) {
          dv = static_cast<double>(val.int_val);
        } else if (val.type == JsonValue::Type::Double) {
          dv = val.double_val;
        } else {
          res.error = "Expected number for setting '" + std::string(desc->key) + "'.";
          return res;
        }
        if (!validate_double_setting(desc->key, dv, res.error)) {
          return res;
        }
        set_setting_double(candidate, desc->key, dv);
        break;
      }
      case SettingValueType::String:
        if (val.type != JsonValue::Type::String) {
          res.error = "Expected string for setting '" + std::string(desc->key) + "'.";
          return res;
        }
        if (!validate_string_enum_setting(desc->key, val.str_val, res.error)) {
          return res;
        }
        set_setting_string(candidate, desc->key, val.str_val);
        break;
    }
  }

  if (candidate.scale_min_correction > candidate.scale_max_correction) {
    res.error = "Invalid range: 'scale_min_correction' cannot exceed 'scale_max_correction'.";
    return res;
  }

  // Synchronize preset selectors against imported individual values without overwriting them.
  candidate.stabilization_preset = match_stabilization_preset(candidate);
  candidate.fx_reshape_preset = match_reshaping_preset(candidate);
  candidate.beauty_preset = match_beauty_preset(candidate);
  sanitize_settings(candidate);

  res.settings = std::move(candidate);
  res.ok = true;
  return res;
}

} // namespace face_lock
