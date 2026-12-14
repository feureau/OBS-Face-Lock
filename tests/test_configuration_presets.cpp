#include "filter/settings-registry.hpp"
#include "presets/configuration-preset.hpp"
#include "presets/preset-json.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <unordered_set>

using namespace face_lock;

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

FilterSettings make_customized_settings() {
  FilterSettings s = factory_default_settings();
  s.maxine_root = "C:/LocalOnly/Maxine";
  s.enabled = true;
  s.lock_position = true;
  s.lock_scale = false;
  s.lock_rotation = true;
  apply_stabilization_preset(s, StabilizationPreset::ResponsiveLock);
  s.position_smoothing = 0.15f;
  s.stabilization_preset = StabilizationPreset::Custom;
  s.adaptive_min_cutoff_hz = 3.5f;
  s.adaptive_beta = 7.5f;
  s.smooth_response_ms = 350;
  s.deadzone = 0.012f;
  s.scale_reference = ScaleReference::CustomFaceSize;
  s.target_face_height = 0.36f;
  s.scale_min_correction = 0.65f;
  s.scale_max_correction = 2.40f;
  s.rotation_reference = RotationReference::CaptureCurrent;
  s.rotation_strength = 0.75f;
  s.rotation_max_degrees = 30.0f;

  s.zoom = 1.45f;
  s.target_x = 0.32f;
  s.target_y = 0.44f;
  s.mirror_horizontal = true;
  s.edge_handling = EdgeHandling::Clamp;
  s.output_resolution = OutputResolutionPreset::Custom;
  s.output_width = 1280;
  s.output_height = 720;

  // Disabled FX group with customized parameters (must be preserved!)
  s.fx_reshape_enabled = false;
  apply_reshaping_preset(s, ReshapingPreset::Enhanced);
  s.fx_reshape_strength = 0.80f;
  s.fx_eye_independent = true;
  s.fx_eye_left_size = 0.22f;
  s.fx_eye_right_size = -0.10f;
  s.fx_reshape_preset = ReshapingPreset::Custom;

  // Enabled Beauty group with non-neutral preset
  s.beauty_enabled = true;
  apply_beauty_preset(s, BeautyPreset::Studio);
  s.beauty_quality = BeautyQuality::High;
  s.beauty_filter_algorithm = BeautyFilterAlgorithm::GuidedFilter;
  s.beauty_master_strength = 0.85f;

  s.tracking_anchor = TrackingAnchor::NoseBridge;
  s.detection_resolution = 960;
  s.detection_interval = 2;
  s.landmark_count = 68;
  s.stabilization_geometry = StabilizationGeometry::AdaptiveFullFace;
  s.temporal_optimization = true;
  s.lost_face_hold_ms = 900;
  s.lost_face_action = LostFaceAction::HoldForever;
  s.lost_face_return_ms = 500;

  s.geometry_backend = GeometryBackend::CpuCompatibility;
  s.geometry_auto_fallback = false;
  s.facial_mask_backend = FacialMaskBackend::AnalyticalGpu;
  s.deformation_backend = DeformationBackend::GpuDisplacementMap;

  s.multi_person = true;
  s.target_selection = TargetSelection::LargestFace;
  s.max_tracked_people = 5;

  s.diagnostic_mode = DiagnosticMode::AnchorOverlay;
  s.debug_overlay = true;
  s.performance_logging = true;
  s.diagnostic_csv_export = true;
  return s;
}

void test_registry_coverage_and_roundtrip() {
  const FilterSettings def = factory_default_settings();
  PresetMetadata meta;
  meta.name = "Default Snapshot";
  meta.author = "Tester";
  meta.description = "Factory defaults";

  const std::string def_json = export_configuration_preset_json(def, meta, "0.2.0");
  JsonValue parsed;
  std::string err;
  check(parse_json_strict(def_json, parsed, err), "Exported default JSON parses strictly");
  const JsonValue* settings_obj = parsed.find("settings");
  check(settings_obj != nullptr && settings_obj->type == JsonValue::Type::Object,
        "Exported JSON contains settings object");

  // Dynamic coverage: every exportable_in_preset descriptor must be present; maxine_root excluded.
  std::unordered_set<std::string> exported_keys;
  for (const auto& [k, v] : settings_obj->obj_val) {
    (void)v;
    exported_keys.insert(k);
  }
  size_t expected_count = 0;
  for (const auto& d : all_setting_descriptors()) {
    if (d.exportable_in_preset) {
      ++expected_count;
      check(exported_keys.count(std::string(d.key)) == 1,
            std::string("Export includes registered property ") + std::string(d.key));
    } else {
      check(exported_keys.count(std::string(d.key)) == 0,
            std::string("Export excludes non-exportable property ") + std::string(d.key));
    }
  }
  check(exported_keys.size() == expected_count, "Exported key count matches registry exportable count");

  const PresetImportResult def_res = import_configuration_preset_json(def_json, &def);
  check(def_res.ok, "Default preset import succeeds");
  check(are_exportable_settings_equal(def_res.settings, def), "Default round-trip equality");

  // Customized complete round-trip (including disabled FX group, hidden props, custom presets, CPU backend)
  const FilterSettings custom = make_customized_settings();
  const std::string custom_json = export_configuration_preset_json(custom, meta, "0.2.0");
  FilterSettings local_env = factory_default_settings();
  local_env.maxine_root = "D:/ReceivingMachine/Maxine";

  const PresetImportResult custom_res = import_configuration_preset_json(custom_json, &local_env);
  check(custom_res.ok, "Customized preset import succeeds: " + custom_res.error);
  check(are_exportable_settings_equal(custom_res.settings, custom),
        "Customized round-trip equality across all 95 exportable settings");
  check(custom_res.settings.fx_reshape_enabled == false &&
            std::abs(custom_res.settings.fx_eye_left_size - 0.22f) < 1e-4f,
        "Disabled FX group retains customized values");
  check(custom_res.settings.beauty_preset == BeautyPreset::Studio,
        "Consistent Studio beauty preset preserved");
  check(custom_res.settings.stabilization_preset == StabilizationPreset::Custom,
        "Custom stabilization preset preserved");
  check(custom_res.settings.maxine_root == "D:/ReceivingMachine/Maxine",
        "Receiving machine maxine_root preserved");
}

void test_compatibility_and_validation() {
  // 1. Legacy keys migrated + missing newer keys filled from factory defaults
  const std::string legacy_json = R"({
    "format": "obs-face-lock-preset",
    "schema_version": 1,
    "settings": {
      "lock_face_size": false,
      "stabilize_rotation": false,
      "landmark_count": 68,
      "stabilization_geometry": "rigid_10"
    }
  })";
  const PresetImportResult legacy_res = import_configuration_preset_json(legacy_json);
  check(legacy_res.ok, "Legacy preset import succeeds");
  check(legacy_res.settings.lock_scale == false && legacy_res.settings.lock_rotation == false,
        "Legacy keys migrated properly");
  check(legacy_res.settings.landmark_count == 68 &&
            legacy_res.settings.stabilization_geometry == StabilizationGeometry::Rigid10,
        "Explicit historical values preserved over new factory defaults");
  check(legacy_res.migrated_keys.size() == 2, "Legacy migrations recorded");

  // 2. Forward-compatible unknown settings ignored safely with warning
  const std::string unknown_json = R"({
    "format": "obs-face-lock-preset",
    "schema_version": 1,
    "settings": {
      "zoom": 1.5,
      "future_fx_accessory_hat": true,
      "maxine_root": "C:/EvilPath"
    }
  })";
  FilterSettings local = factory_default_settings();
  local.maxine_root = "C:/SafeLocal";
  const PresetImportResult unk_res = import_configuration_preset_json(unknown_json, &local);
  check(unk_res.ok, "Unknown keys in v1 preset succeed with warnings");
  check(unk_res.ignored_keys.size() == 2, "Unknown and machine-specific keys ignored");
  check(local.maxine_root == unk_res.settings.maxine_root, "Local maxine_root never overwritten");

  // 3. Rejection cases
  check(!import_configuration_preset_json("").ok, "Reject empty file");
  check(!import_configuration_preset_json("{bad json").ok, "Reject malformed JSON");
  check(!import_configuration_preset_json(R"({"format":"wrong","schema_version":1,"settings":{}})").ok,
        "Reject wrong format");
  check(!import_configuration_preset_json(R"({"format":"obs-face-lock-preset","schema_version":99,"settings":{}})").ok,
        "Reject unsupported future schema_version");
  check(!import_configuration_preset_json(R"({"format":"obs-face-lock-preset","schema_version":1,"settings":{"zoom":1.0,"zoom":2.0}})").ok,
        "Reject duplicate JSON keys");
  check(!import_configuration_preset_json(R"({"format":"obs-face-lock-preset","schema_version":1,"settings":{"landmark_count":999}})").ok,
        "Reject invalid landmark_count");
  check(!import_configuration_preset_json(R"({"format":"obs-face-lock-preset","schema_version":1,"settings":{"geometry_backend":"invalid_backend"}})").ok,
        "Reject invalid enum");
  check(!import_configuration_preset_json(R"({"format":"obs-face-lock-preset","schema_version":1,"settings":{"enabled":"yes"}})").ok,
        "Reject string where bool expected");
  check(!import_configuration_preset_json(R"({"format":"obs-face-lock-preset","schema_version":1,"settings":{"zoom":99.0}})").ok,
        "Reject out-of-range float");
  check(!import_configuration_preset_json(R"({"format":"obs-face-lock-preset","schema_version":1,"settings":{"scale_min_correction":0.9,"scale_max_correction":1.0}})").ok == false,
        "Valid scale_min <= scale_max accepted");
  check(!import_configuration_preset_json(R"({"format":"obs-face-lock-preset","schema_version":1,"settings":{"scale_min_correction":1.5,"scale_max_correction":1.2}})").ok,
        "Reject scale_min_correction > scale_max_correction");

  std::string oversized(kMaxPresetFileBytes + 16, ' ');
  check(!import_configuration_preset_json(oversized).ok, "Reject >1 MiB file");
}

void test_status_equality_helper() {
  FilterSettings a = factory_default_settings();
  FilterSettings b = a;
  check(are_exportable_settings_equal(a, b), "Equal settings compare equal");
  b.maxine_root = "C:/DifferentPath";
  check(are_exportable_settings_equal(a, b), "Non-exportable maxine_root does not mark modified");
  b.fx_eye_size = 0.15f;
  check(!are_exportable_settings_equal(a, b), "Changing exportable setting marks modified");
  b.fx_eye_size = 0.0f;
  check(are_exportable_settings_equal(a, b), "Restoring setting clears modified");
}

} // namespace

int main() {
  test_registry_coverage_and_roundtrip();
  test_compatibility_and_validation();
  test_status_equality_helper();

  if (g_failures > 0) {
    std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
    return 1;
  }
  std::cout << "ALL CONFIGURATION PRESET TESTS PASSED.\n";
  return 0;
}
