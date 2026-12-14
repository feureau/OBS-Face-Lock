#pragma once

#include "filter/settings.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace face_lock {

inline constexpr std::string_view kPresetFormatId = "obs-face-lock-preset";
inline constexpr int kPresetSchemaVersion = 1;
inline constexpr size_t kMaxPresetFileBytes = 1024u * 1024u; // 1 MiB limit for config-only JSON

struct PresetMetadata {
  std::string name;
  std::string author;
  std::string description;
  std::string created_utc;
  std::string plugin_version;
};

struct PresetImportResult {
  bool ok = false;
  FilterSettings settings{};
  PresetMetadata metadata{};
  int schema_version = 0;
  std::string error;
  std::vector<std::string> warnings;
  std::vector<std::string> ignored_keys;
  std::vector<std::string> migrated_keys;
};

// Exports all exportable_in_preset settings from the centralized settings registry.
std::string export_configuration_preset_json(const FilterSettings& settings,
                                             const PresetMetadata& metadata = {},
                                             std::string_view plugin_version = "0.1.0");

// Strictly parses, validates, migrates, and synchronizes a JSON configuration preset.
// If preserve_non_exportable is provided, machine-specific settings (e.g. maxine_root)
// are retained from it rather than reset or overwritten.
PresetImportResult import_configuration_preset_json(
    std::string_view json_text,
    const FilterSettings* preserve_non_exportable = nullptr);

} // namespace face_lock
