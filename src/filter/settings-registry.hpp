#pragma once

#include "filter/settings.hpp"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace face_lock {

enum class SettingValueType {
  Bool,
  Int,
  FloatPct,
  FloatRaw,
  String,
};

enum class PresetDomain {
  None,
  Stabilization,
  Reshaping,
  Beauty,
};

enum class SettingGroup {
  Backend,
  Stabilization,
  Framing,
  FacialReshaping,
  Beauty,
  TrackingAndAI,
  ProcessingBackend,
  MultiPerson,
  Diagnostics,
};

enum class SettingSubgroup {
  None,
  PositionLock,
  ScaleLock,
  RotationLock,
  FxEyes,
  FxNose,
  FxFaceShape,
  FxJawChin,
  FxLipsMouth,
  BeautyQualityGroup,
  BeautySkinTexture,
  BeautySkinTone,
  BeautyLocalizedRetouching,
};

struct SettingDescriptor {
  std::string_view key;
  std::string_view reset_button_id;
  SettingValueType value_type;
  SettingGroup group;
  SettingSubgroup subgroup;
  PresetDomain preset_domain;
  bool is_preset_selector;
  bool exportable_in_preset = true;
};

struct GroupResetDescriptor {
  SettingGroup group;
  std::string_view reset_button_id;
};

struct SubgroupResetDescriptor {
  SettingSubgroup subgroup;
  std::string_view reset_button_id;
};

// Single authoritative factory-default FilterSettings instance.
const FilterSettings& factory_default_settings();

// Complete registry of all 96 configurable UI properties.
std::span<const SettingDescriptor> all_setting_descriptors();
std::span<const GroupResetDescriptor> all_group_reset_descriptors();
std::span<const SubgroupResetDescriptor> all_subgroup_reset_descriptors();

const SettingDescriptor* find_setting_descriptor(std::string_view key);
const SettingDescriptor* find_setting_by_reset_button(std::string_view button_id);
const GroupResetDescriptor* find_group_by_reset_button(std::string_view button_id);
const SubgroupResetDescriptor* find_subgroup_by_reset_button(std::string_view button_id);

// Authoritative preset application & deterministic matching.
void apply_stabilization_preset(FilterSettings& s, StabilizationPreset preset);
void apply_reshaping_preset(FilterSettings& s, ReshapingPreset preset);
void apply_beauty_preset(FilterSettings& s, BeautyPreset preset);

StabilizationPreset match_stabilization_preset(const FilterSettings& s);
ReshapingPreset match_reshaping_preset(const FilterSettings& s);
BeautyPreset match_beauty_preset(const FilterSettings& s);

void sync_preset_after_property_change(FilterSettings& s, std::string_view key);

// Type-safe field accessors for generic serialization / tests.
bool get_setting_bool(const FilterSettings& s, std::string_view key);
int get_setting_int(const FilterSettings& s, std::string_view key);
double get_setting_double(const FilterSettings& s, std::string_view key);
std::string get_setting_string(const FilterSettings& s, std::string_view key);

void set_setting_bool(FilterSettings& s, std::string_view key, bool v);
void set_setting_int(FilterSettings& s, std::string_view key, int v);
void set_setting_double(FilterSettings& s, std::string_view key, double v);
void set_setting_string(FilterSettings& s, std::string_view key, std::string_view v);

// Four-level generic reset API.
// modified_keys (if non-null) receives all setting keys whose state or preset bookkeeping changed.
bool reset_setting(FilterSettings& s,
                   std::string_view key,
                   std::vector<std::string_view>* modified_keys = nullptr);

bool reset_preset(FilterSettings& s,
                  PresetDomain domain,
                  std::vector<std::string_view>* modified_keys = nullptr);

bool reset_group(FilterSettings& s,
                 SettingGroup group,
                 std::vector<std::string_view>* modified_keys = nullptr);

bool reset_subgroup(FilterSettings& s,
                    SettingSubgroup subgroup,
                    std::vector<std::string_view>* modified_keys = nullptr);

void reset_all_settings(FilterSettings& s,
                        std::vector<std::string_view>* modified_keys = nullptr);

// Default-state inspection (for UI icon states & tests), derived from factory_default_settings().
bool is_setting_at_default(const FilterSettings& s, std::string_view key);
bool is_preset_at_default(const FilterSettings& s, PresetDomain domain);
bool is_group_at_default(const FilterSettings& s, SettingGroup group);
bool is_subgroup_at_default(const FilterSettings& s, SettingSubgroup subgroup);
bool are_exportable_settings_equal(const FilterSettings& a, const FilterSettings& b);
std::string format_setting_default_value(std::string_view key);

} // namespace face_lock
