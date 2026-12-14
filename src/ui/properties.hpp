#pragma once

#include "filter/settings.hpp"

#include <obs-module.h>
#include <cstdint>
#include <string>

namespace face_lock {

struct RuntimeStatus {
  bool sdk_available = false;
  std::string backend_message;
};

void populate_filter_defaults(obs_data_t* settings);
FilterSettings read_filter_settings(obs_data_t* settings);
obs_properties_t* create_filter_properties(const RuntimeStatus& status,
                                         obs_source_t* source = nullptr,
                                         uint64_t instance_id = 0);

// Thread-safe instance settings registry for compact Qt UI icon state & config status updates.
uint64_t allocate_filter_instance_id();
void register_filter_instance(uint64_t instance_id, const FilterSettings& settings);
void update_filter_instance_settings(uint64_t instance_id, const FilterSettings& settings);
void unregister_filter_instance(uint64_t instance_id);
bool get_filter_instance_settings(uint64_t instance_id, FilterSettings& out_settings);
bool get_filter_instance_preset_ui_state(uint64_t instance_id,
                                         std::string& out_config_name,
                                         std::string& out_status_text,
                                         bool& out_has_undo);

} // namespace face_lock
