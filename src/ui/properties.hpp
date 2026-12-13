#pragma once

#include "filter/settings.hpp"

#include <obs-module.h>
#include <string>

namespace face_lock {

struct RuntimeStatus {
  bool sdk_available = false;
  std::string backend_message;
};

void populate_filter_defaults(obs_data_t* settings);
FilterSettings read_filter_settings(obs_data_t* settings);
obs_properties_t* create_filter_properties(const RuntimeStatus& status,
                                         obs_source_t* source = nullptr);

} // namespace face_lock
