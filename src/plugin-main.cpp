/*
OBS Face Lock
Copyright (C) 2026 feureau

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#include "filter/face-lock-filter.hpp"
#ifdef FACE_LOCK_ENABLE_QT_COMPACT_UI
#include "ui/compact-reset-layout.hpp"
#endif

#include <obs-module.h>
#include <plugin-support.h>

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE(PLUGIN_NAME, "en-US")

static obs_source_info g_face_lock_filter_info{};

bool obs_module_load(void) {
  g_face_lock_filter_info = face_lock::create_face_lock_filter_info();
  obs_register_source(&g_face_lock_filter_info);
#ifdef FACE_LOCK_ENABLE_QT_COMPACT_UI
  face_lock::install_compact_reset_adapter();
#endif
  obs_log(LOG_INFO, "plugin loaded successfully (version %s)", PLUGIN_VERSION);
  return true;
}

void obs_module_unload(void) {
#ifdef FACE_LOCK_ENABLE_QT_COMPACT_UI
  face_lock::uninstall_compact_reset_adapter();
#endif
  obs_log(LOG_INFO, "plugin unloaded");
}
