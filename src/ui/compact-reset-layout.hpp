#pragma once

#include "filter/settings.hpp"

#include <QPointer>

#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

class QScrollArea;
class QWidget;

namespace face_lock {

struct ViewportAnchorSnapshot {
  QPointer<QScrollArea> scroll_area;
  int old_vscroll = 0;
  int old_hscroll = 0;
  QString anchor_id;
  int anchor_viewport_y = 0;
  std::vector<std::pair<QString, int>> fallback_anchors;
  QString focused_setting_key;
  uint64_t generation = 0;
  bool valid = false;
};

// Installs/uninstalls the scoped Qt application event filter that compacts
// Face Lock's native OBSPropertiesView reset buttons into an aligned right column.
void install_compact_reset_adapter();
void uninstall_compact_reset_adapter();

// Notifies active Face Lock properties views for the given instance_id to refresh
// default/modified reset icon states (safe to call from any thread).
void notify_compact_reset_settings_changed(uint64_t instance_id);

// Updates a preset QComboBox in place without triggering a full OBSPropertiesView rebuild.
bool sync_preset_combobox_in_place(uint64_t instance_id,
                                   std::string_view preset_key,
                                   std::string_view new_value);

// Core layout decoration, icon-state, and semantic viewport anchor helpers.
bool decorate_face_lock_properties_container(QWidget* container,
                                             const FilterSettings* settings_override = nullptr);
void update_container_icon_states(QWidget* container, const FilterSettings& settings);
ViewportAnchorSnapshot capture_viewport_anchor(QWidget* container);
bool restore_viewport_anchor(QWidget* container, const ViewportAnchorSnapshot& snap);

} // namespace face_lock
