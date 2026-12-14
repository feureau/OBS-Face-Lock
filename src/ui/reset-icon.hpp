#pragma once

#include <QIcon>
#include <QPalette>

namespace face_lock {

// Renders a theme-aware 16x16 logical px (1x + 2x HiDPI) counterclockwise reset-arrow icon.
// When modified == true, renders at full foreground opacity; when false (at factory default),
// renders with a muted foreground opacity while keeping hover responsiveness.
QIcon make_reset_arrow_icon(const QPalette& palette, bool modified);

} // namespace face_lock
