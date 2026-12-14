#include "ui/reset-icon.hpp"

#include <QPainter>
#include <QPainterPath>
#include <QPixmap>
#include <QPolygonF>
#include <QtMath>

namespace face_lock {
namespace {

QPixmap render_reset_pixmap(const QColor& color, int logical_size, qreal dpr) {
  const int px = qRound(logical_size * dpr);
  QPixmap pm(px, px);
  pm.fill(Qt::transparent);
  pm.setDevicePixelRatio(dpr);

  QPainter p(&pm);
  p.setRenderHint(QPainter::Antialiasing, true);

  QPen pen(color, 1.65, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
  p.setPen(pen);
  p.setBrush(Qt::NoBrush);

  // Draw a ~275-degree counterclockwise arc centered in 16x16 logical space
  const QRectF arc_rect(3.0, 3.0, 10.0, 10.0);
  // Qt angles are 1/16th of a degree, counterclockwise from 3 o'clock.
  // Start at 145 deg (top-left) and sweep -275 deg clockwise? No: counterclockwise arrow
  // starts near top-right/top (45 deg) and sweeps +270 deg counterclockwise to 315 deg, OR
  // starts at 225 deg and sweeps -275 deg? Let's make a crisp counterclockwise circular arrow:
  // Tail at ~35 deg (1:30), sweeping +275 deg counterclockwise around top -> left -> bottom -> right (310 deg),
  // Wait: if arrowhead is at top-left (140 deg), tail is at 140 - 275 = -135 deg, sweeping +275 deg CCW to 140 deg!
  const int start_angle_16 = -135 * 16;
  const int span_angle_16 = 275 * 16;
  p.drawArc(arc_rect, start_angle_16, span_angle_16);

  // Arrowhead at the 140-degree end of the arc (top-left), pointing counterclockwise (down-left)
  const qreal rad = qDegreesToRadians(140.0);
  const QPointF center(8.0, 8.0);
  const qreal r = 5.0;
  const QPointF tip(center.x() + r * qCos(rad), center.y() - r * qSin(rad));

  // Tangent direction for CCW at 140 deg is (-sin(140), -cos(140)) in screen coords (y down)
  // Screen y = center.y - r*sin(theta) -> d/dtheta = (-r*sin(theta), -r*cos(theta))
  const QPointF tang(-qSin(rad), -qCos(rad));
  const QPointF norm(qCos(rad), -qSin(rad)); // outward radial

  const QPointF wing1 = tip - tang * 3.1 + norm * 1.9;
  const QPointF wing2 = tip - tang * 2.5 - norm * 2.3;

  p.setPen(Qt::NoPen);
  p.setBrush(color);
  QPolygonF head;
  head << (tip + tang * 0.6) << wing1 << wing2;
  p.drawPolygon(head);

  return pm;
}

} // namespace

QIcon make_reset_arrow_icon(const QPalette& palette, bool modified) {
  QColor base = palette.color(QPalette::Active, QPalette::ButtonText);
  if (base.alpha() == 0) {
    base = palette.color(QPalette::Active, QPalette::WindowText);
  }

  QColor normal_col = base;
  normal_col.setAlpha(modified ? 235 : 88);

  QColor active_col = base;
  active_col.setAlpha(modified ? 255 : 195);

  QColor disabled_col = base;
  disabled_col.setAlpha(55);

  QIcon icon;
  for (qreal dpr : {1.0, 2.0}) {
    icon.addPixmap(render_reset_pixmap(normal_col, 16, dpr), QIcon::Normal, QIcon::Off);
    icon.addPixmap(render_reset_pixmap(active_col, 16, dpr), QIcon::Active, QIcon::Off);
    icon.addPixmap(render_reset_pixmap(disabled_col, 16, dpr), QIcon::Disabled, QIcon::Off);
  }
  return icon;
}

} // namespace face_lock
