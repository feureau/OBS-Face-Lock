#include "ui/compact-reset-layout.hpp"

#include "filter/settings-registry.hpp"
#include "ui/properties.hpp"
#include "ui/reset-icon.hpp"

#include <QApplication>
#include <QBoxLayout>
#include <QCheckBox>
#include <QComboBox>
#include <QEvent>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMetaObject>
#include <QPointer>
#include <QPushButton>
#include <QRegularExpression>
#include <QScrollArea>
#include <QScrollBar>
#include <QSignalBlocker>
#include <QVariant>
#include <QWidget>

#include <algorithm>
#include <mutex>
#include <vector>

namespace face_lock {
namespace {

constexpr int kResetButtonSize = 24;
constexpr int kResetIconSize = 16;
constexpr int kResetSpacing = 6;

const char* kResetBtnStyle =
    "QPushButton {"
    "  border: none;"
    "  border-radius: 4px;"
    "  background: transparent;"
    "  padding: 0px;"
    "  margin: 0px;"
    "  min-width: 24px; max-width: 24px;"
    "  min-height: 24px; max-height: 24px;"
    "}"
    "QPushButton:hover {"
    "  background: rgba(128, 128, 128, 52);"
    "}"
    "QPushButton:pressed {"
    "  background: rgba(128, 128, 128, 88);"
    "}"
    "QPushButton:focus {"
    "  border: 1px solid palette(highlight);"
    "}";

QString subgroup_heading_text(const QString& reset_id) {
  if (reset_id == "reset_subgroup_position_lock") return "Position Lock";
  if (reset_id == "reset_subgroup_scale_lock") return "Scale Lock";
  if (reset_id == "reset_subgroup_rotation_lock") return "Rotation Lock";
  if (reset_id == "reset_subgroup_fx_eyes") return "Eyes";
  if (reset_id == "reset_subgroup_fx_nose") return "Nose";
  if (reset_id == "reset_subgroup_fx_face_shape") return "Face Shape";
  if (reset_id == "reset_subgroup_fx_jaw_chin") return "Jaw and Chin";
  if (reset_id == "reset_subgroup_fx_lips_mouth") return "Lips and Mouth";
  if (reset_id == "reset_subgroup_beauty_quality") return "Beauty Quality";
  if (reset_id == "reset_subgroup_beauty_skin_texture") return "Skin Texture";
  if (reset_id == "reset_subgroup_beauty_skin_tone") return "Skin Tone and Lighting";
  if (reset_id == "reset_subgroup_beauty_retouching") return "Localized Retouching";
  return {};
}

bool extract_reset_metadata(QPushButton* btn,
                            uint64_t& out_inst,
                            QString& out_id,
                            QString& out_clean_tip) {
  if (!btn) return false;
  const QVariant existing_id = btn->property("facelock_reset_id");
  if (existing_id.isValid() && !existing_id.toString().isEmpty()) {
    out_id = existing_id.toString();
    out_inst = btn->property("facelock_inst_id").toULongLong();
    out_clean_tip = btn->toolTip();
    return true;
  }

  const QString tip = btn->toolTip();
  static const QRegularExpression re(QStringLiteral("<!--fl:inst=(\\d+);id=([^>]+)-->"));
  const QRegularExpressionMatch m = re.match(tip);
  if (!m.hasMatch()) return false;

  out_inst = m.captured(1).toULongLong();
  out_id = m.captured(2);

  QString clean = tip;
  clean.remove(re);
  if (clean.startsWith(QStringLiteral("<span>")) && clean.endsWith(QStringLiteral("</span>"))) {
    clean = clean.mid(6, clean.size() - 13);
  }
  clean.replace(QStringLiteral("&lt;"), QStringLiteral("<"));
  clean.replace(QStringLiteral("&gt;"), QStringLiteral(">"));
  clean.replace(QStringLiteral("&amp;"), QStringLiteral("&"));
  out_clean_tip = clean;

  btn->setProperty("facelock_reset_id", out_id);
  btn->setProperty("facelock_inst_id", static_cast<qulonglong>(out_inst));
  btn->setToolTip(clean);
  return true;
}

void configure_compact_icon_button(QPushButton* btn, const QString& clean_tip) {
  btn->setText(QString());
  btn->setFlat(true);
  btn->setFixedSize(kResetButtonSize, kResetButtonSize);
  btn->setIconSize(QSize(kResetIconSize, kResetIconSize));
  btn->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
  btn->setFocusPolicy(Qt::StrongFocus);
  btn->setCursor(Qt::PointingHandCursor);
  btn->setToolTip(clean_tip);
  btn->setAccessibleName(clean_tip);
  btn->setStyleSheet(QString::fromLatin1(kResetBtnStyle));
}

void tag_setting_key_recursive(QWidget* w, const QString& setting_key) {
  if (!w) return;
  w->setProperty("facelock_setting_key", setting_key);
  const auto children = w->findChildren<QWidget*>();
  for (QWidget* c : children) {
    c->setProperty("facelock_setting_key", setting_key);
  }
}

void tag_layout_setting_key(QLayout* lay, const QString& setting_key) {
  if (!lay) return;
  for (int i = 0; i < lay->count(); ++i) {
    QLayoutItem* item = lay->itemAt(i);
    if (!item) continue;
    if (QWidget* w = item->widget()) {
      tag_setting_key_recursive(w, setting_key);
    } else if (QLayout* sub = item->layout()) {
      tag_layout_setting_key(sub, setting_key);
    }
  }
}

void compact_form_layout(QFormLayout* form) {
  if (!form) return;
  form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

  // Walk in reverse so takeRow(r) never invalidates earlier row indices.
  for (int r = form->rowCount() - 1; r >= 0; --r) {
    QLayoutItem* field_item = form->itemAt(r, QFormLayout::FieldRole);
    QLayoutItem* span_item = form->itemAt(r, QFormLayout::SpanningRole);
    QPushButton* btn = nullptr;
    if (field_item && field_item->widget()) {
      btn = qobject_cast<QPushButton*>(field_item->widget());
    } else if (!btn && span_item && span_item->widget()) {
      btn = qobject_cast<QPushButton*>(span_item->widget());
    }
    if (!btn) continue;

    uint64_t inst = 0;
    QString reset_id;
    QString clean_tip;
    if (!extract_reset_metadata(btn, inst, reset_id, clean_tip)) continue;

    if (reset_id == QStringLiteral("reset_all_settings")) {
      btn->setAccessibleName(clean_tip);
      btn->setProperty("facelock_anchor_id", reset_id);
      continue;
    }

    if (reset_id.startsWith(QStringLiteral("preset_action_"))) {
      btn->setAccessibleName(clean_tip);
      btn->setProperty("facelock_anchor_id", reset_id);
      std::vector<QPushButton*> action_btns;
      action_btns.push_back(btn);
      QFormLayout::TakeRowResult first_taken = form->takeRow(r);
      if (first_taken.labelItem) delete first_taken.labelItem->widget();
      delete first_taken.labelItem;
      delete first_taken.fieldItem;

      while (r > 0) {
        QLayoutItem* prev_fi = form->itemAt(r - 1, QFormLayout::FieldRole);
        QLayoutItem* prev_si = form->itemAt(r - 1, QFormLayout::SpanningRole);
        QPushButton* prev_btn = prev_fi && prev_fi->widget()
                                    ? qobject_cast<QPushButton*>(prev_fi->widget())
                                    : (prev_si && prev_si->widget()
                                           ? qobject_cast<QPushButton*>(prev_si->widget())
                                           : nullptr);
        uint64_t p_inst = 0;
        QString p_id, p_tip;
        if (!prev_btn || !extract_reset_metadata(prev_btn, p_inst, p_id, p_tip) ||
            !p_id.startsWith(QStringLiteral("preset_action_"))) {
          break;
        }
        prev_btn->setAccessibleName(p_tip);
        prev_btn->setProperty("facelock_anchor_id", p_id);
        action_btns.push_back(prev_btn);
        --r;
        QFormLayout::TakeRowResult prev_taken = form->takeRow(r);
        if (prev_taken.labelItem) delete prev_taken.labelItem->widget();
        delete prev_taken.labelItem;
        delete prev_taken.fieldItem;
      }

      auto* bar = new QHBoxLayout();
      bar->setContentsMargins(0, 0, 0, 4);
      bar->setSpacing(kResetSpacing);
      for (auto it = action_btns.rbegin(); it != action_btns.rend(); ++it) {
        bar->addWidget(*it);
      }
      bar->addStretch(1);
      form->insertRow(r, bar);
      continue;
    }

    if (reset_id.startsWith(QStringLiteral("reset_group_")) ||
        reset_id.startsWith(QStringLiteral("reset_subgroup_"))) {
      configure_compact_icon_button(btn, clean_tip);
      btn->setProperty("facelock_anchor_id", reset_id);

      QFormLayout::TakeRowResult taken = form->takeRow(r);
      if (taken.labelItem) delete taken.labelItem->widget();
      delete taken.labelItem;
      delete taken.fieldItem;

      auto* hdr_row = new QHBoxLayout();
      hdr_row->setContentsMargins(0, reset_id.startsWith(QStringLiteral("reset_subgroup_")) ? 6 : 0, 0, 2);
      hdr_row->setSpacing(kResetSpacing);

      const QString sub_title = subgroup_heading_text(reset_id);
      if (!sub_title.isEmpty()) {
        auto* lbl = new QLabel(sub_title);
        QFont f = lbl->font();
        f.setBold(true);
        lbl->setFont(f);
        hdr_row->addWidget(lbl, 0, Qt::AlignLeft | Qt::AlignVCenter);
        hdr_row->addStretch(1);
        hdr_row->addWidget(btn, 0, Qt::AlignRight | Qt::AlignVCenter);
        form->insertRow(r, hdr_row);
      } else {
        auto* lbl = new QLabel(QStringLiteral("Reset group"));
        QPalette pal = lbl->palette();
        QColor c = pal.color(QPalette::WindowText);
        c.setAlpha(150);
        pal.setColor(QPalette::WindowText, c);
        lbl->setPalette(pal);
        hdr_row->addStretch(1);
        hdr_row->addWidget(lbl, 0, Qt::AlignRight | Qt::AlignVCenter);
        hdr_row->addWidget(btn, 0, Qt::AlignRight | Qt::AlignVCenter);
        form->insertRow(r, hdr_row);
      }
      continue;
    }

    if (reset_id.startsWith(QStringLiteral("reset_property_")) && r > 0) {
      const QString setting_key = reset_id.mid(15); // strip "reset_property_"
      configure_compact_icon_button(btn, clean_tip);
      btn->setProperty("facelock_anchor_id", setting_key);
      btn->setProperty("facelock_setting_key", setting_key);

      QFormLayout::TakeRowResult taken = form->takeRow(r);
      if (taken.labelItem) delete taken.labelItem->widget();
      delete taken.labelItem;
      delete taken.fieldItem;

      QLayoutItem* prev_field = form->itemAt(r - 1, QFormLayout::FieldRole);
      if (!prev_field) {
        prev_field = form->itemAt(r - 1, QFormLayout::SpanningRole);
      }
      if (!prev_field) {
        form->insertRow(r, btn);
        continue;
      }

      if (auto* existing_h = qobject_cast<QBoxLayout*>(prev_field->layout())) {
        tag_layout_setting_key(existing_h, setting_key);
        existing_h->addSpacing(kResetSpacing);
        existing_h->addWidget(btn, 0, Qt::AlignRight | Qt::AlignVCenter);
      } else if (QWidget* field_w = prev_field->widget()) {
        tag_setting_key_recursive(field_w, setting_key);
        const bool is_spanning = (form->itemAt(r - 1, QFormLayout::SpanningRole) == prev_field);
        form->removeItem(prev_field);
        delete prev_field;

        auto* row_h = new QHBoxLayout();
        row_h->setContentsMargins(0, 0, 0, 0);
        row_h->setSpacing(kResetSpacing);

        QSizePolicy sp = field_w->sizePolicy();
        sp.setHorizontalPolicy(QSizePolicy::Expanding);
        field_w->setSizePolicy(sp);

        row_h->addWidget(field_w, 1);
        row_h->addWidget(btn, 0, Qt::AlignRight | Qt::AlignVCenter);

        if (is_spanning) {
          form->setLayout(r - 1, QFormLayout::SpanningRole, row_h);
        } else {
          form->setLayout(r - 1, QFormLayout::FieldRole, row_h);
        }
      }
    }
  }
}

QScrollArea* find_enclosing_scroll_area(QWidget* container) {
  QWidget* p = container ? container->parentWidget() : nullptr;
  while (p) {
    if (auto* sa = qobject_cast<QScrollArea*>(p)) {
      return sa;
    }
    p = p->parentWidget();
  }
  return nullptr;
}

void activate_container_layouts(QWidget* container) {
  if (!container) return;
  const auto groups = container->findChildren<QGroupBox*>();
  for (QGroupBox* gb : groups) {
    if (gb->layout()) {
      gb->layout()->activate();
    }
  }
  if (container->layout()) {
    container->layout()->activate();
  }
  container->adjustSize();
}

struct ActiveContainerEntry {
  QPointer<QWidget> widget;
  uint64_t instance_id = 0;
};

struct ScrollAreaState {
  QPointer<QScrollArea> area;
  QPointer<QWidget> current_container;
  ViewportAnchorSnapshot pending_snap;
  uint64_t generation = 0;
  bool has_pending_snap = false;
  bool restoring_scroll = false;
  bool user_scrolled = false;
};

std::mutex g_containers_mutex;
std::vector<ActiveContainerEntry> g_active_containers;
std::vector<ScrollAreaState> g_scroll_states;

ScrollAreaState* find_or_create_scroll_state(QScrollArea* sa) {
  if (!sa) return nullptr;
  g_scroll_states.erase(
      std::remove_if(g_scroll_states.begin(), g_scroll_states.end(),
                     [](const ScrollAreaState& s) { return s.area.isNull(); }),
      g_scroll_states.end());
  for (auto& s : g_scroll_states) {
    if (s.area.data() == sa) return &s;
  }
  g_scroll_states.push_back(ScrollAreaState{sa});
  return &g_scroll_states.back();
}

ScrollAreaState* find_scroll_state(QScrollArea* sa) {
  if (!sa) return nullptr;
  for (auto& s : g_scroll_states) {
    if (s.area.data() == sa) return &s;
  }
  return nullptr;
}

void track_container(QWidget* w, uint64_t instance_id) {
  std::lock_guard<std::mutex> lock(g_containers_mutex);
  g_active_containers.erase(
      std::remove_if(g_active_containers.begin(), g_active_containers.end(),
                     [&](const ActiveContainerEntry& e) {
                       return e.widget.isNull() || e.widget.data() == w;
                     }),
      g_active_containers.end());
  g_active_containers.push_back({w, instance_id});
}

QWidget* find_face_lock_ancestor(QWidget* w) {
  QWidget* cur = w;
  while (cur) {
    if (cur->objectName() == QStringLiteral("PropertiesContainer") &&
        cur->property("facelock_verified").toBool()) {
      return cur;
    }
    cur = cur->parentWidget();
  }
  return nullptr;
}

void hook_scroll_area_once(QScrollArea* sa) {
  if (!sa || sa->property("facelock_scroll_hooked").toBool()) return;
  sa->setProperty("facelock_scroll_hooked", true);

  if (QScrollBar* vbar = sa->verticalScrollBar()) {
    QPointer<QScrollArea> sa_guard(sa);
    QObject::connect(vbar, &QScrollBar::sliderPressed, sa, [sa_guard]() {
      if (!sa_guard) return;
      if (ScrollAreaState* st = find_scroll_state(sa_guard.data())) {
        st->user_scrolled = true;
        st->has_pending_snap = false;
      }
    });
    QObject::connect(vbar, &QScrollBar::valueChanged, sa, [sa_guard](int) {
      if (!sa_guard) return;
      ScrollAreaState* st = find_scroll_state(sa_guard.data());
      if (!st || st->restoring_scroll) return;
      if (st->current_container && st->current_container->isVisible()) {
        st->pending_snap = capture_viewport_anchor(st->current_container.data());
        st->has_pending_snap = st->pending_snap.valid;
      }
    });
  }
}

class CompactResetEventFilter final : public QObject {
public:
  explicit CompactResetEventFilter(QObject* parent = nullptr) : QObject(parent) {}

protected:
  bool eventFilter(QObject* obj, QEvent* ev) override {
    const QEvent::Type t = ev->type();
    if (t == QEvent::Show || t == QEvent::Polish) {
      if (auto* w = qobject_cast<QWidget*>(obj)) {
        if (w->objectName() == QStringLiteral("PropertiesContainer") &&
            !w->property("facelock_compact_scheduled").toBool()) {
          w->setProperty("facelock_compact_scheduled", true);
          QPointer<QWidget> guard(w);
          QMetaObject::invokeMethod(
              w,
              [guard]() {
                if (!guard) return;
                guard->setProperty("facelock_compact_scheduled", false);
                decorate_face_lock_properties_container(guard.data(), nullptr);
              },
              Qt::QueuedConnection);
        }
      }
    } else if (t == QEvent::MouseButtonPress || t == QEvent::KeyPress) {
      if (auto* w = qobject_cast<QWidget*>(obj)) {
        if (QWidget* container = find_face_lock_ancestor(w)) {
          if (QScrollArea* sa = find_enclosing_scroll_area(container)) {
            if (ScrollAreaState* st = find_scroll_state(sa)) {
              st->pending_snap = capture_viewport_anchor(container);
              st->has_pending_snap = st->pending_snap.valid;
              st->user_scrolled = false;
            }
          }
        }
      }
    } else if (t == QEvent::Wheel) {
      if (auto* w = qobject_cast<QWidget*>(obj)) {
        if (QScrollArea* sa = qobject_cast<QScrollArea*>(w->parentWidget())) {
          if (ScrollAreaState* st = find_scroll_state(sa)) {
            st->user_scrolled = true;
            st->has_pending_snap = false;
          }
        }
      }
    }
    return QObject::eventFilter(obj, ev);
  }
};

CompactResetEventFilter* g_event_filter = nullptr;

} // namespace

ViewportAnchorSnapshot capture_viewport_anchor(QWidget* container) {
  ViewportAnchorSnapshot snap;
  if (!container) return snap;
  QScrollArea* sa = find_enclosing_scroll_area(container);
  if (!sa || !sa->viewport()) return snap;

  QWidget* vp = sa->viewport();
  const int vp_h = vp->height();
  snap.scroll_area = sa;
  snap.old_vscroll = sa->verticalScrollBar() ? sa->verticalScrollBar()->value() : 0;
  snap.old_hscroll = sa->horizontalScrollBar() ? sa->horizontalScrollBar()->value() : 0;

  struct Candidate {
    QWidget* widget = nullptr;
    QString id;
    int content_y = 0;
    int vp_y = 0;
  };
  std::vector<Candidate> candidates;
  const auto widgets = container->findChildren<QWidget*>();
  for (QWidget* w : widgets) {
    const QVariant aid = w->property("facelock_anchor_id");
    if (!aid.isValid()) continue;
    const QString id = aid.toString();
    if (id.isEmpty() || !w->isVisibleTo(container)) continue;
    const int cy = w->mapTo(container, QPoint(0, 0)).y();
    const int vy = w->mapTo(vp, QPoint(0, 0)).y();
    candidates.push_back({w, id, cy, vy});
  }
  if (candidates.empty()) return snap;

  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate& a, const Candidate& b) { return a.content_y < b.content_y; });

  // 1. Prefer currently focused Face Lock property if visible in viewport.
  QString focused_id;
  if (QWidget* fw = QApplication::focusWidget()) {
    if (container->isAncestorOf(fw)) {
      const QVariant fkey = fw->property("facelock_setting_key");
      if (fkey.isValid()) {
        focused_id = fkey.toString();
      } else if (fw->property("facelock_anchor_id").isValid()) {
        focused_id = fw->property("facelock_anchor_id").toString();
      }
      snap.focused_setting_key = focused_id;
    }
  }

  int chosen = -1;
  if (!focused_id.isEmpty()) {
    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
      if (candidates[i].id == focused_id &&
          candidates[i].vp_y >= 0 && candidates[i].vp_y < vp_h) {
        chosen = i;
        break;
      }
    }
  }
  // 2. Otherwise first substantially visible property in viewport.
  if (chosen < 0) {
    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
      if (candidates[i].vp_y >= 0 && candidates[i].vp_y < vp_h) {
        chosen = i;
        break;
      }
    }
  }
  // 3. Otherwise partially visible or nearest candidate.
  if (chosen < 0) {
    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
      if (candidates[i].vp_y + candidates[i].widget->height() > 0 && candidates[i].vp_y < vp_h) {
        chosen = i;
        break;
      }
    }
  }
  if (chosen < 0) chosen = 0;

  snap.anchor_id = candidates[chosen].id;
  snap.anchor_viewport_y = candidates[chosen].vp_y;
  for (int offset : {1, -1, 2, -2}) {
    const int idx = chosen + offset;
    if (idx >= 0 && idx < static_cast<int>(candidates.size())) {
      snap.fallback_anchors.emplace_back(candidates[idx].id, candidates[idx].vp_y);
    }
  }
  snap.valid = true;
  return snap;
}

bool restore_viewport_anchor(QWidget* container, const ViewportAnchorSnapshot& snap) {
  if (!container || !snap.valid) return false;
  QScrollArea* sa = snap.scroll_area ? snap.scroll_area.data() : find_enclosing_scroll_area(container);
  if (!sa || !sa->verticalScrollBar()) return false;

  activate_container_layouts(container);

  QString target_id = snap.anchor_id;
  int saved_vp_y = snap.anchor_viewport_y;

  auto find_anchor_widget = [&](const QString& id) -> QWidget* {
    if (id.isEmpty()) return nullptr;
    const auto widgets = container->findChildren<QWidget*>();
    for (QWidget* w : widgets) {
      if (w->property("facelock_anchor_id").toString() == id && w->isVisibleTo(container)) {
        return w;
      }
    }
    return nullptr;
  };

  QWidget* anchor_w = find_anchor_widget(target_id);
  if (!anchor_w) {
    for (const auto& fb : snap.fallback_anchors) {
      anchor_w = find_anchor_widget(fb.first);
      if (anchor_w) {
        saved_vp_y = fb.second;
        break;
      }
    }
  }

  QScrollBar* vbar = sa->verticalScrollBar();
  int target_v = snap.old_vscroll;
  if (anchor_w) {
    const int new_content_y = anchor_w->mapTo(container, QPoint(0, 0)).y();
    target_v = new_content_y - saved_vp_y;
  }
  target_v = std::clamp(target_v, vbar->minimum(), vbar->maximum());

  ScrollAreaState* st = find_scroll_state(sa);
  if (st) st->restoring_scroll = true;
  vbar->setValue(target_v);
  if (sa->horizontalScrollBar()) {
    QScrollBar* hbar = sa->horizontalScrollBar();
    hbar->setValue(std::clamp(snap.old_hscroll, hbar->minimum(), hbar->maximum()));
  }
  if (st) st->restoring_scroll = false;
  return true;
}

bool sync_preset_combobox_in_place(uint64_t instance_id,
                                   std::string_view preset_key,
                                   std::string_view new_value) {
  if (!QApplication::instance() || instance_id == 0) return false;
  QPointer<QWidget> target_container;
  {
    std::lock_guard<std::mutex> lock(g_containers_mutex);
    for (const auto& entry : g_active_containers) {
      if (!entry.widget.isNull() && entry.instance_id == instance_id) {
        target_container = entry.widget;
        break;
      }
    }
  }
  if (target_container.isNull()) return false;

  const QString qkey = QString::fromUtf8(preset_key.data(), static_cast<int>(preset_key.size()));
  const QString qval = QString::fromUtf8(new_value.data(), static_cast<int>(new_value.size()));
  const auto combos = target_container->findChildren<QComboBox*>();
  for (QComboBox* combo : combos) {
    if (combo->property("facelock_setting_key").toString() == qkey) {
      for (int i = 0; i < combo->count(); ++i) {
        if (combo->itemData(i).toString() == qval) {
          if (combo->currentIndex() != i) {
            const QSignalBlocker blocker(combo);
            combo->setCurrentIndex(i);
          }
          return true;
        }
      }
    }
  }
  return false;
}

void update_container_icon_states(QWidget* container, const FilterSettings& settings) {
  if (!container) return;
  const QPalette pal = container->palette();
  uint64_t inst_id = container->property("facelock_instance_id").toULongLong();

  std::string cfg_name;
  std::string cfg_status;
  bool has_undo = false;
  const bool has_inst_ui = (inst_id != 0) &&
                           get_filter_instance_preset_ui_state(inst_id, cfg_name, cfg_status, has_undo);

  const auto buttons = container->findChildren<QPushButton*>();
  for (QPushButton* btn : buttons) {
    uint64_t inst = 0;
    QString reset_id;
    QString clean_tip;
    if (!extract_reset_metadata(btn, inst, reset_id, clean_tip)) continue;
    if (reset_id == QStringLiteral("reset_all_settings")) continue;
    if (reset_id.startsWith(QStringLiteral("preset_action_"))) {
      if (reset_id == QStringLiteral("preset_action_undo") && has_inst_ui) {
        btn->setEnabled(has_undo);
      }
      continue;
    }

    bool at_default = true;
    const std::string id_str = reset_id.toStdString();
    if (const SettingDescriptor* sd = find_setting_by_reset_button(id_str)) {
      at_default = is_setting_at_default(settings, sd->key);
    } else if (const GroupResetDescriptor* gd = find_group_by_reset_button(id_str)) {
      at_default = is_group_at_default(settings, gd->group);
    } else if (const SubgroupResetDescriptor* sgd = find_subgroup_by_reset_button(id_str)) {
      at_default = is_subgroup_at_default(settings, sgd->subgroup);
    }

    btn->setIcon(make_reset_arrow_icon(pal, !at_default));
    btn->setProperty("facelock_modified_state", !at_default);
  }

  // Update Configuration Presets read-only info labels in place without rebuilding layout.
  static const QRegularExpression info_re(QStringLiteral("<!--fl:inst=(\\d+);id=(preset_info_[^>]+)-->"));
  const auto labels = container->findChildren<QLabel*>();
  for (QLabel* lbl : labels) {
    QString info_id = lbl->property("facelock_preset_info").toString();
    if (info_id.isEmpty()) {
      const QRegularExpressionMatch m = info_re.match(lbl->text());
      if (m.hasMatch()) {
        info_id = m.captured(2);
        lbl->setProperty("facelock_preset_info", info_id);
        QString clean = lbl->text();
        clean.remove(info_re);
        if (clean.startsWith(QStringLiteral("<span>")) && clean.endsWith(QStringLiteral("</span>"))) {
          clean = clean.mid(6, clean.size() - 13);
        }
        lbl->setText(clean);
      }
    }
    if (!has_inst_ui || info_id.isEmpty()) continue;
    if (info_id == QStringLiteral("preset_info_name")) {
      lbl->setText(QString::fromUtf8(cfg_name.c_str()));
    } else if (info_id == QStringLiteral("preset_info_status")) {
      lbl->setText(QString::fromUtf8(cfg_status.c_str()));
    }
  }
}

bool decorate_face_lock_properties_container(QWidget* container,
                                             const FilterSettings* settings_override) {
  if (!container) return false;

  // Verify unambiguously that this PropertiesContainer belongs to OBS Face Lock.
  uint64_t detected_inst = 0;
  bool is_face_lock = container->property("facelock_verified").toBool();
  if (is_face_lock) {
    detected_inst = container->property("facelock_instance_id").toULongLong();
  } else {
    const auto buttons = container->findChildren<QPushButton*>();
    for (QPushButton* btn : buttons) {
      uint64_t inst = 0;
      QString reset_id;
      QString clean_tip;
      if (extract_reset_metadata(btn, inst, reset_id, clean_tip)) {
        is_face_lock = true;
        detected_inst = inst;
        break;
      }
    }
  }
  if (!is_face_lock) return false;

  container->setProperty("facelock_verified", true);
  container->setProperty("facelock_instance_id", static_cast<qulonglong>(detected_inst));

  const bool newly_compacted = !container->property("facelock_compact_applied").toBool();
  if (newly_compacted) {
    // Compact nested QGroupBox form layouts and the top-level QFormLayout.
    const auto forms = container->findChildren<QFormLayout*>();
    for (QFormLayout* form : forms) {
      compact_form_layout(form);
    }
    container->setProperty("facelock_compact_applied", true);
    activate_container_layouts(container);
  }

  FilterSettings current = factory_default_settings();
  if (settings_override) {
    current = *settings_override;
  } else if (detected_inst != 0) {
    get_filter_instance_settings(detected_inst, current);
  }
  update_container_icon_states(container, current);

  if (!settings_override) {
    track_container(container, detected_inst);

    if (newly_compacted) {
      if (QScrollArea* sa = find_enclosing_scroll_area(container)) {
        hook_scroll_area_once(sa);
        if (ScrollAreaState* st = find_or_create_scroll_state(sa)) {
          st->current_container = container;
          ++st->generation;
          if (st->has_pending_snap && !st->user_scrolled) {
            const ViewportAnchorSnapshot snap = st->pending_snap;
            const uint64_t gen = st->generation;
            restore_viewport_anchor(container, snap);
            QPointer<QWidget> cguard(container);
            QPointer<QScrollArea> sguard(sa);
            QMetaObject::invokeMethod(
                container,
                [cguard, sguard, snap, gen]() {
                  if (cguard.isNull() || sguard.isNull()) return;
                  ScrollAreaState* st2 = find_scroll_state(sguard.data());
                  if (!st2 || st2->generation != gen || st2->user_scrolled) return;
                  restore_viewport_anchor(cguard.data(), snap);
                  st2->has_pending_snap = false;
                },
                Qt::QueuedConnection);
          } else {
            st->has_pending_snap = false;
          }
        }
      }
    }
  }
  return true;
}

void notify_compact_reset_settings_changed(uint64_t instance_id) {
  if (!QApplication::instance()) return;
  FilterSettings s = factory_default_settings();
  if (!get_filter_instance_settings(instance_id, s)) return;

  std::vector<QPointer<QWidget>> targets;
  {
    std::lock_guard<std::mutex> lock(g_containers_mutex);
    for (const auto& entry : g_active_containers) {
      if (!entry.widget.isNull() && entry.instance_id == instance_id) {
        targets.push_back(entry.widget);
      }
    }
  }
  for (const QPointer<QWidget>& w : targets) {
    if (w.isNull()) continue;
    QMetaObject::invokeMethod(
        w.data(),
        [w, s]() {
          if (!w.isNull()) {
            update_container_icon_states(w.data(), s);
          }
        },
        Qt::QueuedConnection);
  }
}

void install_compact_reset_adapter() {
  if (g_event_filter || !QApplication::instance()) return;
  g_event_filter = new CompactResetEventFilter(QApplication::instance());
  QApplication::instance()->installEventFilter(g_event_filter);
}

void uninstall_compact_reset_adapter() {
  if (g_event_filter) {
    if (QApplication::instance()) {
      QApplication::instance()->removeEventFilter(g_event_filter);
    }
    delete g_event_filter;
    g_event_filter = nullptr;
  }
  {
    std::lock_guard<std::mutex> lock(g_containers_mutex);
    g_active_containers.clear();
  }
  g_scroll_states.clear();
}

} // namespace face_lock
