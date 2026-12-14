#include "filter/settings-registry.hpp"
#include "ui/compact-reset-layout.hpp"
#include "ui/properties.hpp"

#include <obs-module.h>

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QScrollArea>
#include <QScrollBar>
#include <QSlider>
#include <QSpinBox>
#include <iostream>
#include <stdexcept>

#include <algorithm>
#include <cmath>
#include <set>

const char* obs_module_text(const char* key) {
  return key;
}

using namespace face_lock;

namespace {

void populate_qt_from_obs_props(obs_properties_t* props,
                                QFormLayout* form,
                                int& out_click_counter) {
  obs_property_t* p = obs_properties_first(props);
  while (p) {
    const obs_property_type t = obs_property_get_type(p);
    const char* desc = obs_property_description(p);
    const char* ldesc = obs_property_long_description(p);
    const QString qdesc = QString::fromUtf8(desc ? desc : "");
    const QString qtip = QString::fromUtf8(ldesc ? ldesc : "");

    if (t == OBS_PROPERTY_GROUP) {
      auto* gb = new QGroupBox(qdesc);
      auto* sub = new QFormLayout();
      sub->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
      gb->setLayout(sub);
      populate_qt_from_obs_props(obs_property_group_content(p), sub, out_click_counter);
      form->setWidget(form->rowCount(), QFormLayout::SpanningRole, gb);
    } else if (t == OBS_PROPERTY_BUTTON) {
      auto* btn = new QPushButton(qdesc);
      btn->setToolTip(qtip);
      QObject::connect(btn, &QPushButton::clicked, [&out_click_counter]() { ++out_click_counter; });
      form->addRow(new QLabel(), btn);
    } else if (t == OBS_PROPERTY_BOOL) {
      auto* cb = new QCheckBox(qdesc);
      form->addRow(new QLabel(), cb);
    } else if (t == OBS_PROPERTY_LIST) {
      auto* combo = new QComboBox();
      const size_t cnt = obs_property_list_item_count(p);
      const obs_combo_format fmt = obs_property_list_format(p);
      for (size_t i = 0; i < cnt; ++i) {
        const char* item_name = obs_property_list_item_name(p, i);
        if (fmt == OBS_COMBO_FORMAT_STRING) {
          const char* item_val = obs_property_list_item_string(p, i);
          combo->addItem(QString::fromUtf8(item_name ? item_name : ""),
                         QString::fromUtf8(item_val ? item_val : ""));
        } else {
          combo->addItem(QString::fromUtf8(item_name ? item_name : ""));
        }
      }
      if (cnt == 0) combo->addItem(QStringLiteral("Item"));
      form->addRow(new QLabel(qdesc), combo);
    } else if (t == OBS_PROPERTY_INT) {
      auto* h = new QHBoxLayout();
      h->addWidget(new QSlider(Qt::Horizontal));
      h->addWidget(new QSpinBox());
      form->addRow(new QLabel(qdesc), h);
    } else if (t == OBS_PROPERTY_FLOAT) {
      auto* h = new QHBoxLayout();
      h->addWidget(new QSlider(Qt::Horizontal));
      h->addWidget(new QDoubleSpinBox());
      form->addRow(new QLabel(qdesc), h);
    } else if (t == OBS_PROPERTY_PATH) {
      auto* h = new QHBoxLayout();
      h->addWidget(new QLineEdit());
      h->addWidget(new QPushButton(QStringLiteral("Browse")));
      form->addRow(new QLabel(qdesc), h);
    } else if (t == OBS_PROPERTY_TEXT) {
      form->addRow(new QLabel(qdesc), new QLabel(QStringLiteral("Status")));
    }

    obs_property_next(&p);
  }
}

} // namespace

// Use the same Widgets SDK shipped for OBS. The OBS SDK omits QtTest.
#define REQUIRE(condition) \
  do { if (!(condition)) throw std::runtime_error(#condition); } while (false)
#define REQUIRE_EQUAL(actual, expected) REQUIRE((actual) == (expected))

namespace {
  void test_unrelated_container_untouched() {
    QWidget other;
    other.setObjectName(QStringLiteral("PropertiesContainer"));
    auto* form = new QFormLayout(&other);
    auto* cb = new QCheckBox(QStringLiteral("Some Filter Option"));
    auto* btn = new QPushButton(QStringLiteral("Reset"));
    btn->setToolTip(QStringLiteral("Unrelated plugin reset button"));
    form->addRow(cb);
    form->addRow(btn);

    REQUIRE(!decorate_face_lock_properties_container(&other));
    REQUIRE_EQUAL(btn->text(), QStringLiteral("Reset"));
    REQUIRE_EQUAL(form->rowCount(), 2);
  }

  void test_full_face_lock_compaction_alignment_and_states() {
    obs_properties_t* obs_props = create_filter_properties({}, nullptr, 42);
    REQUIRE(obs_props != nullptr);

    QWidget container;
    container.setObjectName(QStringLiteral("PropertiesContainer"));
    container.resize(560, 900);
    auto* top_form = new QFormLayout(&container);
    top_form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

    int click_count = 0;
    populate_qt_from_obs_props(obs_props, top_form, click_count);

    FilterSettings def = factory_default_settings();
    REQUIRE(decorate_face_lock_properties_container(&container, &def));

    // Layout geometry calculation in offscreen mode
    container.show();
    QApplication::processEvents();

    // Verify idempotency: re-running decoration does not duplicate anything
    REQUIRE(decorate_face_lock_properties_container(&container, &def));

    std::set<QString> prop_resets;
    std::set<QString> group_resets;
    std::set<QString> subgroup_resets;
    bool saw_reset_all = false;

    const auto buttons = container.findChildren<QPushButton*>();
    for (QPushButton* btn : buttons) {
      const QString rid = btn->property("facelock_reset_id").toString();
      if (rid.isEmpty()) continue;

      REQUIRE(!btn->toolTip().contains(QStringLiteral("<!--fl:")));
      REQUIRE(!btn->toolTip().contains(QStringLiteral("FaceLock.ResetProp.")));

      if (rid == QStringLiteral("reset_all_settings")) {
        saw_reset_all = true;
        REQUIRE_EQUAL(btn->text(), QStringLiteral("Reset All Settings"));
        continue;
      }
      if (rid.startsWith(QStringLiteral("preset_action_"))) {
        continue;
      }

      REQUIRE_EQUAL(btn->size(), QSize(24, 24));
      REQUIRE_EQUAL(btn->iconSize(), QSize(16, 16));
      REQUIRE(btn->isFlat());
      REQUIRE(!btn->icon().isNull());
      REQUIRE(btn->text().isEmpty());
      REQUIRE_EQUAL(btn->property("facelock_modified_state").toBool(), false);

      if (rid.startsWith(QStringLiteral("reset_property_"))) prop_resets.insert(rid);
      else if (rid.startsWith(QStringLiteral("reset_group_"))) group_resets.insert(rid);
      else if (rid.startsWith(QStringLiteral("reset_subgroup_"))) subgroup_resets.insert(rid);
    }

    REQUIRE_EQUAL(prop_resets.size(), size_t(96));
    REQUIRE_EQUAL(group_resets.size(), size_t(9));
    REQUIRE_EQUAL(subgroup_resets.size(), size_t(12));
    REQUIRE(saw_reset_all);

    // Verify Configuration Presets side-by-side buttons exist without reset icons
    QPushButton* imp_btn = nullptr;
    QPushButton* exp_btn = nullptr;
    QPushButton* undo_btn = nullptr;
    for (QPushButton* btn : buttons) {
      const QString rid = btn->property("facelock_reset_id").toString();
      if (rid == QStringLiteral("preset_action_import")) imp_btn = btn;
      else if (rid == QStringLiteral("preset_action_export")) exp_btn = btn;
      else if (rid == QStringLiteral("preset_action_undo")) undo_btn = btn;
    }
    REQUIRE(imp_btn && exp_btn && undo_btn);
    REQUIRE(imp_btn->text().contains(QStringLiteral("Import Preset")));
    REQUIRE(exp_btn->text().contains(QStringLiteral("Export Preset")));
    REQUIRE(undo_btn->text().contains(QStringLiteral("Undo Last Import")));
    REQUIRE(imp_btn->parentWidget() == exp_btn->parentWidget());
    REQUIRE_EQUAL(imp_btn->mapTo(&container, QPoint(0, 0)).y(),
                  exp_btn->mapTo(&container, QPoint(0, 0)).y());

    // Check right-column alignment within Stabilization group across checkbox, combo, and slider+spinbox
    QGroupBox* stab_box = nullptr;
    for (QGroupBox* gb : container.findChildren<QGroupBox*>()) {
      if (gb->title() == QStringLiteral("Stabilization")) {
        stab_box = gb;
        break;
      }
    }
    REQUIRE(stab_box != nullptr);
    std::vector<int> right_edges;
    for (QPushButton* btn : stab_box->findChildren<QPushButton*>()) {
      if (btn->property("facelock_reset_id").toString().startsWith(QStringLiteral("reset_property_"))) {
        const QPoint top_right = btn->mapTo(&container, QPoint(btn->width(), 0));
        right_edges.push_back(top_right.x());
      }
    }
    REQUIRE(right_edges.size() == 25);
    const auto [min_it, max_it] = std::minmax_element(right_edges.begin(), right_edges.end());
    REQUIRE((*max_it - *min_it) <= 1);

    // Verify modified vs default icon state transitions
    FilterSettings mod = def;
    mod.fx_eye_size = 0.35f;
    mod.fx_reshape_preset = ReshapingPreset::Custom;
    update_container_icon_states(&container, mod);

    QPushButton* eye_btn = nullptr;
    QPushButton* nose_btn = nullptr;
    QPushButton* fx_grp_btn = nullptr;
    QPushButton* fx_eyes_sub_btn = nullptr;
    for (QPushButton* btn : buttons) {
      const QString rid = btn->property("facelock_reset_id").toString();
      if (rid == QStringLiteral("reset_property_fx_eye_size")) eye_btn = btn;
      else if (rid == QStringLiteral("reset_property_fx_nose_width")) nose_btn = btn;
      else if (rid == QStringLiteral("reset_group_facial_reshaping")) fx_grp_btn = btn;
      else if (rid == QStringLiteral("reset_subgroup_fx_eyes")) fx_eyes_sub_btn = btn;
    }
    REQUIRE(eye_btn && nose_btn && fx_grp_btn && fx_eyes_sub_btn);
    REQUIRE_EQUAL(eye_btn->property("facelock_modified_state").toBool(), true);
    REQUIRE_EQUAL(nose_btn->property("facelock_modified_state").toBool(), false);
    REQUIRE_EQUAL(fx_grp_btn->property("facelock_modified_state").toBool(), true);
    REQUIRE_EQUAL(fx_eyes_sub_btn->property("facelock_modified_state").toBool(), true);
    REQUIRE(fx_grp_btn->isEnabled());

    // Clicking compacted button invokes its original signal exactly once
    eye_btn->click();
    REQUIRE_EQUAL(click_count, 1);

    obs_properties_destroy(obs_props);
  }

  void test_value_only_updates_and_in_place_preset_sync() {
    const uint64_t inst_id = 777;
    obs_properties_t* obs_props = create_filter_properties({}, nullptr, inst_id);
    REQUIRE(obs_props != nullptr);
    obs_data_t* settings = obs_data_create();
    populate_filter_defaults(settings);
    obs_data_set_bool(settings, "fx_reshape_enabled", true);
    obs_data_set_string(settings, "fx_reshape_preset", "natural");
    obs_property_t* p_preset = obs_properties_get(obs_props, "fx_reshape_preset");
    REQUIRE(p_preset != nullptr);
    // Applying a non-Custom preset requires a refresh to populate all preset sliders
    REQUIRE_EQUAL(obs_property_modified(p_preset, settings), true);

    QScrollArea sa;
    sa.resize(520, 420);
    auto* container = new QWidget();
    container->setObjectName(QStringLiteral("PropertiesContainer"));
    container->resize(500, 900);
    auto* top_form = new QFormLayout(container);
    top_form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    int clicks = 0;
    populate_qt_from_obs_props(obs_props, top_form, clicks);
    sa.setWidget(container);
    sa.setWidgetResizable(true);
    sa.show();
    QApplication::processEvents();

    REQUIRE(decorate_face_lock_properties_container(container));
    QApplication::processEvents();

    // Scroll down to middle and verify ordinary value changes / slider drag return false (0 rebuilds, 0 px jump)
    sa.verticalScrollBar()->setValue(180);
    QApplication::processEvents();
    const int scroll_before = sa.verticalScrollBar()->value();

    obs_property_t* p_eye = obs_properties_get(obs_props, "fx_eye_size");
    REQUIRE(p_eye != nullptr);
    for (double val : {15.0, 22.0, 35.0, 40.0}) {
      obs_data_set_double(settings, "fx_eye_size", val);
      const bool needs_rebuild = obs_property_modified(p_eye, settings);
      REQUIRE_EQUAL(needs_rebuild, false);
    }
    QApplication::processEvents();
    REQUIRE_EQUAL(sa.verticalScrollBar()->value(), scroll_before);
    REQUIRE(std::string(obs_data_get_string(settings, "fx_reshape_preset")) == "custom");

    // Verify preset combobox synced to "custom" in place
    QComboBox* preset_combo = nullptr;
    for (QComboBox* c : container->findChildren<QComboBox*>()) {
      if (c->property("facelock_setting_key").toString() == QStringLiteral("fx_reshape_preset")) {
        preset_combo = c;
        break;
      }
    }
    REQUIRE(preset_combo != nullptr);
    REQUIRE(preset_combo->currentData().toString() == QStringLiteral("custom"));

    // Structural visibility toggle (fx_reshape_enabled -> false) SHOULD request refresh
    obs_property_t* p_fx_en = obs_properties_get(obs_props, "fx_reshape_enabled");
    obs_data_set_bool(settings, "fx_reshape_enabled", false);
    REQUIRE_EQUAL(obs_property_modified(p_fx_en, settings), true);

    obs_data_release(settings);
    obs_properties_destroy(obs_props);
  }

  void test_scroll_anchor_preservation_on_structural_refresh() {
    const uint64_t inst_id = 888;
    obs_properties_t* obs_props = create_filter_properties({}, nullptr, inst_id);
    REQUIRE(obs_props != nullptr);

    QScrollArea sa;
    sa.resize(520, 420);

    auto build_container = [&](const FilterSettings& fs) -> QWidget* {
      auto* c = new QWidget();
      c->setObjectName(QStringLiteral("PropertiesContainer"));
      auto* top_form = new QFormLayout(c);
      top_form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
      int clicks = 0;
      populate_qt_from_obs_props(obs_props, top_form, clicks);
      sa.setWidget(c);
      sa.setWidgetResizable(true);
      REQUIRE(decorate_face_lock_properties_container(c, &fs));
      return c;
    };

    FilterSettings fs = factory_default_settings();
    QWidget* c1 = build_container(fs);
    sa.show();
    QApplication::processEvents();

    // Scroll to ~60% down the panel (into Tracking & AI / Processing Backend / Diagnostics)
    const int mid_scroll = (sa.verticalScrollBar()->maximum() * 60) / 100;
    REQUIRE(mid_scroll > 100);
    sa.verticalScrollBar()->setValue(mid_scroll);
    QApplication::processEvents();

    const ViewportAnchorSnapshot snap = capture_viewport_anchor(c1);
    REQUIRE(snap.valid);
    REQUIRE(!snap.anchor_id.isEmpty());

    // Simulate OBS RefreshProperties: destroy c1, build uncompacted c2, jump scrollbar to wrong offset,
    // then decorate c2 + restore_viewport_anchor!
    QWidget* c2 = build_container(fs);
    sa.verticalScrollBar()->setValue(0); // simulate lost/jumped scroll position
    QApplication::processEvents();

    REQUIRE(restore_viewport_anchor(c2, snap));
    QApplication::processEvents();

    // Locate the surviving anchor widget in c2 and verify its viewport-relative Y matches within <= 2 px
    QWidget* restored_anchor = nullptr;
    for (QWidget* w : c2->findChildren<QWidget*>()) {
      if (w->property("facelock_anchor_id").toString() == snap.anchor_id && w->isVisibleTo(c2)) {
        restored_anchor = w;
        break;
      }
    }
    REQUIRE(restored_anchor != nullptr);
    const int restored_vp_y = restored_anchor->mapTo(sa.viewport(), QPoint(0, 0)).y();
    REQUIRE(std::abs(restored_vp_y - snap.anchor_viewport_y) <= 2);

    obs_properties_destroy(obs_props);
  }
} // namespace

int main(int argc, char** argv) {
  QApplication app(argc, argv);
  try {
    test_unrelated_container_untouched();
    test_full_face_lock_compaction_alignment_and_states();
    test_value_only_updates_and_in_place_preset_sync();
    test_scroll_anchor_preservation_on_structural_refresh();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  std::cout << "ALL COMPACT RESET UI TESTS PASSED.\n";
  return 0;
}
