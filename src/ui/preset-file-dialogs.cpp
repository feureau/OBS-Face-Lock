#include "ui/preset-file-dialogs.hpp"

#include <QApplication>
#include <QByteArray>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QMessageBox>
#include <QSaveFile>
#include <QStandardPaths>
#include <QString>
#include <QWidget>

namespace face_lock {
namespace {

QWidget* active_dialog_parent() {
  if (!QApplication::instance()) return nullptr;
  if (QWidget* w = QApplication::activeWindow()) return w;
  return QApplication::activeModalWidget();
}

QString default_preset_dir() {
  QString dir = QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation);
  if (dir.isEmpty()) {
    dir = QStandardPaths::writableLocation(QStandardPaths::HomeLocation);
  }
  return dir;
}

} // namespace

FileDialogStatus show_export_preset_dialog(std::string_view suggested_name,
                                           std::string_view json_content,
                                           std::string& out_saved_name,
                                           std::string& out_error) {
  if (!QApplication::instance()) {
    out_error = "Qt GUI application is not available for file dialogs.";
    return FileDialogStatus::Error;
  }

  QString base_name = suggested_name.empty()
                          ? QStringLiteral("Face Lock Preset")
                          : QString::fromUtf8(suggested_name.data(), static_cast<int>(suggested_name.size()));
  if (base_name == QStringLiteral("Unsaved Configuration")) {
    base_name = QStringLiteral("Face Lock Preset");
  }
  if (!base_name.endsWith(QStringLiteral(".json"), Qt::CaseInsensitive)) {
    base_name += QStringLiteral(".json");
  }

  const QString initial_path = default_preset_dir() + QLatin1Char('/') + base_name;
  QString path = QFileDialog::getSaveFileName(
      active_dialog_parent(),
      QStringLiteral("Export Face Lock Configuration Preset"),
      initial_path,
      QStringLiteral("Face Lock Presets (*.json);;All Files (*)"));
  if (path.isEmpty()) {
    return FileDialogStatus::Cancelled;
  }
  if (!path.endsWith(QStringLiteral(".json"), Qt::CaseInsensitive)) {
    path += QStringLiteral(".json");
  }

  QSaveFile file(path);
  if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
    out_error = ("Unable to open preset file for writing: " + file.errorString()).toStdString();
    return FileDialogStatus::Error;
  }

  const QByteArray bytes(json_content.data(), static_cast<qsizetype>(json_content.size()));
  if (file.write(bytes) != bytes.size()) {
    file.cancelWriting();
    out_error = ("Failed to write preset file: " + file.errorString()).toStdString();
    return FileDialogStatus::Error;
  }
  if (!file.commit()) {
    out_error = ("Failed to commit preset file: " + file.errorString()).toStdString();
    return FileDialogStatus::Error;
  }

  out_saved_name = QFileInfo(path).completeBaseName().toStdString();
  return FileDialogStatus::Ok;
}

FileDialogStatus show_import_preset_dialog(size_t max_bytes,
                                           std::string& out_json_content,
                                           std::string& out_default_name,
                                           std::string& out_error) {
  if (!QApplication::instance()) {
    out_error = "Qt GUI application is not available for file dialogs.";
    return FileDialogStatus::Error;
  }

  const QString path = QFileDialog::getOpenFileName(
      active_dialog_parent(),
      QStringLiteral("Import Face Lock Configuration Preset"),
      default_preset_dir(),
      QStringLiteral("Face Lock Presets (*.json);;All Files (*)"));
  if (path.isEmpty()) {
    return FileDialogStatus::Cancelled;
  }

  QFile file(path);
  if (!file.exists()) {
    out_error = "Selected preset file does not exist.";
    return FileDialogStatus::Error;
  }
  if (file.size() > static_cast<qint64>(max_bytes)) {
    out_error = "Preset file exceeds maximum allowed size (1 MiB).";
    return FileDialogStatus::Error;
  }
  if (!file.open(QIODevice::ReadOnly)) {
    out_error = ("Unable to read preset file: " + file.errorString()).toStdString();
    return FileDialogStatus::Error;
  }

  const QByteArray bytes = file.read(static_cast<qint64>(max_bytes) + 1);
  if (bytes.size() > static_cast<qsizetype>(max_bytes)) {
    out_error = "Preset file exceeds maximum allowed size (1 MiB).";
    return FileDialogStatus::Error;
  }

  out_json_content.assign(bytes.constData(), static_cast<size_t>(bytes.size()));
  out_default_name = QFileInfo(path).completeBaseName().toStdString();
  return FileDialogStatus::Ok;
}

void show_preset_feedback_dialog(bool is_error,
                                 std::string_view title,
                                 std::string_view message) {
  if (!QApplication::instance()) return;
  const QString qt_title = QString::fromUtf8(title.data(), static_cast<int>(title.size()));
  const QString qt_msg = QString::fromUtf8(message.data(), static_cast<int>(message.size()));
  if (is_error) {
    QMessageBox::warning(active_dialog_parent(), qt_title, qt_msg);
  } else {
    QMessageBox::information(active_dialog_parent(), qt_title, qt_msg);
  }
}

} // namespace face_lock
