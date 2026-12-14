#pragma once

#include <string>
#include <string_view>

namespace face_lock {

enum class FileDialogStatus {
  Ok,
  Cancelled,
  Error,
};

// Opens a native Save File dialog on the GUI thread and atomically writes json_content via QSaveFile.
FileDialogStatus show_export_preset_dialog(std::string_view suggested_name,
                                           std::string_view json_content,
                                           std::string& out_saved_name,
                                           std::string& out_error);

// Opens a native Open File dialog on the GUI thread and reads up to max_bytes into out_json_content.
FileDialogStatus show_import_preset_dialog(size_t max_bytes,
                                           std::string& out_json_content,
                                           std::string& out_default_name,
                                           std::string& out_error);

// Presents a concise native feedback message box on the GUI thread.
void show_preset_feedback_dialog(bool is_error,
                                 std::string_view title,
                                 std::string_view message);

} // namespace face_lock
