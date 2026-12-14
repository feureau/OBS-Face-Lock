# Portable JSON Configuration Presets

OBS Face Lock includes a portable JSON configuration preset system (**Configuration Presets**) near the top of the filter properties panel, independent of the **Stabilization Preset**, **Reshaping Preset**, and **Beauty Preset** dropdowns.

## Exporting a Preset
1. Click **Export Preset...** in the **Configuration Presets** section.
2. Choose a destination directory and filename (`.json` is appended automatically).
3. The plugin snapshots all **95** exportable persistent configuration properties (including factory-default, hidden, and disabled-group settings), writes UTF-8 JSON atomically via `QSaveFile`, and updates **Configuration** and **Status** (`Saved`) in place without rebuilding the properties panel.

## Importing a Preset
1. Click **Import Preset...** and select a `.json` preset file (maximum `1 MiB`).
2. The file is strictly parsed, schema-checked, migrated, and validated before any filter setting is touched.
3. All settings are applied in one atomic `obs_source_update` transaction, and the **Configuration** name and **Status** (`Loaded`) update automatically.
4. Once imported, the settings are stored inside your OBS scene/source configuration—the `.json` file does not need to remain on disk.

## Undo Last Import & Status Tracking
- **Status:** Tracks whether the current filter settings match the most recently loaded/saved preset (`Unsaved Configuration`, `Loaded`, `Saved`, or `Modified`). Modifying an exportable setting marks the status `Modified`; resetting it back clears `Modified`.
- **Undo Last Import:** Retains a 1-slot in-memory snapshot of the complete configuration from before the most recent import, allowing you to revert the current filter instance in one atomic transaction.

## JSON Format & Schema Versioning (`schema_version: 1`)
- **`format`:** `"obs-face-lock-preset"`
- **`schema_version`:** `1` (independent of `plugin_version`)
- **`plugin_version`:** Build version that created the file
- **`metadata`:** Optional shareable `name`, `author`, `description`, and `created_utc` (no Windows username, computer name, OBS profile, or camera device IDs)
- **`settings`:** All 95 registered persistent configuration keys from `src/filter/settings-registry.cpp`

### Excluded Runtime & Machine-Specific State
- **Excluded machine-specific path:** `maxine_root` (local NVIDIA AR SDK override path is preserved from the receiving machine on import).
- **Excluded transient runtime state:** Video frames, facial landmarks, head pose, One Euro / GPU temporal state, scale/roll calibration references, effective backend fallback status, and performance telemetry.

### Validation, Migration & Compatibility
- **Strict validation:** Rejects empty/oversized (`> 1 MiB`) files, malformed JSON, duplicate object keys, non-finite numbers, wrong JSON types, invalid enum identifiers, out-of-range values, and `scale_min_correction > scale_max_correction`. Rejected imports leave all current settings unchanged.
- **Backward compatibility:** Legacy keys (`lock_face_size` → `lock_scale`, `stabilize_rotation` → `lock_rotation`) are migrated automatically, and older presets missing newer keys fill those keys from `factory_default_settings()` while preserving all explicitly stored values.
- **Forward compatibility:** Unknown settings in `schema_version: 1` are safely ignored and reported; presets with `schema_version > 1` are rejected as requiring a newer plugin version.

### Example Exported Preset (Abbreviated)
```json
{
  "format": "obs-face-lock-preset",
  "schema_version": 1,
  "plugin_version": "0.1.0",
  "metadata": {
    "name": "Face Lock Preset",
    "author": "",
    "description": "",
    "created_utc": "2026-12-14T08:15:00Z"
  },
  "settings": {
    "enabled": true,
    "lock_position": true,
    "lock_scale": true,
    "lock_rotation": true,
    "stabilization_preset": "hard_lock",
    "smoothing_algorithm": "none",
    "landmark_count": 126,
    "stabilization_geometry": "extended_rigid",
    "geometry_backend": "gpu_compute",
    "geometry_auto_fallback": true,
    "facial_mask_backend": "gpu_atlas",
    "deformation_backend": "auto"
  }
}
```
*(In live exports, `"settings"` contains all 95 exportable keys from the settings registry.)*

## Non-Qt Compatibility & Future Asset Packages
- **`ENABLE_QT=OFF` builds:** Interactive file dialogs require Qt (`ENABLE_QT=ON`); in non-Qt builds, the Import/Export/Undo buttons are disabled with an explanatory tooltip while core serialization remains available.
- **Future FX6–FX12 packages:** Plain `.json` presets are configuration-only. Future asset-bearing effects (2D/3D accessories, sprites, models) are planned to use a separate `.face-lock-package.zip` archive containing `manifest.json`, `preset.json`, and relative `assets/` paths.
