# Settings Reference

Complete 1-to-1 reference of every OBS Studio property exposed by **Face Lock (NVIDIA Maxine)** (`obs_face_lock_filter`), matching [src/ui/properties.cpp](../src/ui/properties.cpp) and [data/locale/en-US.ini](../data/locale/en-US.ini).

---

## 1. Backend Status

| UI Label | Internal Key | Values / Type | Factory Default | Notes |
|---|---|---|---|---|
| **Status** | `backend_status` | Read-only info | Auto-detected | Reports loaded NVIDIA AR SDK version (e.g. `0.8.7.0`) or exact missing/non-D3D11 error |
| **Maxine AR SDK Root (optional override)** | `maxine_root` | Directory path | `""` (empty) | Optional runtime override; leave empty to auto-discover from `NV_AR_SDK_PATH` or `C:\Program Files\NVIDIA Corporation\NVIDIA AR SDK` |

---

## 2. Stabilization

| UI Label | Internal Key | Range / Options | Factory Default | Visibility / Practical Advice |
|---|---|---|---|---|
| **Enable Face Lock** | `enabled` | Checkbox (`bool`) | `true` | Unchecking bypasses the filter completely (`obs_source_skip_video_filter`) |
| **Lock Position** | `lock_position` | Checkbox (`bool`) | `true` | Keeps tracked facial anchor pinned to Target X/Y |
| **Lock Scale (Face Size)** | `lock_scale` | Checkbox (`bool`) | `false` | Compensates for camera distance changes |
| **Lock Rotation (Head Roll)** | `lock_rotation` | Checkbox (`bool`) | `false` | Compensates for in-plane head tilt |
| **Stabilization Preset** | `stabilization_preset` | `Hard Lock (0% Smoothing)`, `Responsive Lock (Low Lag)`, `Balanced Lock`, `Stable Lock`, `Smooth Follow`, `Custom` | `Hard Lock (0% Smoothing)` | Selecting a preset sets smoothing sliders/algorithm without changing Zoom, Target, Mirroring, Edge Handling, or Lock toggles; manual edits switch to `Custom` |
| **Smoothing Algorithm** | `smoothing_algorithm` | `None (Raw)`, `Low-Pass Filter`, `One Euro Filter (Adaptive)`, `Diagnostic Fixed 0.1 Hz` | `None (Raw)` | `Diagnostic Fixed 0.1 Hz` is for developer verification only |
| **Adaptive Smoothing** | `adaptive_smoothing` | Checkbox (`bool`) | `false` | Visible when `One Euro Filter` is selected |
| **Adaptive Motion Boost (Fast Attack)** | `responsive_motion_boost` | Checkbox (`bool`) | `false` | Visible when `One Euro Filter` + `Adaptive Smoothing` are enabled; adds confidence-gated (`>= 0.30`) fast-attack cutoff boost |
| **Position Smoothing (%)** | `position_smoothing` | `0–100%` (step `1%`) | `0%` | Visible when algorithm is `Low-Pass` or `One Euro`; `0%` bypasses filtering |
| **Scale Smoothing (%)** | `scale_smoothing` | `0–100%` (step `1%`) | `0%` | Filters log-scale correction independently |
| **Rotation Smoothing (%)** | `rotation_smoothing` | `0–100%` (step `1%`) | `0%` | Filters unwrapped roll angle independently |
| **Motion Responsiveness (%)** | `motion_responsiveness` | `0–100%` (step `1%`) | `100%` | Visible when `One Euro` + `Adaptive Smoothing` are enabled; scales `beta` |
| **Derivative Cutoff (Hz)** | `derivative_cutoff_hz` | `0.2–10.0 Hz` (step `0.1`) | `1.0 Hz` | Visible when `One Euro` + `Adaptive Smoothing` are enabled |
| **Tracking Mode** | `tracking_mode` | `Hard Lock`, `Adaptive Lock`, `Smooth Follow` | `Hard Lock` | Legacy/advanced controller selector; `Hard Lock` respects explicitly chosen `Smoothing Algorithm` |
| **Adaptive Min Cutoff (Hz)** | `adaptive_min_cutoff_hz` | `0.1–15.0 Hz` | `2.0 Hz` | Visible when `Tracking Mode == Adaptive Lock` |
| **Adaptive Speed Beta** | `adaptive_beta` | `0.0–25.0` | `5.0` | Visible when `Tracking Mode == Adaptive Lock` |
| **Smooth Response Time (ms)** | `smooth_response_ms` | `20–1500 ms` | `200 ms` | Visible when `Tracking Mode == Smooth Follow` |
| **Deadzone (Fraction of Frame)** | `deadzone` | `0.000–0.100` (step `0.002`) | `0.000` | Visible when smoothing or `Adaptive/Smooth` mode is active |
| **Scale Reference** | `scale_reference` | `Capture Current Face Size`, `Custom Face Height` | `Capture Current Face Size` | Visible when `Lock Scale` is enabled |
| **Target Face Height (%)** | `target_face_height` | `5–90%` (step `1%`) | `30%` | Visible when `Scale Reference == Custom Face Height` |
| **Min Scale Correction** | `scale_min_correction` | `0.10–1.00×` | `0.50×` | Visible when `Lock Scale` is enabled |
| **Max Scale Correction** | `scale_max_correction` | `1.00–5.00×` | `3.00×` | Visible when `Lock Scale` is enabled |
| **Rotation Reference** | `rotation_reference` | `Upright (0 deg)`, `Capture Current Angle` | `Upright (0 deg)` | Visible when `Lock Rotation` is enabled |
| **Rotation Strength (%)** | `rotation_strength` | `0–100%` | `100%` | Visible when `Lock Rotation` is enabled |
| **Max Roll Correction (deg)** | `rotation_max_degrees` | `0–180°` | `45°` | Visible when `Lock Rotation` is enabled |

---

## 3. Framing & Output

| UI Label | Internal Key | Range / Options | Factory Default | Notes |
|---|---|---|---|---|
| **Manual Zoom** | `zoom` | `1.00–4.00×` (step `0.01`) | `1.00×` | Independent of Scale Lock |
| **Target X (%)** | `target_x` | `0.0–100.0%` (step `0.5`) | `50.0%` | Horizontal screen target for tracked anchor |
| **Target Y (%)** | `target_y` | `0.0–100.0%` (step `0.5`) | `50.0%` | Vertical screen target for tracked anchor |
| **Mirror horizontally** | `mirror_horizontal` | Checkbox (`bool`) | `false` | Output-space horizontal reflection around Target X (or frame center if Position Lock is off) |
| **Edge Handling** | `edge_handling` | `Transparent borders`, `Black borders`, `Clamp to source` | `Transparent borders` | At `1.00×` zoom with matching aspect, `Clamp to source` permits zero translation |
| **Output Resolution** | `output_resolution` | `Same as Source`, `1920x1080`, `2560x1440`, `3840x2160`, `1080x1920`, `Custom` | `Same as Source` | Output canvas dimensions |
| **Custom Output Width / Height** | `output_width`, `output_height` | `16–7680` (step `2`) | `1920 × 1080` | Visible when `Output Resolution == Custom` |

---

## 4. Tracking Quality & Lost Face

| UI Label | Internal Key | Range / Options | Factory Default | Notes |
|---|---|---|---|---|
| **Facial Anchor** | `tracking_anchor` | `Weighted Rigid Landmarks (Default)`, `Nose Bridge`, `Eye Midpoint`, `Bounding Box Center` | `Weighted Rigid Landmarks (Default)` | Weighted = 60% eye midpoint + 40% nose bridge |
| **Detection Resolution (Long Edge)** | `detection_resolution` | `320 px`, `640 px (Default)`, `960 px`, `1280 px`, `Native` (`0`) | `640` | Downscaled inference resolution only; never upscales small sources |
| **Detection Interval (Frames)** | `detection_interval` | `1–10` | `1` | `1` runs Maxine every frame |
| **Landmark Model** | `landmark_count` | `68 points (Performance)`, `126 points (High Detail)` | `68` (`68 points (Performance)`) | Runs one active model at a time; safely reinitializes Maxine landmark feature and resets transient tracking state while preserving all user settings, presets, mirroring, and framing |
| **Stabilization Geometry** | `stabilization_geometry` | `Rigid (10 points)`, `Extended Rigid (17 points)`, `Adaptive Full Face`, `Full Face (Experimental)` | `Rigid (10 points)` | Selects which landmarks contribute to pose-aware 3D fitting; preserves scale/rotation references on switch |
| **Maxine Temporal Optimization** | `temporal_optimization` | Checkbox (`bool`) | `false` | Enables NVIDIA SDK internal temporal filtering; leave off unless testing |
| **Lost Face Hold (ms)** | `lost_face_hold_ms` | `0–5000 ms` (step `50`) | `500 ms` | Duration to hold last valid pose when face is lost |
| **After Hold Expires** | `lost_face_action` | `Return to Baseline`, `Hold Last Position` | `Return to Baseline` | Behavior after hold timer expires |
| **Return Duration (ms)** | `lost_face_return_ms` | `0–2000 ms` (step `50`) | `300 ms` | Visible when `After Hold Expires == Return to Baseline` |

---

## 5. Multi-Person & Active Speaker *(Gate G4 — Planned)*

These controls (`multi_person`, `target_selection`, `max_tracked_people`) are present in the UI schema for Gate G4 compatibility. Multi-person target switching and Active Speaker Detection are **not yet active** in the current Gate G2 baseline.

---

## 6. Diagnostics

| UI Label | Internal Key | Range / Options | Factory Default | Notes |
|---|---|---|---|---|
| **Diagnostic Mode** | `diagnostic_mode` | `Full Stabilization (Normal)`, `Native OBS Passthrough`, `Captured Texture Passthrough`, `Downscaled Inference Input Preview`, `Forced +200 px Horizontal Shift`, `Face Box & Landmark Overlay (Unstabilized)`, `Anchor & Target Overlay (Unstabilized)` | `Full Stabilization (Normal)` | Isolation modes for debugging rendering vs. tracking |
| **Show Debug Overlay** | `debug_overlay` | Checkbox (`bool`) | `false` | Draws bbox, weight-colored landmarks (green/yellow/orange/red), target (cyan), and anchor (green/red) on GPU output |
| **Enable Detailed Diagnostics Logging** | `performance_logging` | Checkbox (`bool`) | `false` | Rate-limited `[diag]` output every 2 seconds in OBS log |
| **Export Telemetry CSV** | `diagnostic_csv_export` | Checkbox (`bool`) | `false` | Writes per-frame telemetry to `%TEMP%\obs-face-lock-diag.csv` |

---

## 7. Facial Reshaping (FX1–FX3)

| UI Label | Internal Key | Range / Options | Factory Default | Notes |
|---|---|---|---|---|
| **Enable Facial Reshaping** | `fx_reshape_enabled` | Checkbox (`bool`) | `false` | Disabled by default; bypasses `DrawReshape` shader pass when off |
| **Master Reshaping Strength (%)** | `fx_reshape_strength` | `0–100%` | `100%` | Global multiplier for all reshaping sliders |
| **Eye Size (%)** | `fx_eye_size` | `-100% to +100%` | `0%` | Visible when `Independent Eye Adjustment` is off |
| **Independent Eye Adjustment** | `fx_eye_independent` | Checkbox (`bool`) | `false` | Enables separate anatomical Left/Right Eye Size sliders |
| **Left Eye Size (%)** | `fx_eye_left_size` | `-100% to +100%` | `0%` | Anatomical left eye (viewer-right on unmirrored image) |
| **Right Eye Size (%)** | `fx_eye_right_size` | `-100% to +100%` | `0%` | Anatomical right eye (viewer-left on unmirrored image) |
| **Nose Size (%)** | `fx_nose_size` | `-100% to +100%` | `0%` | Overall nasal scaling |
| **Nose Width (%)** | `fx_nose_width` | `-100% to +100%` | `0%` | Lateral nasal width adjustment |
| **Nose Length (%)** | `fx_nose_length` | `-100% to +100%` | `0%` | Vertical nasal length adjustment |
| **Face Width (%)** | `fx_face_width` | `-100% to +100%` | `0%` | Combined cheek + lower-face slimming/widening |
| **Cheek Width (%)** | `fx_cheek_width` | `-100% to +100%` | `0%` | Upper/mid-cheek contour adjustment |
| **Lower Face Width (%)** | `fx_lower_face_width` | `-100% to +100%` | `0%` | Jaw contour adjustment (speech-attenuated) |
