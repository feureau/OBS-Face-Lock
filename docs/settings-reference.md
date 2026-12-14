# Settings Reference

Complete 1-to-1 reference of every OBS Studio property exposed by **Face Lock (NVIDIA Maxine)** (`obs_face_lock_filter`), matching [src/filter/settings-registry.cpp](../src/filter/settings-registry.cpp), [src/ui/properties.cpp](../src/ui/properties.cpp), and [data/locale/en-US.ini](../data/locale/en-US.ini).

## Granular 4-Level Reset System
- **Level 1 — Individual Property Reset:** Every configurable property has a compact `16×16` (`24×24` hit target) counterclockwise reset-arrow icon aligned in a dedicated right-hand column on the same row as its control. Icons appear muted when at factory default and at full foreground contrast when modified, with descriptive tooltips showing the factory default value. Clicking an icon restores only that setting; if it belongs to a preset domain and no longer matches a predefined preset, the preset dropdown automatically switches to `Custom`.
- **Level 2 — Preset Reset:** Clicking the reset icon on a preset dropdown (`Stabilization Preset`, `Reshaping Preset`, `Beauty Preset`) restores the factory-default preset (`Hard Lock` or `Neutral`) **and** applies all preset-owned parameters without altering unrelated settings (such as enable toggles, master strength, zoom, or locks).
- **Level 3 — Group & Subgroup Reset:** Every major section (`Backend Status`, `Stabilization`, `Framing & Output`, `Facial Reshaping`, `Beauty & Retouching`, `Tracking & AI`, `Processing Backend`, `Multi-Person`, `Diagnostics`) and logical subgroup (`Position Lock`, `Scale Lock`, `Rotation Lock`, `Eyes`, `Nose`, `Face Shape`, `Jaw and Chin`, `Lips and Mouth`, `Beauty Quality`, `Skin Texture`, `Skin Tone and Lighting`, `Localized Retouching`) has a compact right-aligned header reset icon. **Reset Facial Reshaping** and **Reset Beauty Settings** remain accessible even when those effects are disabled.
- **Level 4 — Complete Filter Reset:** **Reset All Settings** (explicitly labeled at the bottom of the panel) and the native OBS **Defaults** button restore every plugin setting to the authoritative factory defaults without modifying other OBS filters or deleting diagnostic files. Existing saved configurations retain their explicitly saved values on load.
- **Viewport Stability:** Ordinary value changes (sliders, spinboxes, checkboxes, and `Custom` preset transitions) update runtime settings, preset dropdowns, and reset-icon states **in place** without rebuilding the properties UI. Structural refreshes (showing/hiding dependent controls, applying presets, or resets) preserve the visible property anchor relative to the viewport.
- **Compatibility Fallback:** In builds with `ENABLE_QT=OFF` or if the scoped Qt layout adapter cannot verify a properties container, OBS's native stacked reset buttons remain intact and functional.
- **Portable Configuration Presets:** Use the **Configuration Presets** section near the top of the panel (**Import Preset...**, **Export Preset...**, **Undo Last Import**) to save and share complete `.json` filter configurations. See [configuration-presets.md](configuration-presets.md).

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
| **Lock Scale (Face Size)** | `lock_scale` | Checkbox (`bool`) | `true` | Compensates for camera distance changes |
| **Lock Rotation (Head Roll)** | `lock_rotation` | Checkbox (`bool`) | `true` | Compensates for in-plane head tilt |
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

## 4. Tracking & AI (Lost Face & Model)

| UI Label | Internal Key | Range / Options | Factory Default | Notes |
|---|---|---|---|---|
| **Facial Anchor** | `tracking_anchor` | `Weighted Rigid Landmarks (Default)`, `Nose Bridge`, `Eye Midpoint`, `Bounding Box Center` | `Weighted Rigid Landmarks (Default)` | Weighted = 60% eye midpoint + 40% nose bridge |
| **Detection Resolution (Long Edge)** | `detection_resolution` | `320 px`, `640 px (Default)`, `960 px`, `1280 px`, `Native` (`0`) | `640` | Downscaled inference resolution only; never upscales small sources |
| **Detection Interval (Frames)** | `detection_interval` | `1–10` | `1` | `1` runs Maxine every frame |
| **Landmark Model** | `landmark_count` | `68 points (Performance)`, `126 points (High Detail, Default)` | `126` (`126 points (High Detail, Default)`) | Runs one active model at a time; safely reinitializes Maxine landmark feature and resets transient tracking state while preserving all user settings, presets, mirroring, and framing |
| **Stabilization Geometry** | `stabilization_geometry` | `Rigid (10 points)`, `Extended Rigid (17 points, Default)`, `Adaptive Full Face`, `Full Face (Experimental)` | `Extended Rigid (17 points, Default)` | Selects which landmarks contribute to pose-aware 3D fitting; preserves scale/rotation references on switch |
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
| **Reshaping Preset** | `fx_reshape_preset` | `Neutral`, `Natural`, `Subtle`, `Enhanced`, `Cartoon`, `Custom` | `Neutral` | Independent of Stabilization and Beauty presets |
| **Eye Spacing / Vertical (%)** | `fx_eye_spacing`, `fx_eye_vertical` | `-100% to +100%` | `0%` | Local eye horizontal/vertical positioning |
| **Eye Width / Height / Tilt (%)** | `fx_eye_width`, `fx_eye_height`, `fx_eye_tilt` | `-100% to +100%` | `0%` | Anisotropic eye shape and bounded ±8° tilt |
| **Cheekbone Width (%)** | `fx_cheekbone_width` | `-100% to +100%` | `0%` | Upper/mid-cheek contour adjustment |
| **Jaw Width / Jaw Shape (%)** | `fx_jaw_width`, `fx_jaw_shape` | `-100% to +100%` | `0%` | Lower jaw contour width and angularity |
| **Chin Length / Chin Width (%)** | `fx_chin_length`, `fx_chin_width` | `-100% to +100%` | `0%` | Vertical chin length and horizontal chin width |
| **Lip Size / Thickness / Mouth Width (%)** | `fx_lip_size`, `fx_lip_thickness`, `fx_mouth_width` | `-100% to +100%` | `0%` | Mouth-opening-attenuated lip & mouth reshaping |

---

## 8. Beauty & Retouching (FX5)

| UI Label | Internal Key | Range / Options | Factory Default | Notes |
|---|---|---|---|---|
| **Enable Beauty** | `beauty_enabled` | Checkbox (`bool`) | `false` | Disabled by default; bypasses beauty passes when off |
| **Beauty Preset** | `beauty_preset` | `Neutral`, `Natural`, `Studio`, `Glamour`, `Soft Focus`, `Custom` | `Neutral` | Independent of Stabilization and Reshaping presets |
| **Processing Quality** | `beauty_quality` | `Performance` (`256`), `Balanced` (`384`), `High` (`512`) | `Balanced` | Controls persistent `GS_RGBA16F` ROI resolution |
| **Master Beauty Strength (%)** | `beauty_master_strength` | `0–100%` | `100%` | Global multiplier for all beauty sliders |
| **Skin Smoothing (%)** | `beauty_skin_smoothing` | `0–100%` | `0%` | Multiscale edge-preserving bilateral smoothing |
| **Detail Preservation (%)** | `beauty_detail_preservation` | `0–100%` | `100%` | Fine skin-texture retention |
| **Blemish / Texture Softening (%)** | `beauty_blemish_softening` | `0–100%` | `0%` | Medium-frequency irregularity attenuation |
| **Skin Brightness / Warmth / Saturation (%)** | `beauty_skin_brightness`, `beauty_skin_warmth`, `beauty_skin_saturation` | `-100% to +100%` | `0%` | Localized skin-mask tonal adjustments (skips smoothing passes when smoothing is 0%) |
| **Tone Evenness (%)** | `beauty_tone_evenness` | `0–100%` | `0%` | Broad tonal uniformity within skin mask |
| **Under-Eye Correction (%)** | `beauty_under_eye` | `0–100%` | `0%` | Feathered under-eye lift excluding eyelashes |
| **Highlight Softening / Shine (%)** | `beauty_shine_reduction` | `0–100%` | `0%` | Localized highlight compression |
| **Eye Brightening (%)** | `beauty_eye_brightening` | `0–100%` | `0%` | Conservative inner-eye sclera lift |
| **Teeth Whitening (%)** | `beauty_teeth_whitening` | `0–100%` | `0%` | Conservative low-chroma whitening (active only when mouth is open) |
| **Beauty Filtering Algorithm** | `beauty_filter_algorithm` | `original_bilateral`, `enhanced_bilateral`, `guided_filter`, `fast_guided_filter` | `enhanced_bilateral` | GPU2 skin-smoothing filter algorithm |

### Processing Backends (GPU0–GPU4)

| Setting | Key | Values / Range | Default | Notes |
|---|---|---|---|---|
| **Geometry Processing Backend** | `geometry_backend` | `gpu_compute`, `cpu` | `gpu_compute` | Native D3D11 Compute (`gpu_compute`) or CPU compatibility |
| **Automatic CPU Fallback** | `geometry_auto_fallback` | `true` / `false` | `true` | Falls back to CPU if GPU Compute fails to initialize or execute |
| **Facial Mask Backend** | `facial_mask_backend` | `gpu_atlas`, `analytical` | `gpu_atlas` | Packed `RGBA8` ROI mask atlas with GPU feathering or per-pixel analytical |
| **Deformation Backend** | `deformation_backend` | `auto`, `analytical`, `displacement_map` | `auto` | `Auto` uses `RG16F` displacement map at `≥1440p` or `≥3` active warp groups |
