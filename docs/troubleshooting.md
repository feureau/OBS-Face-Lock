# Troubleshooting Guide

Symptom-based troubleshooting for **OBS Face Lock** on Windows x64.

---

## Installation & Loading

### The filter does not appear in OBS
1. Confirm `obs-face-lock.dll` is at `C:\ProgramData\obs-studio\plugins\obs-face-lock\bin\64bit\obs-face-lock.dll`.
2. Confirm you are running 64-bit OBS Studio (`Help → About`).
3. Restart OBS completely.
4. Open **Help → Log Files → View Current Log** and search for `obs-face-lock`.

### `NVIDIA AR SDK not found` in Backend Status
1. Download and install **NVIDIA Broadcast AR SDK v0.8.7** matching your RTX GPU generation from [NVIDIA Broadcast SDK Resources](https://www.nvidia.com/en-us/geforce/broadcasting/broadcast-sdk/resources/).
2. Verify `C:\Program Files\NVIDIA Corporation\NVIDIA AR SDK\nvARPose.dll` and `NVCVImage.dll` exist.
3. Do **not** install the modern NGC Maxine AR SDK Core for baseline tracking—the baseline backend uses v0.8.7.

---

## Tracking & Framing Behavior

### The filter loads, but does not track my face
1. Verify **Enable Face Lock** and **Lock Position** are checked.
2. Check **Backend Status** in the filter properties—make sure OBS is using the **Direct3D 11** renderer and the SDK status says `ready`.
3. Enable **Show Debug Overlay** temporarily:
   - No cyan/green overlay or red crosshair? Maxine is not detecting a face (improve front lighting, reduce backlighting, or try `Detection Resolution = 960 px`).
   - Enable **Enable Detailed Diagnostics Logging** and check `[diag]` in the OBS log for `interop=1`, `nvar=1`, `faces=1`, and `qual` (`>= 0.15` required).

### My face does not move at `1.00×` zoom
Check **Edge Handling**: `Clamp to source` prevents any translation at `1.00×` zoom when source and output resolutions match. Switch to **Transparent borders** or **Black borders**.

### Tracking feels delayed / lags behind movement
- Switch **Stabilization Preset** from `Balanced Lock` / `Stable Lock` to **Responsive Lock (Low Lag)** or **Hard Lock**.
- Ensure **Detection Interval** is `1` (every frame) and **Maxine Temporal Optimization** is **Off**.
- Note that `Smooth Follow` intentionally introduces slow camera-like lag.

### The frame wobbles while I sit still
- Switch from `Hard Lock` to **Balanced Lock** or **Stable Lock**.
- Test **Lock Position**, **Lock Scale**, and **Lock Rotation** one at a time to see which channel is jittering, then increase that channel's smoothing percentage.

### The image zooms in/out when I turn my head
- Ensure you are on the current build with pose-aware 3D rigid scale estimation (`obs_face_lock_core_tests` verifies `< 2%` scale variation across `±45°` yaw).
- If your face leaves good lighting or turns beyond `65°`, Scale Lock holds the last reliable scale. Turn on **Enable Detailed Diagnostics Logging** and check `ypr` and `res` (fitting residual) in `[diag]`.

### Transparent borders appear black
Transparent pixels (`RGBA 0,0,0,0`) reveal whatever OBS source is **underneath** your camera in the scene's Sources list. If nothing is underneath, the OBS canvas background is black. Add a color source or game capture below your camera to verify.

### Text or logos in my background are backwards
**Mirror horizontally** flips the entire stabilized output image. Uncheck **Mirror horizontally** under **Framing & Output** if you need readable text.

### Image brightness or colors look wrong
The plugin preserves source color space and sRGB encoding (`0 LSB` difference verified in GPU tests). If you ever see a brightness shift, set **Diagnostic Mode** to `Native OBS Passthrough` vs `Captured Texture Passthrough` vs `Full Stabilization (Normal)` and report your OBS version, source type, SDR/HDR settings, and OBS log.

---

## Diagnostic CSV Columns (`%TEMP%\obs-face-lock-diag.csv`)

When **Export Telemetry CSV** is checked, each processed frame appends:
`tick, dt_ms, raw_x, raw_y, filt_x, filt_y, yaw_deg, pitch_deg, roll_deg, residual, raw_scale, filt_scale, raw_rot, filt_rot, tx, ty, infer_ms, total_ms`

All coordinates in the CSV are in unmirrored source pixel space. Uncheck **Export Telemetry CSV** when finished so the file stops growing.
