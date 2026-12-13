# Stabilization Geometry, Smoothing & Diagnostics Architecture

## 1. Confirmed Root Causes Fixed

1. **Pose-Induced Zoom on Head Yaw:** `extract_face_geometry` previously estimated `size_px` solely from 2D horizontal outer-eye distance (`outer_dist * 2.1f`), which foreshortens by `~cos(yaw)` when turning left/right and caused `ScaleLockController` to zoom in. Fixed by using `NvAR_Parameter_Output(Pose)` (`NvAR_Quaternion`) + a 10-point canonical rigid 3D eye+nose template fitted in pixel space via 3-iteration IRLS Huber weighted least squares.
2. **Nonfunctional Smoothing Controls:** Scale and rotation had no temporal filtering in `MotionController`, `HardLock` bypassed smoothing, `OneEuroFilter1D` used `x - x_prev_filtered` instead of canonical `(raw - raw_prev) / dt`, and `MotionController` ignored `dt` when `last_timestamp_ns == 0`. Fixed with independent persistent channels for 2D Position, Log-Scale, and Unwrapped Roll, canonical `LowPassFilter1D` and Casiez et al. (2012) `OneEuroFilter1D`/`2D`, plus `FixedDiagnostic01Hz`.
3. **Frame Wobbling:** Eliminated by combining confidence-weighted rigid anchors, quaternion-derived screen-space roll (immune to yaw foreshortening), IRLS pose-aware scale, independent confidence hold (`ScaleLockController` / `RollLockController`), and 3-channel temporal smoothing.

## 2. Head Pose & 3D Rigid Template

- **Quaternion Convention (`RenderingUtils.cpp`):** Column-major 3×3 OpenGL matrix `R` (`+X` viewer-right, `+Y` up, `+Z` toward camera):
  - `yaw = atan2(R[6], R[8])`
  - `pitch = asin(clamp(-R[7], -1, 1))`
  - `roll_screen = atan2(-R[1], R[0])` (positive clockwise in screen space where `+Y` is down)
- **Canonical 10-point rigid indices:**
  - **68-pt:** `{36, 39, 42, 45, 27, 28, 29, 30, 31, 35}`
  - **126-pt:** `{64, 68, 81, 85, 51, 52, 53, 54, 57, 61}`
- **Weak-perspective IRLS fit:** Projects canonical 3D points `P_i` to screen `q_i = ((R*P_i).x, -(R*P_i).y)` and solves `obs_i ≈ s * q_i + t` with confidence × yaw-occlusion × Huber weights.
- **Independent validity:**
  - `position_valid`: valid finite rigid anchor.
  - `scale_valid`: `reliable_count >= 6`, `|yaw| <= 65°`, `|pitch| <= 45°`, `fitting_residual <= 0.25`. When invalid, `ScaleLockController` holds the last reliable correction instead of resetting to `1.0`.
  - `rotation_valid`: valid quaternion within `|yaw| <= 75°` (or eye-line fallback within `|yaw| <= 50°`). Holds last reliable roll when invalid.

## 3. Smoothing Mappings & Presets

- **Slider `[0..1]` → Min Cutoff (Hz)** (`0%` = bypass):
  - Position: `6.0 * (0.10 / 6.0)^p` (`20% → 2.65 Hz`, `40% → 1.17 Hz`, `85% → 0.19 Hz`)
  - Scale / Roll: `5.0 * (0.08 / 5.0)^p` (`60% → 0.42 Hz`, `65% → 0.34 Hz`, `85% → 0.15 Hz`)
- **Responsiveness `r ∈ [0..1]` → Beta:** `beta_pos = 1.5 * r²` (diagonal-normalized), `beta_scale = 0.5 * r²` (log-scale), `beta_rot = 0.5 * r²` (radians).
- **Presets:** `Hard Lock` (0/0/0/100%, Off), `Responsive Lock` (20/65/60/100%, On + confidence-gated `responsive_motion_boost` with 20 ms attack / 180 ms release, `d_cutoff=2.0 Hz`), `Balanced Lock` (20/65/60/85%, On), `Stable Lock` (40/85/85/75%, On), `Smooth Follow` (85/90/90/35%, On), `Custom`. Presets never alter zoom, target, `mirror_horizontal`, edge handling, or lock toggles.

## 4. Output Mirroring (`mirror_horizontal`)

- **Default:** `false` (checkbox `Mirror horizontally` under Framing & Output).
- **Output-space composition:** Reflection is composed directly into the final affine linear matrix `M` (`sx = -scale` in `edge-solver.cpp`), keeping all Maxine inference, landmark coordinates, pose estimation, smoothing, and reference calibration in the original unmirrored source space.
- When `lock_position` is enabled, reflection pivots around the configured `target_x * Ow` so the face remains pinned at the target; when `lock_position` is disabled, reflection pivots around the output horizontal center.
- `Clamp to source` solves exact 4-corner inverse bounds using the mirrored linear matrix without auto-zoom.
