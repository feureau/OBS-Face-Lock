# Documentation Media & Demonstration Checklist

No binary screenshots or demo videos are currently committed to the repository. Capture the following compressed assets from live OBS Studio scenes before publishing a GitHub Release:

## Screenshots (`docs/images/`)
- [ ] `docs/images/filter-properties.png` — OBS **Face Lock (NVIDIA Maxine)** properties panel showing `NVIDIA AR SDK 0.8.7.0 ready`, Presets, Framing (`Mirror horizontally`), and Edge Handling.
- [ ] `docs/images/transparent-borders.png` — Live scene showing a stabilized webcam with **Transparent borders** revealing a colorful background/game layer underneath.
- [ ] `docs/images/tracking-diagnostics.png` — Live scene with **Show Debug Overlay** enabled (bounding box, landmarks, cyan target crosshair, green anchor crosshair).

## Side-by-Side Comparison Clips (`docs/demos/`, short 10–15s MP4/GIF)
- [ ] `docs/demos/face-lock-comparison.mp4` — Unfiltered camera vs. `Hard Lock` at `1.00×` zoom with Transparent borders.
- [ ] `docs/demos/preset-comparison.mp4` — Identical head-movement clip comparing `Responsive Lock` vs. `Balanced Lock` vs. `Smooth Follow`.
- [ ] `docs/demos/scale-rotation-lock.mp4` — Combined Position + Scale + Rotation locking with `±45°` yaw (showing stable scale) and head tilt (showing roll correction).
- [ ] `docs/demos/horizontal-mirror.mp4` — Toggling **Mirror horizontally** live with an off-center target (`25% / 50%`).
