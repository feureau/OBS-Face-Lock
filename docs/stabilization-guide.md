# Stabilization & Tuning Guide

This guide explains how to choose a preset and fine-tune **Position**, **Scale**, **Rotation**, and **Smoothing** for your specific camera and content.

---

## 1. Presets Compared

| Preset | Best For | Stationary Stability | Movement Responsiveness |
|---|---|---|---|
| **Hard Lock** *(Factory Default)* | Raw same-frame tracking, minimal delay | Exposes raw AI landmark jitter | Immediate |
| **Responsive Lock (Low Lag)** | Live streaming, gaming face-cams, animated speakers | Strong stationary suppression (`~2.65 Hz`) | Very fast (`beta=45`, confidence-gated 20 ms attack boost) |
| **Balanced Lock** | General talking-head, video calls, podcasts | Strong stationary suppression | Moderate (noticeable lag on rapid swings) |
| **Stable Lock** | Stationary presentations, tutorials | Very smooth background (`40%` pos, `85%` scale/rot) | Deliberate / slower |
| **Smooth Follow** | Slow camera-operator-like framing | Very smooth (`85%` pos, `90%` scale/rot) | Slow (`35%` responsiveness) |

---

## 2. Understanding the Smoothing Channels

1. **Position Smoothing (`0–100%`):** Maps nonlinearly from `6.0 Hz` (near `0%`) down to `0.10 Hz` (`100%`). `0%` bypasses filtering completely.
2. **Scale Smoothing (`0–100%`):** Maps nonlinearly from `5.0 Hz` down to `0.08 Hz` in **logarithmic scale space**, preventing asymmetric zoom pumping.
3. **Rotation Smoothing (`0–100%`):** Maps nonlinearly from `5.0 Hz` down to `0.08 Hz` on a **continuous unwrapped roll angle**, preventing `±180°` wrap jumps.
4. **Motion Responsiveness (`0–100%`):** Scales the One Euro Filter velocity coefficient (`beta`). Only applies when **Smoothing Algorithm** is `One Euro Filter (Adaptive)` and **Adaptive Smoothing** is checked.

---

## 3. Step-by-Step Tuning Recipe

1. **Verify Position Lock first:** Disable Scale and Rotation Lock. Switch from `Hard Lock` to `Responsive Lock` or `Balanced Lock`. Move side-to-side and stop abruptly.
   - Too much lag? Lower `Position Smoothing (%)` by `5–10%` or enable **Adaptive Motion Boost**.
   - Too much background shake while still? Raise `Position Smoothing (%)` by `5–10%`.
2. **Add Scale Lock:** Sit at your normal distance, enable **Lock Scale**, then lean forward/back and turn `±45°` left/right.
   - If you see zoom breathing while stationary, raise `Scale Smoothing (%)` (`65% → 80%`).
   - If you turn past `65°` yaw, Scale Lock intentionally holds your last reliable scale.
3. **Add Rotation Lock (optional):** Enable **Lock Rotation** and tilt your head.
   - If background tilting is distracting, lower `Rotation Strength (%)` (e.g., `50%`) or disable Rotation Lock.
4. **Keep `Maxine Temporal Optimization` Off** unless you are specifically testing SDK-level smoothing without custom presets.

## Stabilization Geometry Modes (AI Landmarks vs. Contributing Landmarks)

The **Landmark Model** (`68 points` vs `126 points`) controls how many facial points the NVIDIA Maxine AI detector outputs, whereas **Stabilization Geometry** controls which of those points drive the pose-aware 3D stabilization fit:

- **`Extended Rigid (17 points)` (Factory Default):** Adds subnasale and lower-eyelid rim landmarks to the 10-point rigid core. In synthetic and real-image benchmarks, this reduces raw stationary position/scale jitter by ~28–30% over `Rigid (10 points)` while maintaining expression immunity and pose-invariance.
- **`Rigid (10 points)`:** Uses only the 10 rigid eye-corner, nose-bridge, and nostril landmarks. Immune to speech, smiling, and blinking, with ~1–4 µs CPU geometry cost.
- **`Adaptive Full Face`:** Uses all 68 mapped landmarks with region-normalized budgets, per-landmark confidence, pose-visibility attenuation, dynamic speech/blink attenuation, and IRLS Huber weighting. Useful when partial facial occlusion occurs, while keeping speech/blink drift under ~0.12 px.
- **`Full Face (Experimental)`:** Equal base weights across all 68 mapped landmarks for benchmarking. Shows the lowest stationary noise on a still face but shifts ~4.4 px and ~2.2% scale during speech/blinking; not recommended for live streaming.

> **Debug Overlay Colors:** When **Show Debug Overlay** is enabled, each landmark dot is colored by its active stabilization weight: **green** (`>= 0.60`), **yellow** (`0.20–0.59`), **orange** (`0.02–0.19`), and **red** (`< 0.02`, rejected or unused).
