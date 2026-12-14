# OBS Face Lock

**GPU-accelerated, real-time face stabilization for OBS Studio, powered by NVIDIA Maxine AI.**

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Platform: Windows x64](https://img.shields.io/badge/Platform-Windows%20x64-0078D6.svg)](#system-requirements)
[![OBS Studio: 31.1+ / 33.x](https://img.shields.io/badge/OBS%20Studio-31.1%2B%20%7C%20Direct3D%2011-302E31.svg)](#system-requirements)
[![GPU: NVIDIA RTX](https://img.shields.io/badge/GPU-NVIDIA%20RTX-76B900.svg)](#system-requirements)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](#building-from-source)
[![NVIDIA AR SDK: v0.8.7](https://img.shields.io/badge/NVIDIA%20AR%20SDK-v0.8.7-76B900.svg)](#installation-guide)

OBS Face Lock is a native OBS Studio video effect filter (`Face Lock (NVIDIA Maxine)`) that stabilizes a speaker's face inside the video frame by dynamically transforming the entire image around a tracked facial anchor.

Unlike conventional auto-framing—which slowly pans and crops a camera frame to follow a subject—OBS Face Lock can pin the speaker's face to a fixed screen coordinate on the **same frame** (`1.00×` zoom by default), with optional scale locking, head-roll stabilization, horizontal mirroring, and unrestricted transparent borders.

| Conventional auto-framing | OBS Face Lock |
|---|---|
| Camera gradually pans to follow the subject | Face can remain pinned to a fixed screen coordinate |
| Often introduces delayed camera movement | Supports same-frame positional correction (no intentional frame queue) |
| Typically constrains framing to image edges | Supports unrestricted movement with transparent or black borders |
| Often relies on automatic cropping and zooming | Keeps manual zoom (`1.00×` default) separate from optional scale locking |
| Usually tuned for smooth camera motion | Supports both tight stabilization (`Hard Lock`, `Responsive Lock`) and smooth following |

> [!NOTE]
> OBS Face Lock digitally transforms the 2D camera image—it does **not** physically move your camera or reconstruct pixels that leave the frame. "Same-frame processing" means the plugin does not intentionally buffer video frames for tracking; AI inference, GPU synchronization, and any enabled smoothing still introduce measurable latency.

---

## Table of Contents

- [Visual Demonstrations](#visual-demonstrations)
- [Features](#features)
- [System Requirements](#system-requirements)
- [Installation Guide](#installation-guide)
- [Quick Start](#quick-start)
- [Understanding the Three Stabilization Components](#understanding-the-three-stabilization-components)
- [Stabilization Preset Guide](#stabilization-preset-guide)
- [Smoothing Guide](#smoothing-guide)
- [How to Get the Tracking Behavior You Want](#how-to-get-the-tracking-behavior-you-want)
- [Recommended Configurations](#recommended-configurations)
- [Framing & Edge Handling](#framing--edge-handling)
- [Camera Setup & Advanced Tracking Settings](#camera-setup--advanced-tracking-settings)
- [Troubleshooting](#troubleshooting)
- [Frequently Asked Questions](#frequently-asked-questions)
- [Diagnostics & Reporting Issues](#diagnostics--reporting-issues)
- [Performance & Architecture](#performance--architecture)
- [Building from Source](#building-from-source)
- [Known Limitations & Roadmap](#known-limitations--roadmap)
- [Licensing, Credits & Contributing](#licensing-credits--contributing)

---

## Visual Demonstrations

Screenshot and video comparison captures are tracked in the [Documentation Media Checklist](docs/media-checklist.md) (`docs/images/` and `docs/demos/`). Once captured from live OBS Studio scenes, side-by-side comparisons will cover:
- Unfiltered vs. stabilized footage (`Hard Lock` vs. `Responsive Lock` vs. `Balanced Lock`)
- Combined Position + Scale + Rotation locking
- Unrestricted tracking with Transparent borders over a game/background layer
- Horizontal mirroring (`Mirror horizontally`) and OBS filter properties UI

---

## Features

### Currently Implemented & Tested
- **Real-Time Facial Tracking:** Local GPU-accelerated inference using **NVIDIA Broadcast AR SDK v0.8.7** (`68-point` and `126-point` landmark models + 3D head pose quaternion).
- **Same-Frame GPU Pipeline:** Direct3D 11 ↔ CUDA interoperability (`GS_BGRA_UNORM`) with zero full-frame CPU readbacks in normal operation; final rendering samples the full-resolution original source texture with hardware sRGB/alpha preservation.
- **Pose-Aware 3D Geometry Estimation:** Fits a canonical rigid eye-and-nose template (`Extended Rigid (17 points)` by default; also supports `Rigid (10 points)`, `Adaptive Full Face`, and `Full Face (Experimental)`) using iterative Huber weighted least squares (`IRLS`) so turning your head left/right (`±45°` yaw) or nodding (`±30°` pitch) does not cause false zoom-in.
- **Independent Stabilization Locks:** Toggle **Position Lock**, **Scale Lock**, and **Rotation Lock** (in-plane head roll) independently, with confidence-based hold when scale or roll becomes unreliable at extreme angles.
- **Motion Filtering & Presets:** `Hard Lock` (default, 0% smoothing), `Responsive Lock` (low-lag One Euro + confidence-gated adaptive motion boost), `Balanced Lock`, `Stable Lock`, `Smooth Follow`, and `Custom`, plus standalone **Low-Pass Filter**, **One Euro Filter**, and **Diagnostic Fixed 0.1 Hz** modes.
- **Framing & Mirroring:** Manual zoom (`1.00×–4.00×`), independent Target X/Y (`0–100%`), output-space **Mirror horizontally**, output resolution presets (`Source`, `1080p`, `1440p`, `4K`, `Vertical`, `Custom`), and exact 3-mode edge handling (`Transparent borders`, `Black borders`, `Clamp to source`).
- **Real-Time Facial Reshaping (FX0–FX4):** Single-pass GPU facial deformation sharing the existing Maxine landmark pass (zero extra AI inference, zero extra GPU pass when disabled), with independent **Reshaping Presets** (`Neutral`, `Natural`, `Subtle`, `Enhanced`, `Cartoon`, `Custom`) and **Reset Facial Reshaping**:
  - **Eye Enlargement, Positioning & Shape (FX1, FX4.3):** Shared **Eye Size** or independent **Left / Right Eye Size**, plus **Eye Spacing**, **Eye Vertical Position**, **Eye Width**, **Eye Height**, and **Eye Tilt** (`-100%` to `+100%`).
  - **Nose Reshaping (FX2):** Oriented anisotropic **Nose Size**, **Nose Width**, and **Nose Length** (`-100%` to `+100%`).
  - **Face, Jaw, Cheekbone & Chin (FX3, FX4.1, FX4.4):** **Face Width**, **Cheek Width**, **Cheekbone Width**, **Lower Face Width**, **Jaw Width**, **Jaw Shape**, **Chin Length**, and **Chin Width**.
  - **Lips & Mouth (FX4.2):** **Lip Size**, **Lip Thickness**, and **Mouth Width** with mouth-opening attenuation during speech.
- **Beauty & Retouching (FX5):** GPU-accelerated ROI multiscale edge-preserving skin smoothing & localized retouching with independent **Beauty Presets** (`Neutral`, `Natural`, `Studio`, `Glamour`, `Soft Focus`, `Custom`) and **Processing Quality** (`Performance` `256×256`, `Balanced` `384×384`, `High` `512×512`):
  - **Skin Texture:** **Skin Smoothing**, **Detail Preservation**, **Blemish / Texture Softening**, and **Tone Evenness**.
  - **Skin Tone & Lighting:** **Skin Brightness**, **Skin Warmth**, **Skin Saturation**, and **Highlight Softening / Shine Reduction**.
  - **Localized Retouching:** **Under-Eye Correction**, **Eye Brightening**, and open-mouth **Teeth Whitening**, plus **Beauty Mask Preview** diagnostic mode.
- **Diagnostics:** Optional GPU debug overlay (bbox, landmarks, anchor & target crosshairs), rate-limited OBS `[diag]` logging, 7 diagnostic isolation modes, and optional CSV telemetry export (`%TEMP%\obs-face-lock-diag.csv`).
- **GPU-First Compute & Rendering (GPU0–GPU4):** Native D3D11 Compute (`face-lock-compute.hlsl`) is the production default (`geometry_backend = "gpu_compute"`, automatic CPU fallback enabled), feeding a `64×1` `GS_RGBA32F` parameter texture directly to `mask-atlas.effect` (`RGBA8`), `beauty.effect` (`Enhanced Bilateral`, `Guided Filter`, `Fast Guided Filter`, `Original Bilateral`), `displacement.effect` (`RG16F`), and `stabilize.effect` with zero GPU→CPU→GPU readback. See [GPU Processing Architecture](docs/gpu-processing-architecture.md).

> [!IMPORTANT]
> **Multi-Person Tracking & Active Speaker Detection (ASD)** are **not** yet active. The UI includes a placeholder section for Gate G4, and legacy AR SDK v0.8.7 does not include ASD. See the [Roadmap](#known-limitations--roadmap).

---

## System Requirements

| Component | Requirement | Notes |
|---|---|---|
| **Operating System** | Windows 10 / Windows 11 (64-bit) | Windows x64 only; Linux, macOS, and Windows ARM are not supported |
| **OBS Studio** | OBS Studio 33.0.3 (Direct3D 11 renderer, Qt 6.11.1 runtime) | Primary runtime target: OBS Studio 33.0.3 x64 (`libobs` C ABI + Qt6 `2026-10-23`) |
| **GPU** | NVIDIA GeForce RTX (20 / 30 / 40 / 50 Series) or supported NVIDIA RTX workstation GPU | Required by NVIDIA AR SDK; **tested on NVIDIA GeForce RTX 4070 SUPER** (other RTX models are supported by NVIDIA's SDK but not yet independently benchmarked by this project) |
| **NVIDIA AR SDK** | **NVIDIA Broadcast AR SDK v0.8.7** | Installed separately from the plugin (see below) |
| **NVIDIA Driver** | Recent NVIDIA Game Ready / Studio driver compatible with AR SDK v0.8.7 | Tested on driver `617.42` |

> [!WARNING]
> AMD, Intel, and non-RTX GPUs are **not** supported. If the NVIDIA AR SDK runtime or Direct3D 11 is unavailable, the filter loads safely and passes video through unmodified while reporting the exact status in the filter properties.

---

## Installation Guide

Ordinary OBS users do **not** need Visual Studio, CMake, an NVIDIA Developer account, an NGC API key, or the CUDA Toolkit.

### Step 1 — Install OBS Studio
Download and install OBS Studio (64-bit) from [obsproject.com/download](https://obsproject.com/download). Make sure OBS is using the **Direct3D 11** renderer (default on Windows).

### Step 2 — Install NVIDIA Broadcast AR SDK v0.8.7
1. Visit the official [NVIDIA Broadcast SDK Resources](https://www.nvidia.com/en-us/geforce/broadcasting/broadcast-sdk/resources/) page.
2. Under **AR — Version 0.8.7**, download the redistributable package matching your **NVIDIA RTX GPU generation** (e.g., RTX 20 Series, 30 Series, 40 Series, or 50 Series).
3. Run the installer. It installs the shared runtime DLLs and TensorRT models to `C:\Program Files\NVIDIA Corporation\NVIDIA AR SDK\`.

> [!TIP]
> You do **not** need the NVIDIA Broadcast standalone app, Audio Effects SDK, Video Effects SDK, or the modern NGC Maxine AR SDK Core for baseline face tracking.

### Step 3 — Download or Build OBS Face Lock
- **Prebuilt Releases:** No prebuilt binary release has been published on GitHub Releases yet. Until a release is posted, follow [Building from Source](#building-from-source) and run `.\scripts\install.ps1`.
- **Target Installation Layout:**
  ```text
  C:\ProgramData\obs-studio\plugins\obs-face-lock\
  ├── bin\64bit\obs-face-lock.dll
  └── data\
      ├── effects\
      │   ├── downscale.effect
      │   └── stabilize.effect
      └── locale\
          └── en-US.ini
  ```

### Step 4 — Close OBS & Install
1. **Close OBS Studio completely** before installing or updating so `obs-face-lock.dll` is not locked.
2. Run `.\scripts\install.ps1` (or extract the plugin folder to `C:\ProgramData\obs-studio\plugins\obs-face-lock\`).

### Step 5 — Verify in OBS Studio
1. Launch OBS Studio.
2. Open **Help → Log Files → View Current Log** and look for `[obs-face-lock] plugin loaded successfully` and `[obs-face-lock] Backend status: NVIDIA AR SDK 0.8.7.0 ready`.
3. Right-click a camera or media source → **Filters** → **+** under **Effect Filters** → select **Face Lock (NVIDIA Maxine)**.

### Updating & Uninstalling
- **Updating:** Close OBS Studio and overwrite `C:\ProgramData\obs-studio\plugins\obs-face-lock\` (or re-run `.\scripts\install.ps1`). Your existing OBS scene filter settings are preserved.
- **Uninstalling:** Close OBS Studio and run `.\scripts\uninstall.ps1` (or delete `C:\ProgramData\obs-studio\plugins\obs-face-lock\`). Do **not** uninstall `NVIDIA AR SDK` unless you are certain no other application uses it.

---

## Quick Start

1. Open OBS Studio and select your camera source (e.g., Video Capture Device).
2. Right-click the source → **Filters** → click **+** under **Effect Filters** → choose **Face Lock (NVIDIA Maxine)**.
3. Verify **Backend Status** shows `NVIDIA AR SDK 0.8.7.0 ready`.
4. By factory default, **Enable Face Lock**, **Lock Position**, **Lock Scale (Face Size)**, and **Lock Rotation (Head Roll)** are all enabled with **Hard Lock (`0%` smoothing)**, **126 points (High Detail)**, **Extended Rigid (17 points)**, and **GPU Compute**.
5. For smoother talking-head motion, switch **Stabilization Preset** from `Hard Lock` to **Balanced Lock** or **Responsive Lock (Low Lag)**.
6. Keep **Edge Handling** on **Transparent borders** and **Manual Zoom** at `1.00×`.
7. Move your head left/right/up/down, lean closer/farther, and tilt your head—your face should stay centered, scaled, and upright at (`50%`, `50%`).
8. You can toggle **Lock Scale** or **Lock Rotation** off anytime, or click any inline right-column reset-arrow icon (`↶`), section/subgroup header reset icon, or **Reset All Settings** to restore factory defaults.

| Setting | Recommended First-Use Value | Factory Default |
|---|---|---|
| **Stabilization Preset** | `Balanced Lock` (or `Responsive Lock`) | `Hard Lock (0% Smoothing)` |
| **Lock Position** | Enabled | Enabled |
| **Lock Scale (Face Size)** | Enabled (or disable if background zoom is distracting) | Enabled |
| **Lock Rotation (Head Roll)** | Enabled (or disable if background tilt is distracting) | Enabled |
| **Manual Zoom** | `1.00×` | `1.00×` |
| **Target X / Target Y** | `50%` / `50%` | `50%` / `50%` |
| **Edge Handling** | `Transparent borders` | `Transparent borders` |
| **Landmark Model** | `126 points (High Detail)` | `126 points (High Detail)` |
| **Stabilization Geometry** | `Extended Rigid (17 points)` | `Extended Rigid (17 points)` |
| **Geometry Backend** | `GPU Compute` | `GPU Compute` |
| **Detection Interval** | `1` (Every frame) | `1` (Every frame) |

---

## Understanding the Three Stabilization Components

### 1. Position Lock
Translates the entire video frame horizontally and vertically so your tracked facial anchor stays at **Target X / Target Y**. With **Transparent borders** or **Black borders**, translation is unrestricted—even if your face moves near the edge of the raw camera frame, it stays centered.

### 2. Scale Lock (Face Size)
Adjusts image scale when you lean closer to or farther from the camera:
- **Capture Current Face Size (default):** Captures your face size on the first valid frame after enabling Scale Lock (or clicking recalibration / switching targets), keeping you at that apparent size.
- **Custom Face Height:** Scales the face to match a target percentage of output height (`5%–90%`, default `30%`).

**Pose-Aware Estimation:** Uses NVIDIA's 3D head pose quaternion and a 10-point rigid eye/nose fit so turning your head (`±45°` yaw) or nodding (`±30°` pitch) maintains scale instead of zooming in. Above `65°` yaw or `45°` pitch (or low confidence), Scale Lock **holds** the last reliable scale rather than jumping.

### 3. Rotation Lock (Head Roll)
Compensates for in-plane head tilt (tilting your ear toward your shoulder) by rotating the image around your facial anchor. It does **not** rotate a side-facing face to face forward.
- **Reference modes:** `Upright (0 deg)` (default) or `Capture Current Angle`.
- **Controls:** `Rotation Strength (%)` (`0–100%`, default `100%`) and `Max Roll Correction (deg)` (`0–180°`, default `45°`).

| Goal | Position | Scale | Rotation |
|---|---|---|---|
| Keep face centered only | On | Off | Off |
| Consistent framing & distance | On | On | Off |
| Centered & upright head | On | Off | On |
| Maximum face stabilization | On | On | On |

> [!NOTE]
> Enabling Scale and Rotation Lock moves, zooms, and rotates the **entire background** behind you to keep your face stationary. For natural-looking talking-head streams, many users prefer **Position Lock** (+ optional **Scale Lock**) with **Rotation Lock** off.

---

## Stabilization Preset Guide

Every value below matches the exact preset definitions in [src/filter/settings-registry.cpp](src/filter/settings-registry.cpp):

| Preset | Algorithm | Adaptive | Motion Boost | Pos Smoothing | Scale Smoothing | Rot Smoothing | Responsiveness | Deriv. Cutoff |
|---|---|---|---|---:|---:|---:|---:|---:|
| **Hard Lock** *(Default)* | `None (Raw)` | Off | Off | `0%` | `0%` | `0%` | `100%` | `1.0 Hz` |
| **Responsive Lock (Low Lag)** | `One Euro Filter` | On | **On** | `20%` | `65%` | `60%` | `100%` | `2.0 Hz` |
| **Balanced Lock** | `One Euro Filter` | On | Off | `20%` | `65%` | `60%` | `85%` | `1.0 Hz` |
| **Stable Lock** | `One Euro Filter` | On | Off | `40%` | `85%` | `85%` | `75%` | `1.0 Hz` |
| **Smooth Follow** | `One Euro Filter` | On | Off | `85%` | `90%` | `90%` | `35%` | `1.0 Hz` |
| **Custom** | User-defined | User | User | User | User | User | User | User |

- **Presets never overwrite** your Manual Zoom, Target X/Y, Mirror Horizontally, Edge Handling, or Lock toggles.
- Adjusting any smoothing slider or algorithm manually automatically switches the preset dropdown to **Custom** without resetting filter history.

### Which Preset Should I Choose?
| If you want... | Start with... |
|---|---|
| Lowest possible lag (raw AI output, may show slight jitter) | **Hard Lock** |
| Minimal perceptible lag during movement + smooth stationary hold | **Responsive Lock (Low Lag)** |
| General-purpose talking-head stabilization | **Balanced Lock** |
| Rock-steady background for mostly stationary presentations | **Stable Lock** |
| Slow, camera-operator-like framing | **Smooth Follow** |
| Manual control over every channel | **Custom** |

---

## Smoothing Guide

Temporal smoothing reduces frame-to-frame AI landmark jitter by blending with recent measurements—trading some response speed for visual stability.

- **Position / Scale / Rotation Smoothing (`0%–100%`):** `0%` bypasses filtering completely. Higher values lower the stationary cutoff frequency (`6.0 Hz → 0.10 Hz` for position; `5.0 Hz → 0.08 Hz` for scale/rotation), reducing stationary jitter at the cost of slower response. Scale is filtered in logarithmic space; rotation is unwrapped across `±180°`.
- **Motion Responsiveness (`0%–100%`):** Controls the One Euro Filter speed coefficient (`beta`). Higher responsiveness reduces lag during intentional movement. *(Does not affect `Low-Pass Filter` mode.)*
- **Adaptive Smoothing & Adaptive Motion Boost:** When enabled with One Euro Filter, stationary micro-jitter is strongly smoothed while genuine movement raises the cutoff dynamically. **Adaptive Motion Boost** (enabled in `Responsive Lock`) adds a confidence-gated (`>= 0.30`) fast-attack (`20 ms`) / slower-release (`180 ms`) boost to cut dynamic lag while ignoring low-confidence spikes.
- **Algorithms:**
  - `None (Raw)`: Direct current-frame measurements.
  - `Low-Pass Filter`: Fixed-cutoff first-order filter (no adaptive speed boost).
  - `One Euro Filter (Adaptive)`: Speed-adaptive filtering (Casiez et al., 2012).
  - `Diagnostic Fixed 0.1 Hz`: Developer verification mode with extreme lag (`alpha ≈ 0.010` at 60 FPS).
- **Maxine Temporal Optimization:** Optional NVIDIA SDK-level temporal filter (disabled by default). Leave **Off** when using custom smoothing presets to avoid double-filtering lag. Changing this setting reinitializes the Maxine landmark feature.

---

## How to Get the Tracking Behavior You Want

1. **Start with a clean baseline:** Select `Balanced Lock`, enable **Lock Position** only, leave Scale/Rotation off, Zoom `1.00×`, `Transparent borders`, Target `50% / 50%`.
2. **Tune Position first:** Move left/right/up/down. If it feels sluggish, switch to **Responsive Lock (Low Lag)** or lower `Position Smoothing (%)` by `5–10%`. If the background jitters while you sit still, raise `Position Smoothing (%)`.
3. **Add Scale Lock:** Enable **Lock Scale**, sit at your normal distance, then test leaning closer/farther and turning `±45°` left/right. Adjust `Scale Smoothing (%)` independently if you see zoom breathing.
4. **Add Rotation Lock (optional):** Enable **Lock Rotation** and tilt your head. Adjust `Rotation Smoothing (%)` or `Rotation Strength (%)`, or disable it if background tilting is distracting.
5. **Set Framing:** Adjust `Manual Zoom`, `Target X/Y`, `Edge Handling`, and `Mirror horizontally`.
6. **Fine-tune one slider at a time** in `5–10%` increments. *(Your changes are saved automatically in your OBS source settings.)*

---

## Recommended Configurations

| Use Case | Preset | Locks | Framing / Edge |
|---|---|---|---|
| **Fast Gaming / Animated Face-Cam** | `Responsive Lock` | Position On, Scale Optional, Rotation Off | `1.00×`, `Transparent borders`, off-center Target X/Y if desired |
| **Talking-Head YouTube / Calls** | `Balanced Lock` or `Stable Lock` | Position On, Scale On, Rotation Optional | `1.00×–1.50×`, `Transparent` or `Black borders` |
| **Maximum Face Lock** | `Responsive Lock` | Position + Scale + Rotation On | `1.00×`, `Transparent borders`, Target `50% / 50%` |
| **Podcast / Natural Camera Follow** | `Smooth Follow` | Position On, Scale Optional, Rotation Off | `Clamp to source` or `Transparent borders` |
| **Mirrored Webcam** | Any | Any | Enable **Mirror horizontally** *(reverses text/logos in frame)* |

---

## Framing & Edge Handling

- **Manual Zoom (`1.00×–4.00×`):** Independent of Scale Lock. Higher zoom crops tighter and reduces exposed borders, but magnifies any remaining jitter and reduces effective pixel detail.
- **Target X / Target Y (`0%–100%`):** Places the tracked facial anchor at the chosen output coordinate (e.g., `25% / 50%` for left-third framing).
- **Facial Anchor:** `Weighted Rigid Landmarks (Default)` (60% eye midpoint + 40% nose bridge), `Nose Bridge`, `Eye Midpoint`, or `Bounding Box Center`.
- **Mirror horizontally:** Flips the final stabilized output around the target coordinate (or frame center if Position Lock is off) in the same GPU pass—without altering Maxine inference or resetting smoothing.

### Edge Handling Modes (Exact 3 Options)
| Mode | Unrestricted Centering | Exposed Outside Pixels | Auto-Zoom |
|---|---|---|---|
| **Transparent borders** *(Default)* | Yes | Transparent (`RGBA 0,0,0,0`) — shows underlying OBS sources | No |
| **Black borders** | Yes | Opaque black (`RGBA 0,0,0,1`) | No |
| **Clamp to source** | Constrained to keep frame inside source | Avoided where geometrically feasible | No |

> [!TIP]
> At `1.00×` zoom with matching source and output dimensions, **Clamp to source** allows zero translation because any shift would expose an edge. Use **Transparent borders** or **Black borders** if you want unrestricted centering at `1.00×`.

---

## Camera Setup & Advanced Tracking Settings

- **Lighting & Framing:** Use even front lighting, avoid strong backlighting, keep your camera near eye level, and leave enough physical headroom so your face stays inside the sensor frame during normal movement.
- **Landmark Model:** `126 points (High Detail, Default)` or `68 points (Performance)`. Only one model runs at a time; switching models safely reinitializes the active Maxine landmark feature and resets transient tracking state while preserving all presets, smoothing, mirroring, and framing settings.
- **Stabilization Geometry:** Controls how many AI-detected landmarks contribute to the pose-aware 3D stabilization fit (separate from the AI Landmark Model above):
  - `Extended Rigid (17 points, Default)` — eye corners, nose bridge, nostrils, subnasale, and lower eyelid rim landmarks; reduces raw stationary jitter by ~28–30% over `Rigid (10 points)` while remaining expression-resistant.
  - `Rigid (10 points)` — eye corners, nose bridge, and nostrils; lowest CPU cost (`~1–4 µs`) and immune to mouth/brow expressions.
  - `Adaptive Full Face` — uses all 68 mapped landmarks with region-normalized budgets, confidence, pose-visibility, expression-attenuation (speech/blink), and IRLS Huber weighting.
  - `Full Face (Experimental)` — equal anatomical weights across all 68 mapped landmarks for benchmarking; susceptible to speech/expression drift.
- **Detection Resolution:** `320`, `640` (default), `960`, `1280`, or `Native`. Only the downscaled inference copy uses this resolution; final output always renders from the full-resolution source texture.
- **Detection Interval:** `1` (every frame, default) up to `10`. Skipping frames lowers GPU load at the cost of tracking lag.
- **Lost Face Recovery:** Holds the last valid pose for `Lost Face Hold (ms)` (`500 ms` default), then either returns smoothly to baseline over `Lost Face Return (ms)` (`300 ms` default) or holds forever (`After Hold Expires`).

For the full 1-to-1 reference of every OBS UI property, range, factory default, and the 4-level granular Reset system (Individual Property, Preset Dropdown, Group/Subgroup, and Reset All Settings), see **[docs/settings-reference.md](docs/settings-reference.md)**. For sharing complete filter configurations across OBS installations, see **[docs/configuration-presets.md](docs/configuration-presets.md)**.

---

## Troubleshooting

| Symptom | Likely Cause & Fix |
|---|---|
| Filter missing in OBS | Confirm `C:\ProgramData\obs-studio\plugins\obs-face-lock\bin\64bit\obs-face-lock.dll` exists, OBS is 64-bit, and restart OBS. Check **Help → Log Files → View Current Log**. |
| `NVIDIA AR SDK not found` | Install **NVIDIA Broadcast AR SDK v0.8.7** for your RTX GPU generation from NVIDIA's Broadcast SDK page (no NGC key needed). |
| Loads but does not track | Ensure **Lock Position** is checked, lighting is adequate, and check `Backend Status` + OBS logs for `[obs-face-lock]` errors. |
| Face won't move at `1.00×` zoom | Switch **Edge Handling** from `Clamp to source` to `Transparent borders` or `Black borders`. |
| Tracking lags behind movement | Switch to **Responsive Lock (Low Lag)**, increase **Motion Responsiveness**, or lower **Position Smoothing**. |
| Frame wobbles while still | Switch to **Balanced Lock** or **Stable Lock**, or increase smoothing for the wobbling axis (Position / Scale / Rotation). |
| Transparent borders look black | Transparent areas reveal underlying OBS sources. Place a colored/game source beneath the camera in the scene to verify. |

See **[docs/troubleshooting.md](docs/troubleshooting.md)** for complete symptom-by-symptom diagnostics.

---

## Frequently Asked Questions

- **Does this upload video or collect telemetry?** No. All AI inference and rendering run locally on your NVIDIA RTX GPU. There is no cloud upload or network telemetry in the plugin.
- **Does it require NVIDIA Broadcast, an NVIDIA account, or an NGC API key?** No. Only the standalone **NVIDIA Broadcast AR SDK v0.8.7** redistributable is required.
- **Does it work on AMD/Intel GPUs, Linux, or macOS?** No—Windows x64 + Direct3D 11 + NVIDIA RTX only.
- **Why does the background move?** Face stabilization transforms the entire video frame to keep your face stationary.
- **Can it track multiple people or auto-select the active speaker?** Not yet; multi-person tracking and Active Speaker Detection are planned for Gate G4.

---

## Diagnostics & Reporting Issues

Under the **Diagnostics** group in the filter properties:
- **Show Debug Overlay:** Draws the detected bounding box, landmarks (color-coded by stabilization weight: **green** high, **yellow** medium, **orange** low, **red** rejected/unused), target crosshair (cyan), and measured anchor crosshair (green/red) directly on the GPU output (mirrored consistently if `Mirror horizontally` is enabled). *Off by default; visible in recordings/streams when enabled.*
- **Enable Detailed Diagnostics Logging:** Emits rate-limited `[diag]` metrics (SDK version, DXGI adapter, color spaces, interop/NvAR status, yaw/pitch/roll, residual, filter cutoffs/alpha, timings) to the OBS log.
- **Export Telemetry CSV:** Writes per-frame raw and filtered measurements to `%TEMP%\obs-face-lock-diag.csv` (unmirrored source coordinates). Turn off when finished. *Review CSV files before sharing publicly as they contain timestamps and facial geometry measurements.*

When reporting a bug, please follow the 35-second test sequence and checklist in [.github/ISSUE_TEMPLATE/bug_report.md](.github/ISSUE_TEMPLATE/bug_report.md).

---

## Performance & Architecture

```text
Original OBS source texture (full-res, source color space)
          │
          ├── Full-resolution texture ──────────────────┐
          │                                             │
          └── GPU downscale (GS_BGRA_UNORM, 640p)       │
                    │                                   │
             D3D11 ↔ CUDA (NvCVImage)                   │
                    │                                   │
             NVIDIA AR SDK v0.8.7 (Landmarks + Pose)    │
                    │                                   │
             Pose-aware 3D IRLS fit + Confidence gate   │
                    │                                   │
             3-channel temporal filter (Pos/Scale/Roll) │
                    │                                   │
             Affine transform + Mirror + Clamp solver   │
                    │                                   │
                    └────── stabilize.effect (sRGB) ◄───┘
                                      │
                                OBS video output
```

- **Measured Standalone & Synthetic Benchmarks (NVIDIA GeForce RTX 4070 SUPER, AR SDK `0.8.7.0`):**
  - Standalone `NvAR` 68-pt landmark inference (`1200×675` test image): `2.88 ms` (`126-pt`: `7.35 ms`).
  - CPU pose-aware geometry + 3-channel temporal filtering overhead: `~1.55 µs / frame`.
  - `Responsive Lock` vs `Balanced Lock` (synthetic 60 FPS dynamic sequence): `92.79%` reduction in dynamic positional RMS lag (`2.14 px` vs `29.71 px`) with `0.41 px` vs `0.36 px` stationary jitter.
  - *Note:* Standalone static-image GPU timings do not include full OBS scene compositing or NVENC contention.

See **[docs/stabilization-architecture.md](docs/stabilization-architecture.md)** for mathematical details.

---

## Building from Source

### Developer Prerequisites
- Windows 10/11 x64
- Visual Studio 2022 (or Build Tools 2022) with **Desktop development with C++** and Windows 10/11 SDK (`10.0.26100.0`)
- CMake 3.28+ (VS 2022 bundled CMake 3.31 works)
- Git
- **NVIDIA AR SDK v0.8.7** runtime installed (default: `C:\Program Files\NVIDIA Corporation\NVIDIA AR SDK`)
- **OBS 33 Qt6 SDK (`2026-10-23`, Qt 6.11.1):** Required when `ENABLE_QT=ON` (default in `windows-x64` preset for compact inline reset icons). For offline builds, download [`windows-deps-qt6-2026-10-23-x64.zip`](https://github.com/obsproject/obs-deps/releases/download/2026-10-23/windows-deps-qt6-2026-10-23-x64.zip) (SHA-256: `78cd7a138464bb6edcdd3b85fcd63a5a7c69e369629963f3bc395bab74fb3f47`) into `.deps\windows-deps-qt6-2026-10-23-x64.zip`. Pass `-DENABLE_QT=OFF` for a non-Qt compatibility build using native stacked reset buttons.

### Clone & Fetch Pinned Legacy Maxine Headers
`third_party/maxine` is excluded from Git. Clone NVIDIA's legacy AR SDK repository at the pinned commit recorded in [docs/dependency-manifest.json](docs/dependency-manifest.json):

```powershell
git clone https://github.com/feureau/OBS-Face-Lock.git
cd OBS-Face-Lock
git clone https://github.com/NVIDIA-Maxine/Maxine-AR-SDK.git third_party/maxine
git -C third_party/maxine checkout f54db7ecaa0534b696d6194ac7252fc39e4d94a1
```

> [!NOTE]
> `MAXINE_ROOT` is **not** required for Gates G2–G3. CMake auto-discovers headers from `third_party/maxine/nvar/include`.

### Build, Test & Install Scripts
```powershell
# 1. Check local prerequisites
.\scripts\setup.ps1

# 2. Build pure core + unit tests only (no OBS or NVIDIA SDK required)
.\scripts\build.ps1 -CoreOnly

# 3. Build full Windows x64 OBS plugin + live GPU integration test and run CTest
.\scripts\build.ps1

# 4. Install to C:\ProgramData\obs-studio\plugins\obs-face-lock (ensure OBS is closed)
.\scripts\install.ps1
```

Direct CMake commands:
```powershell
cmake --preset windows-x64
cmake --build --preset windows-x64 --config RelWithDebInfo
ctest --test-dir build_x64 -C RelWithDebInfo --output-on-failure -V
```

- **Automated Test Suites:**
  - `obs_face_lock_core_tests` — pure C++20 math, affine transforms, edge clamping, pose-aware 3D IRLS invariance, smoothing algorithms, presets, mirroring, settings registry/resets, and settings sanitization (runs without GPU/OBS/Qt).
  - `obs_face_lock_preset_tests` — portable JSON configuration preset serialization, registry coverage, strict validation, schema compatibility, legacy migration, and status equality tests (runs without GPU/OBS/Qt).
  - `obs_face_lock_gpu_integration` — real D3D11 + CUDA interop + `stabilize.effect` sRGB color/alpha preservation + live Maxine 68-pt/126-pt inference on `third_party/maxine/resources/ar_001.png` (requires NVIDIA RTX + AR SDK v0.8.7).
  - `obs_face_lock_ui_tests` — headless Qt6 (`QT_QPA_PLATFORM=offscreen`) layout compaction, right-column alignment, default/modified icon states, tooltip cleanup, and signal preservation tests (built when `ENABLE_QT=ON`).

---

## Known Limitations & Roadmap

### Known Limitations
- Windows x64 + Direct3D 11 + NVIDIA RTX only.
- Generic 10-point 3D facial template may not match every face proportion identically; extreme head yaw (`> 65°`) or occlusion triggers scale/roll hold.
- Digital zoom crops the source image and cannot add original sensor detail; missing border pixels are never synthesized.
- HDR (`GS_CS_709_EXTENDED` / `GS_CS_SRGB_16F`) paths are implemented via OBS color-space APIs but have not yet been hardware-validated on an HDR display/capture chain.
- Multi-person tracking and Active Speaker Detection (ASD) are not yet implemented.

### Roadmap
- **Gates G0–G2 (Complete):** Scaffold, pure core, OBS D3D11/CUDA interop, sRGB color-space fix, pose-aware 3D geometry, 3-channel One Euro / Low-Pass smoothing, `Responsive Lock` preset, horizontal mirroring, diagnostics, and automated GPU tests.
- **Gates FX0–FX5 (Complete):** Shared `FaceTrackingFrame` (`FX0`), Eye/Nose/Face-Width Reshaping (`FX1–FX3`), Advanced Jaw/Chin/Lips/Eye-Shape Reshaping + Presets (`FX4`), and Reusable Facial Masking + Multiscale Beauty & Retouching (`FX5`). See [docs/facial-effects-architecture.md](docs/facial-effects-architecture.md), [docs/facial-effects-guide.md](docs/facial-effects-guide.md), [docs/beauty-retouching-guide.md](docs/beauty-retouching-guide.md), [docs/facial-masking-architecture.md](docs/facial-masking-architecture.md), and [docs/sdk-capabilities.md](docs/sdk-capabilities.md).
- **FX6–FX12 (Planned):** 2D stickers/accessories (`FX6`), expression triggers (`FX7`), 3D GLB accessories (`FX8`), 3D face mesh/makeup/occlusion (`FX9`), animated avatars (`FX10`), declarative effect packages (`FX11`), and visual editor (`FX12`).
- **Gates G3–G5 (Planned):** Persistent multi-target track association, multi-person Active Speaker Detection via optional Modern Maxine NGC SDK, HDR hardware validation, and release packaging.

---

## Licensing, Credits & Contributing

- **License:** OBS Face Lock source code is licensed under the **GNU General Public License v3.0** ([LICENSE](LICENSE)).
- **Third-Party Runtime Notice:** NVIDIA Maxine AR SDK runtime DLLs and `.trtpkg` AI models are **proprietary** and governed by NVIDIA's Maxine EULA. They are installed separately by the user and are **not** bundled or redistributed in this repository.
- **Credits & References:**
  - [OBS Studio](https://github.com/obsproject/obs-studio) & [OBS Plugin Template](https://github.com/obsproject/obs-plugintemplate)
  - [NVIDIA Maxine AR SDK](https://github.com/NVIDIA-Maxine/Maxine-AR-SDK) & [NVIDIA Broadcast SDK Resources](https://www.nvidia.com/en-us/geforce/broadcasting/broadcast-sdk/resources/)
  - Casiez, G., Roussel, N., & Vogel, D. (2012). *1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems* ([casiez/OneEuroFilter](https://github.com/casiez/OneEuroFilter))
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md).
