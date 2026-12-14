# OBS Face Lock — GPU-First Processing Architecture (GPU0–GPU4)

## Overview

Starting with the GPU0–GPU4 migration, **GPU Compute is the production default** (`geometry_backend = "gpu_compute"`, `geometry_auto_fallback = true`). All per-frame facial geometry fitting, temporal motion filtering, stabilization transform solving, facial deformation parameter generation, packed facial mask atlas generation, beauty filtering, and final composition execute on the **OBS-owned Direct3D 11 device**.

The CPU pipeline (`src/tracking/`, `src/effects/`) is preserved as a **reference implementation, optional compatibility backend (`"cpu"`), and automatic fallback**. During normal `gpu_compute` operation, the CPU geometry/motion/effect controllers do **not** run in parallel.

---

## Processing Pipeline & SDK Metadata Boundary

```text
Original OBS GPU texture (full resolution)
          │
          ├──▶ GPU downscale (GS_BGRA_UNORM) ─▶ D3D11/CUDA interop ─▶ Maxine NvAR inference
          │                                                                   │
          │                                                    SDK-required host metadata
          │                                                (68/126 2D landmarks, conf, pose quat)
          │                                                                   │
          │                                                     Compact ~2 KB GPU upload
          │                                                                   ▼
          │                                            D3D11 Compute Shader (face-lock-compute.hlsl)
          │                                            [numthreads(68,1,1)], cs_5_0, single dispatch:
          │                                             • GPU4.1: Semantic landmark mapping (68/126)
          │                                             • GPU4.2: Pose-aware IRLS Huber 3D fit (all 4 modes)
          │                                             • GPU4.3: Persistent RWStructuredBuffer motion state
          │                                             • GPU4.4: Affine + Clamp + FX1–FX4 + FX5 descriptors
          │                                                                   │
          │                                              CopyResource (GPU→GPU, zero CPU readback)
          │                                                                   ▼
          │                                                64×1 GS_RGBA32F gpu_params_tex
          │                                                                   │
          ├──▶ GPU1: Packed Mask Atlas (mask-atlas.effect, GS_RGBA8 ROI + feather H/V)
          ├──▶ GPU2: Beauty Filtering (beauty.effect, GS_RGBA16F ROI)
          ├──▶ GPU3: Optional Displacement Map (displacement.effect, GS_RG16F ROI)
          └──▶ GPU4.5: Final Composition (stabilize.effect) ─▶ OBS Output
```

### Honest Disclosure: NVIDIA AR SDK v0.8.7 Metadata Boundary

`NvAR_Feature_LandmarkDetection` in NVIDIA AR SDK v0.8.7 writes `Landmarks` (`NvAR_Point2f[]`), `LandmarksConfidence` (`float[]`), `Pose` (`NvAR_Quaternion`), and `BoundingBoxes` (`NvAR_BBoxes`) to **host-side CPU arrays** (`NvAR_SetF32Array` / `NvAR_SetObject` host pointers). Host-side metadata arrays are an API requirement of this SDK feature.

OBS Face Lock minimizes CPU involvement at that boundary:
- **Zero full-frame CPU readbacks** occur during ordinary rendering.
- Only compact tracking metadata (`GpuFrameConfig` + 126 × `float4(x, y, conf, 0)` ≈ 2 KB) is uploaded to D3D11 dynamic buffers via `MAP_WRITE_DISCARD`.
- All downstream geometry, temporal filtering, transform solving, and effect parameter generation run on the GPU and are consumed directly by pixel shaders via `gpu_params_tex` (`GS_RGBA32F`, `64×1`) with **zero GPU→CPU→GPU readback**.

---

## Component Details

### GPU1: Packed GPU Facial Mask Atlas (`data/effects/mask-atlas.effect`)
- Renders a persistent `GS_RGBA` linear UNORM ROI texture (`256×256` Performance, `384×384` Balanced, `512×512` High):
  - `R`: Skin mask (face ellipse minus protected eyes, eyebrows, mouth, nostrils).
  - `G`: Under-eye mask (excluding eye openings).
  - `B`: Eye brightening mask (conservative inner sclera region).
  - `A`: Teeth candidate region mask (weighted by mouth openness).
- Runs a 2-pass separable 5-tap Gaussian feather (`MaskAtlasFeatherH` → `MaskAtlasFeatherV`).
- `FacialMaskBackend::GpuAtlas` (`"gpu_atlas"`) is the default; `FacialMaskBackend::AnalyticalGpu` (`"analytical"`) remains available for compatibility.

### GPU2: Enhanced GPU Beauty Filtering (`data/effects/beauty.effect`)
All four algorithms execute in linear `GS_RGBA16F` ROI buffers with `gs_framebuffer_srgb_enabled(false)`:
- `OriginalBilateral`: Preserved 8-tap joint-bilateral pass (regression baseline).
- `EnhancedBilateral` *(Default)*: Separable 13-tap H+V range-and-mask-aware bilateral filter using the GPU1 skin mask atlas (`R` channel) to prevent non-skin features from bleeding into skin.
- `GuidedFilter`: Luminance-guided linear model (`a, b` coefficients via separable box-filtered moments) at full ROI resolution.
- `FastGuidedFilter`: Guided filter with `a, b` coefficients computed at half ROI resolution and bilinearly upsampled during `GuidedApply`.

### GPU3: GPU Displacement Map (`data/effects/displacement.effect`)
- Bakes combined sequential FX1–FX4 inverse warps into a persistent `256×256` `GS_RG16F` ROI offset texture with smooth boundary fade.
- `DeformationBackend::Auto` *(Default)* selects `GpuDisplacementMap` at `≥ 1440p` output or when `≥ 3` deformation groups are active, and `AnalyticalGpu` otherwise.

### GPU4: Native D3D11 Compute Pipeline (`src/gpu/gpu-compute-pipeline.{hpp,cpp}`, `data/shaders/face-lock-compute.hlsl`)
- **Single fused dispatch** (`[numthreads(68, 1, 1)]`):
  - **68 parallel threads** map 68/126 landmarks, project canonical 3D facial points, and execute 3–4 IRLS Huber iterations for all 4 geometry modes (`Rigid10`, `ExtendedRigid`, `AdaptiveFullFace`, `FullFaceExperimental`).
  - **Thread 0** updates persistent `RWStructuredBuffer<float4> g_state` (`40 × float4`, 640 bytes) for `ScaleLockController`, `RollLockController`, `MotionController` (One Euro, Low-Pass, Responsive Boost, SmoothFollow, Lost Face hold/return), solves `EdgeHandling::Clamp` + `mirror_horizontal` affine matrices, and writes FX1–FX4 + FX5 descriptors to texels `0..51` of `64×1` `R32G32B32A32_FLOAT`.
- **Zero-readback consumption:** `ctx->CopyResource(obs_param_d3d_tex, param_tex_)` transfers the parameters directly into OBS's `GS_RGBA32F` `gpu_params_tex`, which is point-sampled by `mask-atlas.effect`, `beauty.effect`, `displacement.effect`, and `stabilize.effect`.
- **OBS D3D11 parameter-initialization contract & technique split:** `libobs`'s `gs_technique_end` clears `param->cur_val` on every parameter of a `gs_effect_t` at the end of every `gs_effect_loop`, and `libobs-d3d11`'s `gs_shader::UpdateParam` throws `"Not all shader parameters were set"` and aborts `device_draw` if *any* uniform referenced in an active shader has an empty `curValue` (even inside an untaken `if (use_gpu_params > 0.5)` branch). Accordingly, `mask-atlas.effect`, `displacement.effect`, and `stabilize.effect` provide dedicated `*Gpu` techniques (reading strictly from `gpu_params`) separate from CPU-uniform techniques, and `filter_video_render` unconditionally sets every uniform and binds valid non-null textures required by the selected technique immediately before every `gs_effect_loop`.
- **Automatic CPU fallback:** Enabled by default (`geometry_auto_fallback = true`). If compute initialization, compilation, or execution fails, the filter logs a warning, updates diagnostics (`effective_geometry_backend = cpu`, `geometry_fallback_reason`), and falls back cleanly to CPU.

### Authoritative `64×1` `GS_RGBA32F` Parameter Texture Contract

| Texel Index | Channels (`R, G, B, A`) | Coordinate Space / Units |
|---:|---|---|
| `0` | `(inv_row0.x, inv_row0.y, inv_row1.x, inv_row1.y)` | Output px → Source px inverse 2×2 matrix |
| `1` | `(inv_offset.x, inv_offset.y, valid_flag, clamp_infeasible)` | Source px offset & validity |
| `2` | `(eyes_active, nose_active, face_width_active, mouth_active)` | Boolean flags (`0.0` / `1.0`) |
| `3` | `(chin_active, use_disp_map_hint, 0, 0)` | Boolean flags (`0.0` / `1.0`) |
| `4..6` | `fx_eye_r_cr (cx,cy,rx,ry)`, `fx_eye_r_ax (ux,uy,gx,gy)`, `fx_eye_r_st (sx,sy,tilt,0)` | Source px / log-gain / rad |
| `7..9` | `fx_eye_l_cr`, `fx_eye_l_ax`, `fx_eye_l_st` | Source px / log-gain / rad |
| `10..12` | `fx_nose_cr`, `fx_nose_ax`, `fx_nose_v` | Source px / log-gain / unit axis |
| `13..14` | `fx_mouth_cr`, `fx_mouth_ax` | Source px / log-gain |
| `15..17` | `fx_chin_cr`, `fx_chin_ax`, `fx_chin_sv` | Source px / log-gain / shift+axis |
| `18..26` | `fx_c0_cr..fx_c3_du`, `fx_contour_v` | Source px / displacement / unit axes |
| `27` | `(smoothing_active, color_active, retouch_active, masks_valid)` | Beauty flags (`0.0` / `1.0`) |
| `28` | `(roi_x, roi_y, roi_w, roi_h)` | Beauty ROI in source px |
| `29..30` | `b_face_cr (cx,cy,rx,ry)`, `b_face_uv (ux,uy,vx,vy)` | Source px / unit axes |
| `31..33` | `b_tex_p`, `b_col_p`, `b_ret_p` | Normalized beauty strengths |
| `34..47` | `b_ex_reye_*`, `b_ex_leye_*`, `b_ex_*brow_cr`, `b_ex_mouth_cr`, `b_ex_nostr_cr`, `b_ue_*`, `b_eb_*`, `b_teeth_*` | Beauty mask ellipses in source px |
| `48` | `fx_disp_roi_px (roi_x, roi_y, roi_w, roi_h)` | Displacement ROI in source px |
| `49..51` | Telemetry (`raw_anchor, filt_anchor`, `size_px, scale, raw_roll, filt_roll`, `yaw, pitch, res, state`) | Diagnostics / parity tests only |

---

## Verified Benchmarks & CPU/GPU Parity (NVIDIA GeForce RTX 4070 SUPER)

Measured via `obs_face_lock_gpu_test.exe` using `D3D11_QUERY_TIMESTAMP` + `D3D11_QUERY_TIMESTAMP_DISJOINT` (10 warm-up frames, 50 measured frames):

| Metric | Measured Result |
|---|---:|
| **GPU Compute dispatch + `CopyResource` (median)** | **0.0387 ms** (`38.7 µs`) |
| **GPU Compute dispatch + `CopyResource` (P95)** | **0.0513 ms** (`51.3 µs`) |
| **CPU geometry + motion + effects reference (avg)** | **0.0023 ms** (`2.3 µs`) |
| **CPU/GPU Parity — Anchor max error (68 & 126 pt, all 4 modes)** | **≤ 0.00031 px** |
| **CPU/GPU Parity — Scale max error (68 & 126 pt, all 4 modes)** | **≤ 0.000024%** |
| **CPU/GPU Parity — Roll max error (68 & 126 pt, all 4 modes)** | **≤ 0.00022°** |
| **CPU/GPU Parity — Affine offset max error (68 & 126 pt, all 4 modes)** | **≤ 0.0028 px** |
