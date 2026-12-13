# Facial Effects Architecture (FX0–FX3)

OBS Face Lock shares a single GPU-resident tracking pass across both face stabilization and real-time facial deformation:

```text
Original OBS Source Texture (Full-Res sRGB)
    ├──► GPU Downscale (GS_BGRA_UNORM) ──► D3D11/CUDA Interop ──► NVIDIA AR SDK v0.8.7 (68 or 126 pt)
    │                                                                      │
    │                                                           FaceTrackingFrame (FX0)
    │                                                      (Geometry + SemanticLandmarks)
    │                                                                      │
    │                                                    ┌─────────────────┴─────────────────┐
    │                                                    ▼                                   ▼
    │                                       Stabilization Controllers             EffectStack (FX1–FX3)
    │                                       (Position / Scale / Roll)           (Eye, Nose, Face-Width)
    │                                                    └─────────────────┬─────────────────┘
    │                                                                      ▼
    └──────────────────────────► Single-Pass GPU Shader (stabilize.effect: DrawReshape) ──► OBS Output
```

## Key Design Guarantees
- **Single Inference Pass:** Facial effects never rerun Maxine landmark detection on deformed images.
- **Zero Overhead When Disabled:** When **Enable Facial Reshaping** is off or all sliders are `0%`, `EffectStack::reshape_params().active` is `false` and the filter executes the original `Draw` shader pass.
- **Analytic Inverse Composition:** `DrawReshape` applies `inv_stabilize_and_mirror -> inv_fx3 (4 contour zones) -> inv_fx2 (nose) -> inv_fx1 (2 eyes)` in source pixel space, preserving sRGB/alpha, horizontal mirroring, manual zoom, and all three edge-handling modes.
- **Foldover-Free Warping:** Eye (`log_gain ∈ [-0.42, 0.42]`) and nose (`log_gain_x/y ∈ [-0.42, 0.42]`) use $C^1$ smooth bump log-scaling; face slimming/widening caps displacement at `0.16 * radius_x`, guaranteeing a strictly positive Jacobian determinant everywhere.
