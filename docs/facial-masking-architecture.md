# Facial Masking Architecture (FX5.0)

`FaceMaskTracker` ([face-mask-geometry.hpp](file:///f:/GitHub/OBS%20Face%20Lock/src/effects/masking/face-mask-geometry.hpp)) generates smooth, pose-aware, feature-relative facial masks in original source pixel space for both 68-point and 126-point landmark models:

- **Outer Skin Region:** Oriented ellipse spanning cheekbones, jaw, chin, and a conservative forehead extrapolation (`0.48 × lower_face_height` above nose bridge) to avoid hair contamination.
- **Protected Exclusions (`1 - mask`):** Eyes (80% width × 52% width), eyebrows, outer mouth, and nostrils are excluded from skin smoothing and tonal adjustments.
- **Localized Retouching Regions:** Feathered under-eye ellipses (below the lower eyelid), conservative sclera brightening ellipses, and an open-mouth-gated inner-mouth region for teeth whitening.
- **Padded Face ROI:** Clamped to `[0, src_w] × [0, src_h]`. `beauty.effect` runs two ROI-only `GS_RGBA16F` edge-preserving bilateral passes (`BilateralROI`) only when `smoothing_active` is true, keeping color-only and disabled modes free of extra render passes.
- **Diagnostic Visualization:** Select **Diagnostic Mode → Beauty Mask Preview** to view live masks (`Green = Skin`, `Cyan = Under-Eye`, `Red = Protected Exclusions`).
