# Dependencies & Build Environment

## Pinned Versions (Gate G0–G2)

| Component | Version / Pin | Notes |
|---|---|---|
| `obs-plugintemplate` | `3e7d7ac3b5342cd7d9b88890b9c70b472d1520fc` | Upstream template commit used for CMake/buildspec scaffold |
| `obs-studio` (buildspec) | `31.1.1` | `libobs` ABI target from template |
| `obs-deps` / `prebuilt` | `2025-07-11` | Prebuilt Windows x64 dependencies |
| Target Runtime OBS | `33.0.3` | Installed at `C:\Program Files\obs-studio\bin\64bit\obs64.exe` |
| Compiler / Toolchain | VS 2022 Build Tools `17.14.37710.0` (MSVC `14.44.35207`) | C++20 (`/std:c++20`) |
| Windows SDK | `10.0.26100.0` | Direct3D 11 / DXGI |
| CMake | `3.31.6-msvc6` | Bundled with VS 2022 Build Tools |
| GPU (Dev Machine) | NVIDIA GeForce RTX 4070 SUPER (CC 8.9, 12 GB, Driver `617.42`) | Windows x64 |
| CUDA Toolkit | `13.1` (`CUDA_PATH`) / `13.4` (`nvcc`) | `nvARPose.dll` bundles `cudart64_12.dll` for runtime |
| **Baseline Backend:** Legacy NVIDIA AR SDK | `v0.8.7.0` (`third_party/maxine` @ `f54db7ecaa0534b696d6194ac7252fc39e4d94a1`) | Headers auto-discovered from `third_party/maxine/nvar/include`; runtime auto-discovered from `C:\Program Files\NVIDIA Corporation\NVIDIA AR SDK` (no `MAXINE_ROOT` required) |
| **Optional Advanced Backend:** Modern Maxine NGC SDK | Not installed | Optional backend for Gate G4 Active Speaker Detection (`MAXINE_ROOT` / `MAXINE_MODERN_ROOT`) |

## Dual-Backend Architecture

1. **Legacy NVIDIA AR SDK v0.8.7 (Baseline Backend — Gates G2–G3):**
   - Developer headers (`nvAR.h`, `nvAR_defs.h`, `nvCVImage.h`, `nvCVStatus.h`, `nvTransferD3D.h`, `nvTransferD3D11.h`) are auto-discovered from `third_party/maxine/nvar/include` (excluded from Git).
   - Runtime DLLs (`nvARPose.dll`, `NVCVImage.dll`, TensorRT 10, CUDA 12 runtime) and SM-specific `.engine.trtpkg` models are auto-discovered at runtime from `NV_AR_SDK_PATH` or `%ProgramFiles%\NVIDIA Corporation\NVIDIA AR SDK` (or optional `maxine_root` setting override) using `LoadLibraryExW` with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR`.
   - Provides `FaceBoxDetection`, `LandmarkDetection` (68-pt and 126-pt), head pose quaternion, and D3D11-to-CUDA `NvCVImage` interop. Does **not** include `ActiveSpeakerDetection`.

2. **Modern Maxine NGC SDK (Optional Advanced Backend — Gate G4+):**
   - Retained as an optional separate backend for features not present in v0.8.7 (specifically `NvAR_Feature_ActiveSpeakerDetection`).
   - Configured via optional `-DMAXINE_ROOT="..."` / `-DMAXINE_MODERN_ROOT="..."` when present.

## License Notes

- **OBS Face Lock:** Licensed under GNU GPL v3 (`LICENSE`).
- **OBS Studio (`libobs`):** GPL-2.0-or-later; dynamic linking as an OBS module.
- **NVIDIA Maxine AR SDK:** Proprietary NVIDIA Maxine SDK EULA (headers in `third_party/maxine/nvar/include` are MIT-licensed; runtime DLLs and `.trtpkg` models in `NVIDIA AR SDK` are proprietary). **Do not redistribute** NVIDIA runtime DLLs or models inside this repository or plugin packages unless explicitly permitted by NVIDIA's EULA.
