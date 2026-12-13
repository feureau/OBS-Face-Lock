# OBS Face Lock

GPU-accelerated OBS Studio face stabilization plugin powered by NVIDIA Maxine AI, featuring low-latency face locking, position, scale and rotation stabilization, and multi-person active speaker tracking.

## Current Status

- **Gate G0 (Scaffold & Dependencies):** Complete (`obs-plugintemplate` `3e7d7ac`, C++20, CMake, CTest).
- **Gate G1 (Pure Core, Shaders, OBS Filter Skeleton):** Complete.
- **Gate G2 (D3D11/CUDA Interop & Live Landmark Stabilization):** Complete.
  - Baseline backend: **Legacy NVIDIA AR SDK v0.8.7** (headers auto-discovered from `third_party/maxine/nvar/include`; runtime DLLs/models auto-discovered from `NV_AR_SDK_PATH` or `C:\Program Files\NVIDIA Corporation\NVIDIA AR SDK`). No `MAXINE_ROOT` required.
  - Zero-readback GPU pipeline: OBS `gs_texrender_t` (`source_space`) → `downscale.effect` (`GS_BGRA_UNORM`) → `NvCVImage_InitFromD3D11Texture` / `MapResource` / `Transfer` → `NvAR_Feature_LandmarkDetection` (68-pt / 126-pt + `Pose` quaternion) → pose-aware 3D rigid IRLS geometry & 3-channel One Euro / Low-Pass smoothing → same-frame `stabilize.effect` (`gs_effect_set_texture_srgb`).
  - See [docs/stabilization-architecture.md](docs/stabilization-architecture.md) for geometry math, smoothing mappings, and presets.
  - Optional advanced backend: Modern Maxine NGC SDK retained as a separate optional backend for Gate G4 Active Speaker Detection.

## Prerequisites (Windows x64)

- Windows 10/11 x64 + NVIDIA RTX GPU + recent NVIDIA driver
- Visual Studio 2022 (or Build Tools 2022) with Desktop development with C++ and Windows 10/11 SDK
- CMake 3.28+ (VS 2022 bundled CMake 3.31 works)
- `third_party/maxine` cloned from `https://github.com/NVIDIA-Maxine/Maxine-AR-SDK` (excluded from Git; pinned at `f54db7ecaa0534b696d6194ac7252fc39e4d94a1` / `v0.8.7 Release`)
- **NVIDIA AR SDK v0.8.7** runtime installed (default: `C:\Program Files\NVIDIA Corporation\NVIDIA AR SDK`)

## Build & Test

### Pure Core Unit Tests Only (No OBS or NVIDIA SDK required)
```powershell
.\scripts\build.ps1 -CoreOnly
```

### Full Windows x64 OBS Plugin + Live GPU Integration Test
```powershell
.\scripts\setup.ps1
.\scripts\build.ps1
```

### Install to OBS Studio (ensure OBS is closed)
```powershell
.\scripts\install.ps1
```

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).  
NVIDIA Maxine AR SDK runtime components are proprietary and not redistributed in this repository.
