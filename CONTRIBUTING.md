# Contributing to OBS Face Lock

Thank you for contributing to **OBS Face Lock**!

## Architectural Invariants

All pull requests must preserve:
1. **GPU-first same-frame pipeline:** No full-frame CPU video readbacks or intentional frame buffering in normal operation.
2. **Color & alpha accuracy:** Preserve source color space, hardware sRGB handling (`OBS_SOURCE_SRGB`, `gs_effect_set_texture_srgb`), and alpha compositing.
3. **Independent stabilization channels:** Position, scale, and rotation locks and their temporal filters operate independently.
4. **Platform-neutral core:** Keep `src/tracking/` and `src/filter/settings.*` free of OBS, Windows, Direct3D, and NVIDIA headers so `FACE_LOCK_CORE_TESTS_ONLY=ON` continues to build cleanly.
5. **Settings & license compliance:** Preserve backward compatibility with existing OBS settings and comply with GNU GPL v3.0 ([LICENSE](LICENSE)). Do **not** commit proprietary NVIDIA runtime binaries, models, or `third_party/maxine/` files.

## Local Build & Test

```powershell
# Pure core unit tests (no OBS or NVIDIA SDK required)
.\scripts\build.ps1 -CoreOnly

# Full Windows x64 plugin + live GPU integration tests
.\scripts\build.ps1
```

Make sure all CTest targets (`obs_face_lock_core_tests` and `obs_face_lock_gpu_integration`) pass before opening a pull request.
