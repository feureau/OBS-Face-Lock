# OBS Face Lock — Codex implementation handover

**Specification:** v1.1 · 13 December 2026 (Backend revision: Legacy AR SDK v0.8.7 baseline + optional Modern NGC SDK for ASD)  
**Working project / plugin ID:** `obs-face-lock` · filter ID `obs_face_lock_filter`  
**Target:** Native OBS Studio video effect filter, Windows x64, NVIDIA RTX, Direct3D 11  
**Status:** Gates G0–G1 complete; Gate G2 in progress with Legacy NVIDIA AR SDK v0.8.7 (`third_party/maxine` @ `f54db7ecaa0534b696d6194ac7252fc39e4d94a1`).

> **v1.1 Backend Revision Note (13 Dec 2026):**  
> - **Baseline backend (Gates G2–G3):** Legacy NVIDIA AR SDK v0.8.7. Developer headers are auto-discovered from `third_party/maxine/nvar/include` (excluded from Git; pinned commit `f54db7ecaa0534b696d6194ac7252fc39e4d94a1`) and runtime DLLs/models are auto-discovered from `NV_AR_SDK_PATH` or `%ProgramFiles%\NVIDIA Corporation\NVIDIA AR SDK`. `MAXINE_ROOT` and the modern NGC SDK are **not** required for Gate G2.  
> - **Optional advanced backend (Gate G4+):** The modern Maxine NGC SDK is retained as a separate optional backend for features unavailable in v0.8.7, such as `NvAR_Feature_ActiveSpeakerDetection`.

## 0. Instructions for Codex

Build the complete native plugin described here, not merely a design, sample script or UI mockup. Inspect the existing working directory and any relevant files before modifying them. Create a dedicated `obs-face-lock` project if none exists; do not alter unrelated video-processing scripts. Use the official OBS plugin template and official NVIDIA Maxine AR SDK samples as integration references. Prefer an independent implementation; only reuse external code after checking its license and preserving attribution.

Follow the implementation sequence in §14. Do not invent SDK signatures, DLL names, landmark indices, feature packages or OBS API behavior. Verify these against the pinned headers, sample code and actual local installation. Document the exact dependency versions, commands, changed files, test output and unresolved issues. Do not claim that a Windows DLL or live GPU pipeline works unless it was actually built and tested. If the environment lacks Windows/RTX/SDK, implement and test platform-neutral logic, provide the remaining build instructions, and identify precisely which integration tests remain unrun. Missing optional features must be shown explicitly as unavailable, never silently simulated.

Priority order: (1) same-frame face lock, (2) correct alpha/borders and 1× zoom, (3) robust lifecycle and performance, (4) optional scale/roll, (5) multi-person and active speaker. All are part of v1 scope; phases are implementation gates, not permission to omit requested functionality. Defaults below are authoritative and supersede earlier design sketches.

## 1. Product requirements

The filter tracks a speaker's facial anchor in the untransformed input image, then translates the entire image so the anchor stays at a user-configurable output position. Default is the exact center (50%, 50%), 1.00× zoom, hard lock, every render frame that needs processing, no positional smoothing and no deliberate frame buffering. The output canvas is fixed; the image may move outside it. At 1×, a face near any source edge MUST still be centered if detectable. Do not clamp translation in transparent or black mode. Missing image regions are intentional; never synthesize missing face pixels. This is image stabilization, not merely camera auto-framing.

| Feature | Required behavior / default |
|---|---|
| Position lock | Enabled; same-frame, hard lock; weighted rigid facial landmarks |
| Scale lock | Optional, OFF; stabilize apparent face size |
| Rotation lock | Optional, OFF; in-plane head roll only |
| Multi-person tracking | Optional, OFF; persistent target selection |
| Active speaker | Optional, off with multi-person; local Maxine audio/video inference |
| Zoom | 1.00× default, manual framing; 1–4× suggested range |
| Target position | X=0.5, Y=0.5, adjustable independently |
| Edge handling | EXACTLY Transparent borders (default), Black borders, Clamp to source |
| Detection resolution | 640 px long edge proposed default, preserve aspect ratio |
| Detection cadence | Every frame by default; optional reduced cadence explicitly trades accuracy for performance |
| Modes | Hard Lock, Adaptive Lock, Smooth Follow |
| Output | Same dimensions as source by default (chosen to preserve normal filter semantics); selectable presets/custom output optional within v1 |
| GPU | No full-frame CPU readback in normal operation; preserve original texture for rendering |
| Diagnostics | Off; optional overlay and timing/status metrics |

No automatic border-driven zoom, custom border color, generative outpainting, physical PTZ, facial warping, or yaw/pitch correction. User-controlled scale lock may change scale; it is not automatic zoom to hide borders. Do not modify source audio, scene transforms, OBS canvas resolution or output encoder settings. Support webcam, capture card, and media sources with ordinary OBS GPU-rendered video. Initial platform is Windows x64 / D3D11; other OS, renderer and GPU support are out of scope. A source filter may see prior filters' output; “original” means the input to this filter, before its own transform, not necessarily raw sensor pixels.

### 1.1 Meaning of zero lag

The transform for frame F must be derived from the landmarks measured on F, not F−1. No deliberate frame queue on the stabilization path. There is still inference, synchronization, rendering, camera capture and OBS pipeline latency. Hard lock minimizes tracking phase lag but cannot remove landmark estimation noise, occlusions or hardware delays. Smooth Follow and reduced detection cadence deliberately relax the zero-tracking-lag goal; label them accordingly. Active speaker identity changes are inherently delayed by temporal inference and confirmation; they must not delay the selected person's ongoing positional tracking.

## 2. Dependencies and reproducible build

- C++20, MSVC x64, Windows SDK, Git, CMake (official template's required version; currently documentation lists 3.30.5 minimum for Windows/macOS), Visual Studio with Desktop development with C++ workload. Use the generator required by the pinned template, not an assumed VS version. Prefer VS 2022 if supported by chosen revision.
- OBS Studio / libobs: pin template commit, libobs target and supported OBS versions after inspecting installed OBS and template `buildspec.json`. Do not assume latest docs equal installed ABI. Link `OBS::libobs`; frontend API only if needed for UI/scene events; Qt only if needed for manual preview picker. Basic properties require no Qt.
- NVIDIA Maxine AR SDK Core, matching feature libraries and GPU-specific models for FaceBoxDetection, LandmarkDetection, optionally ActiveSpeakerDetection; CUDA runtime/driver dependencies as prescribed by pinned SDK. Use local inference, not hosted NIM. Modern AR SDK and older Broadcast redistributables are not interchangeable; older packages may not contain ASD.
- D3D11, DXGI, CUDA graphics interoperability / NvCVImage. Match OBS adapter with CUDA device by LUID or official interop enumeration. Do not assume CUDA device 0. No Python, FFmpeg or OpenCV runtime dependency. A small CPU audio resampler is acceptable.

### 2.1 Dependency discovery and SDK installation

1. Obtain SDK Core from NVIDIA NGC and install matching features using the Core-provided installer. NVIDIA documents separate feature downloads; discover exact names and versions from the installer. Example from prior research (verify against pinned package): `./install_feature.ps1 -features nvarfaceboxdetection,nvarlandmarkdetection`. Discover ASD feature name rather than assuming it. Record SDK, models, GPU architecture, driver and CUDA versions. Never store NGC credentials in source control, logs or packages.
2. Read the SDK's current `nvAR.h`/feature-specific headers, NvCVImage API and samples. First run official landmark and ASD samples locally with known test media. Establish supported resolution, pixel formats, batch behavior, output memory ownership, confidence semantics, quaternion convention, stream synchronization and ASD timing contract. If feature is missing, keep the base filter available and expose actionable status.
3. Configure explicit `MAXINE_ROOT` (CMake cache / env), with optional settings override for runtime root. Resolve model/feature folders using the SDK layout; validate required files and show missing components. Pin SHA/version in `docs/dependencies.md` and a machine-readable manifest. Use SDK-provided proxy/dynamic loading or audited delayed imports so missing runtime does not prevent OBS from loading plugin. Resolve symbols with actual headers; prefer official loader. Avoid global PATH changes and unsafe current-directory DLL lookup. Keep SDK handles alive until all instances are destroyed.
4. Do not redistribute NVIDIA DLLs/models or proprietary headers without confirming terms; provide separate official install instructions if required. Check OBS GPL obligations, template license and NVIDIA SDK/branding terms. Do not make unverified license-compatibility claims.

### 2.2 Build commands (Windows PowerShell; template-specific paths to verify)

```powershell
git clone https://github.com/obsproject/obs-plugintemplate.git obs-face-lock
Set-Location obs-face-lock
# Pin chosen template revision, then edit metadata and add source files.
cmake --list-presets
cmake --preset windows-x64 -DMAXINE_ROOT="C:/SDKs/MaxineAR" -DENABLE_FRONTEND_API=ON
cmake --build --preset windows-x64 --config RelWithDebInfo
ctest --test-dir build_x64 -C RelWithDebInfo --output-on-failure
cmake --install build_x64 --config RelWithDebInfo --prefix "$PWD/stage"
```

`MAXINE_ROOT` and test targets are to be implemented. Preserve template install helpers; inspect staged layout before copying. `scripts/setup.ps1` validates prerequisites, `build.ps1` configures/builds/tests, `install.ps1` copies only our plugin into the intended OBS plugin location and checks OBS is closed. Support an explicit install root (portable/test installation). Never overwrite OBS core or other plugins. Example Windows system-wide structure:

```text
C:/ProgramData/obs-studio/plugins/obs-face-lock/
  bin/64bit/obs-face-lock.dll
  data/locale/en-US.ini
  data/effects/stabilize.effect
  data/effects/downscale.effect
```

Verify installation layout for target OBS version. Package ZIP plus README, version manifest, license and third-party notices; keep proprietary dependencies separate unless redistribution approved. OBS Help > Log Files > View Current Log should show successful plugin registration, backend status and device/version diagnostics.

## 3. Repository architecture

```text
obs-face-lock/
  CMakeLists.txt, CMakePresets.json, buildspec.json, README.md, LICENSE
  src/
    plugin-main.cpp
    filter/face-lock-filter.{hpp,cpp}   # OBS lifecycle, render coordination
    filter/settings.{hpp,cpp}          # typed settings, defaults, migration
    maxine/sdk-loader.{hpp,cpp}        # dynamic loader, capability discovery
    maxine/landmark-tracker.{hpp,cpp}  # face boxes + landmarks
    maxine/speaker-detector.{hpp,cpp}  # optional ASD worker
    gpu/d3d11-interop.{hpp,cpp}        # adapter, texture, CUDA interop
    gpu/texture-manager.{hpp,cpp}      # capture, downscale, output, cache
    gpu/gpu-timer.{hpp,cpp}
    tracking/landmark-anchor.{hpp,cpp}
    tracking/face-geometry.{hpp,cpp}    # scale/roll/quality
    tracking/target-selector.{hpp,cpp} # tracking IDs, association
    tracking/motion-filter.{hpp,cpp}   # hard/adaptive/smooth
    tracking/transform.{hpp,cpp}       # pure math, inverse affine
    tracking/edge-solver.{hpp,cpp}     # clamp mode only
    audio/audio-capture.{hpp,cpp}
    audio/audio-aligner.{hpp,cpp}
    ui/properties.{hpp,cpp}
    ui/debug-overlay.{hpp,cpp}
  data/effects/{stabilize,downscale}.effect
  data/locale/en-US.ini
  tests/                              # portable math/state + Windows integration
  scripts/{setup,build,install,uninstall}.ps1
  docs/{dependencies,architecture,testing,benchmark,known-issues}.md
```

Keep pure geometry/selection code independent of OBS, Windows and NVIDIA headers so it can be tested with synthetic inputs, including on Linux CI. CMake option `FACE_LOCK_CORE_TESTS_ONLY` should build and run these tests without SDK or OBS. Avoid a monolithic filter class. Use RAII for OBS references, graphics objects, D3D COM, CUDA streams, Maxine handles and interop map/unmap. Define interfaces for fake inference in tests; production build must use real Maxine, not fake detector.

### 3.1 Suggested internal types

```cpp
struct FrameKey { uint64_t epoch, renderTick; uint32_t width, height; };
struct FaceSample {
  uint64_t id; FrameKey frame; int64_t timestampNs;
  RectF boxPx; std::vector<Vec2> landmarksPx; std::vector<float> confidence;
  std::optional<Quaternion> pose; float quality; bool valid;
};
struct Geometry { Vec2 anchorPx; float sizePx, rollRad; bool valid; };
struct Transform { Mat2 linear; Vec2 translation; bool valid; };
struct SpeakerResult {
  uint64_t epoch, analyzedSequence; int64_t analyzedTimestampNs;
  std::vector<SpeakerFace> faces; // ASD ID, bbox, audio ID, confidence, speaking
};
```

Actual types may differ; document ownership, units and thread affinity. Use immutable settings snapshots and small immutable result messages. No OBS/D3D raw pointer may outlive its owner. All frame/time IDs are scoped to a generation; never apply results from an earlier generation after reset.

## 4. OBS integration and GPU execution

Register a native video effect filter (`OBS_SOURCE_TYPE_FILTER`, video and custom draw flags as appropriate for pinned libobs), with module metadata and stable localized display name “Face Lock (NVIDIA Maxine)” (working name, branding review before distribution). Use `obs_source_info` callbacks: create, destroy, get_name, get_defaults, get_properties, update, video_tick, video_render, get_width/get_height where supported, filter_add/remove and video_get_color_space as appropriate. Inspect actual flags and draw semantics in target libobs. Do not implement CPU `filter_video` as normal processing path.

- On create: store OBS source context, immutable settings, capability state. Schedule expensive initialization safely; do not block OBS UI. GPU creation/destruction must occur under correct graphics context; OBS callbacks may already own it. Avoid nested graphics locks unless documented safe.
- On tick: increment per-filter render epoch/tick or use reliable host video-frame identity; update monotonic timestamp and settings state. Do not run inference in tick without a captured texture. Do not use texture pointer equality as a frame ID. Some camera frames are repeated at higher OBS FPS; if no reliable source timestamp exists, process once per OBS render tick, not claim once per unique sensor frame.
- On render: obtain filter target with proper lifetime; capture it exactly once into owned texrender, respecting filter-chain semantics, native dimensions and color space. Use documented filter-processing path or verified custom capture pattern; never bypass earlier filters accidentally, recurse into self, or double-render input. Save/restore matrix, viewport, blend, projection, color-space and render-target state. `obs_source_process_filter_begin/end` may not expose intermediate texture; inspect compatible custom path (`gs_texrender_*`, `obs_source_video_render`, etc.) rather than assume it does. Native `gs_texture_get_obj` requires checking actual backend object representation against libobs source.
- Cache processed output (or original texture + transform) for repeated render calls in the same tick/format/size. Never return stale image for a new tick. Keep one synchronous inference per rendered frame, no duplicate per preview/program pass where compatible. Color-space changes invalidate cache; verify Studio Mode and multiple scene uses.
- Draw output with the correct alpha compositing convention and OBS effect technique. For capture failure/SDK absent, pass through using documented `obs_source_skip_video_filter` or identity render path, never blank/crash OBS. If a configured output size differs, preserve documented dimensions via identity fit rather than changing source bounds unexpectedly.
- On removal/destroy: cancel work, detach audio capture callbacks, stop/join workers outside graphics locks, drain GPU resources and release in reverse order. No callbacks after destroy. Avoid render waiting for worker that is waiting for graphics context. Avoid global CUDA reset or `cudaDeviceReset`.

### 4.1 Dataflow (default hard-lock path)

```text
OBS target -> owned source texture (full resolution, alpha/color preserved)
                 |                                 |
                 |                                 +--> final affine shader
                 v                                            ^
GPU downscale + color conversion                              |
                 v                                            |
D3D11 interop texture -> CUDA / NvCVImage -> Maxine landmarks  |
                 v                                            |
small output metadata -> validate -> anchor/transform ---------+
                 v
(optional separate GPU copy + audio -> ASD worker -> target ID only)
```

No GPU-to-CPU full video transfer, staging readback, OpenCV mat, JPEG, or extra encoder in normal path. Small CPU landmark metadata and matrices are permitted. Preserve source alpha and original bit depth where possible; inference copy may be 8-bit BGR SDR. Use dedicated interop texture with SDK-compatible DXGI format and flags, not arbitrary OBS swap chain texture. Allocate persistent CUDA BGR image, scratch buffers and D3D11 resources; resize only as needed. 640 long-edge means e.g. 640×360 for 16:9, 360×640 for portrait. Round to supported dimensions and maintain exact mapping; no anisotropic stretch. No upscale of already smaller source unless explicitly supported/necessary. Optional higher resolutions 320/640/960/1280/native. Small faces may need higher inference resolution.

### 4.2 GPU interop synchronization

Use documented `NvCVImage_InitFromD3DTexture`, `NvCVImage_MapResource`, `NvCVImage_Transfer`, `NvCVImage_UnmapResource` or supported CUDA/D3D11 equivalent. Verify function signatures, resource-map direction and stream semantics in the pinned NvCVImage headers. Wrap/register once per stable texture; map/unmap per actual resource use as required. Do not keep D3D texture mapped while D3D writes it. The intended sequence:

1. Finish OBS render/copy to owned interop texture; avoid simultaneously binding it as render target and shader resource. Establish D3D -> CUDA ordering via documented interop primitive.
2. Map on the matching CUDA context/stream, transfer/convert into owned GPU BGR input, unmap when all accesses to wrapped texture have completed according to API contract. Never assume an async unmap makes the texture immediately reusable without the documented fence/order.
3. Run Maxine on owned BGR buffer. Synchronize only the stream/event necessary for host-visible landmarks and successful release of mapped resource. `NvAR_Run` completion behavior must be checked; avoid a per-frame device-wide sync. Do not read metadata before completion.
4. Compute transform and render original source texture; no worker involvement on default path.

Use separate streams/owned buffers for ASD and landmark inference; never concurrently call same feature handle. A worker must not use OBS graphics context unless explicitly designed and synchronized. ASD frames go through a bounded pool of independent CUDA buffers with completion events. No reuse while queued or in-flight. Prefer same adapter, same compatible CUDA primary context as required; explicitly push/pop context per thread if needed. Verify SDK initialization and context ownership; do not destroy another component's CUDA context. On device loss or resource failure, stop new GPU work, discard stale generation, tear down safely, recover with backoff or remain pass-through.

### 4.3 Color and alpha

Use SDR path first, then validate HDR/extended color support using target OBS `video_get_color_space` and graphics docs. Render in the appropriate source/output working space using matching texrender format and OBS color conversion techniques; preserve HDR/SDR and alpha in final pass. Only inference image is converted to SDK-required SDR 8-bit BGR (proper tone mapping for HDR). Do not silently clamp HDR output to SDR or use sRGB conversion twice. Verify premultiplied/straight alpha contract and edge filtering; preserve source alpha for inside pixels. If unsupported format cannot be processed correctly, pass through with status; document remaining compatibility. Transparent border = RGBA zero; black border = RGB zero, alpha 1 in relevant working color space. Check real composition over bright patterned sources, not just black OBS preview.

## 5. Maxine landmark tracker

Use `NvAR_Feature_LandmarkDetection` and when needed `NvAR_Feature_FaceBoxDetection`. NVIDIA docs confirm implicit landmark detection selects largest face when no boxes are provided [R3]. That is insufficient for persistent target identity if others enter. Use explicit boxes + association in production when target continuity matters, even in single-person mode if multiple faces are detected. Optimize to single selected landmark inference, not all faces by default. Face box detection each processed frame or validated native tracking path. No silent switch to largest face once a target has been acquired.

Initialization sequence (illustrative; use installed definitions): create feature, configure model path and stream, set landmark count (68 initial preference), batch size and temporal options; load; query actual output counts/confidence dimensions; allocate and bind buffers, then run. `NvAR_Create`, `NvAR_SetString`, `NvAR_SetU32`, `NvAR_SetCudaStream`, `NvAR_Load`, `NvAR_GetU32`, `NvAR_SetObject`, `NvAR_SetF32Array`, `NvAR_Run`, `NvAR_Destroy` are relevant documented API families. Confirm order from sample and check EVERY returned status. Configure `NvAR_Parameter_Config(Temporal)` off initially for hard lock; determine whether bitfields apply to selected version. Warm up outside critical render where safe, and measure first-run stalls. Use `Landmarks_Size`, `LandmarksConfidence_Size` etc. only if defined by actual headers; no assumed array capacity or confidence range. Use correct `NvAR_BBoxes`/tracking output struct and actual maximum capacity/count; validate batch size exactly, never read beyond written elements. Query pose availability; disable pose compensation if unsupported rather than invent it.

Input video for all detection is always pre-transform. For each successful inference map points and boxes from detection coordinates to source pixel coordinates via exact inverse downscale/letterbox transform. Invalidate nonfinite points, bad count, invalid bounding box, out-of-range coordinates beyond plausible partial-face bounds, low quality and degenerate size. Confidence may be per-point or global depending on SDK: use verified semantics and calibrate threshold on actual samples. Use landmark confidence and residual consistency, not naive assumption all scores are 0–1. No reinitialization on edge/target/zoom changes; reinitialize on model config, resolution or GPU changes if SDK demands.

### 5.1 Anchor extraction

Default: a fixed weighted combination of rigid eye-corner and nose-bridge landmarks, excluding mouth/jaw/eyebrow motion. Derive a 68- or 126-point mapping from official model diagram/header/sample, not guessed indices. For conventional 68-point topology the eye corners and nose bridge are candidates but confirm correspondence before use. Group by anatomical feature, compute group center, combine with stable group weights (initial proposal eye midpoint 0.6, nose bridge 0.4). Confidence may reduce a group's reliability; do not allow abrupt changing weights to move the reference point arbitrarily. Use same fixed canonical anchor in all modes. If a subset is occluded, prefer robust fit to canonical template with reliable landmarks; if underconstrained, hold last good transform. Optional anchor selector: weighted (default), nose bridge, eye midpoint, bounding box center.

For additional robustness fit a weighted 2D similarity transform from a canonical stable landmark set using weighted least squares/Procrustes with robust residual rejection. Derive anchor, scale, roll from fit. Canonical template may be captured from initial reliable face for each target; anchor coordinates must remain anatomically consistent across recalibration. For pose-aware scale, use verified head quaternion/3D reference only after testing yaw/pitch and quaternion conventions; do not divide by cosine near profile. In extreme yaw, hold scale/roll independently if uncertain. No facial reconstruction. Hard mode does not apply temporal smoothing; spatial robustness is allowed.

### 5.2 Persistent target IDs

If SDK FaceBoxDetection supports tracking IDs, verify behavior and use within a generation; otherwise implement association. Maintain local tracks with monotonically increasing IDs, bbox, anchor, predicted velocity, lastSeen, quality, optional appearance-free geometric signature, and calibration. Associate detections to predicted tracks via gated IoU + normalized center distance + size change (Hungarian or exhaustive small-N assignment); reject ambiguous matches. Suggested starting gates: IoU >=0.15 OR center distance <=0.75 bbox diagonal; reject large scale jump >2× unless reacquiring. Track prediction is for association, not replacing current measured anchor in hard lock. Tune gates, document ID switch metrics. Acquire highest-quality prominent face once; retain until lost. Single-person mode does not continuously choose largest. Short occlusions retain ID; after expiry new IDs, no guaranteed person re-identification across long absence. Do not claim biometric identity recognition. Multi-person cap default 4, options 2/3/4/6/8 subject to actual SDK/GPU support. Track boxes for candidates; landmarks only selected face or supported batch for imminent switches. Avoid increasing default workload unnecessarily.

## 6. Geometry: exact coordinate and shader contract

Use source and output pixel coordinates with top-left origin, +X right, +Y down. Input W,H; output Ow,Oh. Pixel centers at i+0.5. Face anchor A in input pixels, desired T=(target_x*Ow,target_y*Oh). At 1× with same dimensions, base scale exactly 1. If aspect differs, choose fit (contain) as default base scale `b=min(Ow/W, Oh/H)` to avoid implicit crop; allow output sizing without stretching. Clamp mode with mismatched aspect may require cover and conflicts with no auto zoom; use policy below, never silently change scale. Manual zoom z. If scale lock enabled valid correction c=Sref/Scur; else c=1. `s=b*z*c`. Scale must be finite and positive. Roll angle positive clockwise in screen coordinates; correction `theta=wrap(referenceRoll-currentRoll)*strength` (validate sign with synthetic tests). Rotation matrix `R=[[cos,-sin],[sin,cos]]`. Forward linear M=sR; translation D=T-M*A. For no position lock, target is identity-scaled/fit anchor around canvas center (`T=Ocenter+b*(A-Icenter)` or with manual zoom `T=Ocenter+b*z*(A-Icenter)`); scale/roll correction pivots around that anchor and does not independently center it. If all locks off, manual zoom is about image/canvas center. Make this pivot choice explicit and test.

```cpp
Vec2 target = {settings.targetX * Ow, settings.targetY * Oh};
Mat2 M = scale * rotation(theta);
Vec2 D = target - M * anchor;
// shader inverse: input_px = inverse(M) * (output_px - D)
```

For each output pixel q, get p=M^-1(q-D); normalized uv=(p.x/W,p.y/H). If outside valid source rectangle, output transparent or black as specified. Otherwise sample original texture with clamp sampler (not wrap or edge-repeat outside image); explicit bounds check BEFORE sampling. Use pixel-space matrices for aspect-ratio-correct rotation. Do not rotate normalized UV directly on nonsquare frames. Use inverse linear plus inverse offset uniforms; OBS effect syntax must be validated by actual shader compilation. Example conceptual effect body (not complete OBS effect):

```hlsl
float2 out_px = v_in.uv * output_size;
float2 src_px = mul(inv_linear, out_px) + inv_offset;
float2 uv = src_px / source_size;
if (any(uv < 0.0) || any(uv > 1.0))
    return float4(0, 0, 0, border_alpha);
return image.Sample(linear_clamp_sampler, uv);
```

Set border_alpha=0 transparent; 1 black. Respect actual shader compiler matrix layout and multiplication conventions. `gs_effect_t` techniques include standard vertex transform and `ViewProj`; use OBS effect reference, not raw untested HLSL. Bilinear subpixel sampling; optional higher-quality resampling later only if performance permits. Exact integer translation at 1× must not introduce unnecessary filtering blur. Identity transform should preserve pixels and alpha within format precision.

### 6.1 Edge handling — exact three choices

**Transparent borders (default):** translation unrestricted. Empty areas including rotated corners are fully transparent (0,0,0,0). Existing underlying OBS sources show through. At 1×, source and output same size, measured A=(0.95W,0.5H), target=(0.5W,0.5H), D=(-0.45W,0), rightmost 45% of output is transparent; anchor remains centered. No zoom adjustment.

**Black borders:** same transform, but exposed pixels opaque black (0,0,0,1). Do not change inside source alpha in either mode.

**Clamp to source:** keep the viewport inside transformed source when possible, sacrificing exact lock. For arbitrary rotation solve in source axes: let B=M^-1; output corners q_i=(0,0),(Ow,0),(0,Oh),(Ow,Oh); p_i=B*q_i. The inverse translation k=-B*D must satisfy `-min(p_i.x) <= k.x <= W-max(p_i.x)`, and analogous Y. Clamp desired k to these intervals then recover D=-M*k. This is the minimal correction in source space for similarity transforms. Never use axis-aligned output bounding box alone for rotated image. Infeasible if either interval is empty: first reduce/disable rotation correction toward zero (find feasible angle, e.g. conservative search), then relax scale-lock correction toward neutral if that restores feasibility without changing manual zoom. If fixed manual zoom + base fit cannot fill output at zero roll (e.g. aspect ratio mismatch), clamp translation on feasible axes and center on infeasible ones; unavoidable exposed pixels use transparent fallback, report `Clamp infeasible` in status. Do not silently auto-zoom, stretch, or change user zoom. For equal-aspect 1×, clamp gives zero translation; expected. Explain this tradeoff in UI. This infeasible-case rule is a proposed engineering decision, not a user-requested fourth edge option.

## 7. Scale and rotation locks

Each of position, scale and rotation can be enabled independently. The combined matrix is applied in one GPU effect pass. Scale/rotation default off. No additional inference model unless genuinely needed (head pose may be available from landmark inference).

### 7.1 Face scale

- `Capture current face size` default: capture reference from first valid geometry after enabling, explicit recalibrate button, or target switch; capture only from sufficiently confident landmarks, before manual zoom. Persist calibration policy, not transient biometric landmarks, across scene reload. Maintain per-track reference while active; when switching to a new target use its current reference or a shared custom size as configured.
- `Custom face size`: desired apparent face height fraction of output height at user zoom 1× (default 30%, range 5–90%). Use a documented size metric; if estimating via rigid landmark distance, convert to equivalent face height with calibrated ratio, not raw interocular distance mislabeled as height. For capture-current use same size metric consistently.
- `c = Sref/Scur` in matched source geometry for capture mode; for custom mode `c = target_fraction*Oh/(b*Scur)` with Scur estimated face height. `s=b*z*c`. Thus manual zoom scales final result intentionally even with scale lock. Reject degenerate measurement. Proposed safe correction bounds 0.5–3× (configurable advanced bounds) independent of manual zoom; display saturation status. No unintended border-driven adjustment. Scale lock may zoom below 1× effective scale as needed.
- Use rigid landmark pair distances / robust similarity fit, optionally pose-aware projection where verified. Freeze scale on extreme pose or unreliable face, while valid position still updates. Optional scale response/smoothing independent from hard positional lock (default 0 for hard lock; allow jitter reduction). Calibration resets on explicit button, track generation/source-size change, or enable edge. Do not recalibrate every frame.

### 7.2 Roll correction

- Reference `Upright` (default, 0 rad) or `Capture current angle`; explicit recalibrate button. Use verified head pose roll or robust eye-line/landmark fit. If pose is unavailable use 2D rotation from stable landmarks; do not infer Euler order blindly. Validate with rotated input +/-30 degrees and mirrored source. Use wrapped angle difference to prevent jumps at +/-pi. Strength 0–100%, default 100. Optionally limit correction magnitude (proposed +/-45° adjustable) and report saturation. No yaw/pitch warping. Hold roll on occlusion/low confidence. Rotation around face anchor with border mode applied to resulting corners.
- When scale/roll off, use neutral correction exactly; retain manual zoom. Changing reference/mode should not reload Maxine. If no position lock, preserve anchor's baseline manually zoomed location instead of automatically centering it (§6).

## 8. Motion modes, lost-face state and transitions

Hard Lock: use validated geometry from current frame directly; smoothing=0, deadzone=0, no prediction-based substitution when current measurement valid. Spatial robust averaging is allowed. Optional detection interval >1 means reuse previous transform between detections, explicitly compromises zero lag. At hard-lock defaults, no lag induced by controller. Do not apply OBS source transform each frame via UI/scene API; use shader only.

Adaptive Lock: One Euro or equivalent speed-adaptive low-pass on anchor. Use timestamps in seconds, not fixed per-frame alpha: `alpha=1/(1+1/(2*pi*fc*dt))`, filtered derivative, cutoff `minCutoff+beta*speed`. Choose normalized source coordinates for consistent units and document tuning. Proposed min cutoff 2 Hz, derivative cutoff 1 Hz, beta adjustable (initial 5 with normalized units); tune with replay. High speed -> high cutoff, low speed -> reduce jitter. Deadzone default 0, optional pixels or normalized output fraction. Hard lock must bypass this entirely.

Smooth Follow: critically damped second-order controller on anchor/crop in pixel coordinates, or analytic spring integration. Proposed response time 0.20 s, optional deadzone; time-based behavior at variable FPS. For target x and current y with velocity v, omega>0, e=y-x, j=v+omega*e; update `y=x+(e+j*dt)*exp(-omega*dt)`, `v=(v-omega*j*dt)*exp(-omega*dt)`. Treat target as constant over integration interval. Reset derivative on source change or long gaps; cap pathological dt. Document that smooth mode allows face movement in output. Scale/roll filtering independent and angle-aware.

State machine: `UNINITIALIZED -> ACQUIRING -> TRACKING -> HOLDING -> RETURNING -> ACQUIRING`, plus `UNAVAILABLE/ERROR`. On first valid face lock immediately by default; no animation. On invalid/occluded face retain last valid transform for proposed 500 ms; do not jump to another face during hold. After hold, optionally keep forever or transition to baseline manual zoom/identity over proposed 300 ms, default return. Reacquire valid same target immediately for hard mode. Track expiry proposal 2 s; can retain during lost-face hold if plausible. Separate this from active-speaker silence hold. On source resize/scene discontinuity/seek/device reset increment generation, reset history and calibration, invalidate cache; don't reset merely on switching program/preview when source continuous. Stale metadata is never marked as fresh lock. On transient backend error, hold only within configured loss policy; on persistent failure pass through and report. No unbounded render wait or queue. A GPU driver/inference call can stall despite software policy; do not promise a hard real-time timeout unless implementation actually can enforce it. Never abandon in-flight resources unsafely.

## 9. Multi-person and active-speaker selection

Disabled by default. Once enabled, available selection modes: Active speaker (NVIDIA AI; default selection when enabling multi), Manual selection, Largest face, Closest to center, Leftmost face, Rightmost face. Single-person default retains acquired target. Geometric modes evaluate candidates in original input space and use quality gating plus hysteresis/hold to avoid switching on tiny changes. Manual mode lists local track IDs and stable labels; provide debug preview with numbered boxes (prefer native properties dropdown + overlay initially; optional Qt preview picker if necessary). Never persist transient track ID across restarts. Manual target disappearance follows loss policy; do not silently switch to a different person without configured behavior.

Active speaker is a separate asynchronous identity service; it must not produce the transform. Its result selects a current local track ID. The landmark path still analyzes the selected face on every current frame, including after switch. Do not apply ASD's historical bbox directly to current video or use its delayed frame as output. If ASD unavailable, show explicit status and retain last valid target or use configurable geometric fallback; manual and geometric modes remain usable.

### 9.1 Verified SDK constraints and integration contract

NVIDIA AR SDK documentation [R3,R4,R5] describes a local `NvAR_Feature_ActiveSpeakerDetection` feature using image plus audio; there is temporal warm-up and delayed outputs. The current docs describe separate single-speaker audio tracks or diarization-guided logical tracks. This is NOT a guarantee that a single shared microphone containing arbitrary mixed speech can directly identify each face. Do not treat a mixed track duplicated N times as separated speech without diarization. For a shared microphone, support it for known single speaker or a validated live diarization adapter, otherwise clearly disable reliable multi-speaker active selection for that configuration. Multiple microphones (one person per track) are the initial supported multi-person audio setup. The SDK feature must be available on the pinned Windows/GPU build; validate official sample before enabling UI mode. No cloud inference or upload.

Implement `SpeakerDetector` using the installed ASD header (current docs reference `nvARActiveSpeakerDetection.h`). Relevant API objects, verify exact sizes and parameter order:

| Direction | SDK property / type |
|---|---|
| Feature | `NvAR_Feature_ActiveSpeakerDetection` |
| Input | `Image` (GPU BGR/U8), `AudioFrameData` (`NvAR_AudioFrameData` with `NvAR_AudioFrame` per track) |
| Input | `ActiveAudioIDs` (`NvAR_ActiveAudioIds`), `NewShot`, `Flush` as supported |
| Config | frame/sample rate, audio-track limits, output limits, `Flags`, `SyncTolerance`, model directory, CUDA stream; use exact names from headers |
| Output | `ActiveSpeakerTrackingData` (`NvAR_ActiveSpeakerTrackingData`, array of `NvAR_SpeakerTrackingBBox`) |
| Output | `Ready` status; check before consuming |

Inspect sample for audio length calculation, startup/output offset, flush and discontinuity rules. Allocate arrays with actual SDK max output identities; never treat capacity as returned count. Copy output fields (bbox, SDK tracking ID, audio ID, confidence, speaking state) into our metadata before next run. In newer versions optional VAD or silent-track filtering and low/high voice-activity smoothing exist; choose one supported policy, avoid mutually exclusive flags. In absence of authoritative activity metadata, use supported VAD candidate-track filtering where available. Configure ASD at a validated supported frame cadence (proposed 25/30 fps) without affecting positional frame rate; SDK may have minimum cadence and own decimation. Measure actual temporal delay, do not guess it from inference time.

### 9.2 OBS audio acquisition and alignment

- UI lists OBS audio-capable sources and camera embedded audio when available; map source UUID (preferred) or stable resolvable identifier to logical `audio_id`, rebind on rename/removal/reload. Support separate mic inputs. Avoid registering duplicate callbacks for same source. Use documented `obs_source_add_audio_capture_callback` / remove equivalent and appropriate source references; confirm callback format, muted behavior, timestamp domain and sample rate in pinned libobs. No changes to audio mixer/output, no extra audio delay for same-frame mode.
- Audio callback must copy required samples into bounded ring immediately, no inference, blocking locks, UI calls or GPU calls. Respect source lifetime and thread. Normalize to mono float [-1,1], resample to supported sample rate (16 kHz proposed for low overhead; current docs list 16k/44.1k/48k); use good resampler with persistent state. Keep timestamp and sample counter per track. Source audio may include configured sync offset; determine actual callback timestamp relation to capture and allow per-track manual offset for synchronization. Handle mute, gaps and discontinuities. Do not fabricate speech on missing input.
- Video capture render timestamp may differ from actual camera acquisition. Use same OBS monotonic time domain or calibrated offset, verify via clap/AV sync fixture. Use rational sample boundaries per video frame, e.g. `start=floor(n*Fs/fps)`, `end=floor((n+1)*Fs/fps)` for constant FPS; use exact rational arithmetic and timestamp intervals for variable cadence. No cumulative rounding drift. Worker waits only for bounded audio availability, never stalls render; use documented silence/gap handling, or reset on discontinuity. Maintain audio ring duration enough for validated model context and bounded worker queue; suggested 10 s initial cap, not unbounded.
- GPU video ring contains owned BGR buffers, frame timestamp, sequence, generation, and CUDA completion event. Worker consumes in order at selected cadence; queue bounded (initial proposal 4–8 frames, tune). If overload drops a frame in a temporal model, follow SDK continuity requirements: reset/reinitialize or explicitly supported discontinuity path, never feed arbitrary gaps as continuous data. Repeated overload disables ASD with actionable status while geometric tracking continues. Do not launch default landmark processing behind an unlimited ASD queue; separate streams, lower-priority stream where supported and measured, and limit ASD frequency/resource usage.

### 9.3 Temporal association and switch logic

Store recent local track history keyed by generation and ASD input sequence/timestamp. Retain enough history for measured ASD lookback (initial 10 s bounded; adjust). For each Ready output, determine corresponding analyzed frame via documented sample offset/sequence contract; if timing cannot be established, block auto-switch and report unsupported mapping. Associate ASD boxes with local track boxes at that historical time using IoU and center gates. Map ASD tracking IDs to local IDs with confidence/hysteresis; never equate unrelated ID namespaces. Resolve historical ID to currently visible valid track, reject stale/ambiguous results, reset mapping after shot change/source reset. Age thresholds should account for measured intrinsic model delay; separately log processing age and additional queue age. No direct historical coordinate transforms.

Switch rules (proposed defaults, configurable): candidate continuously speaking >=300 ms based on analyzed time; current target held >=1000 ms based on current output time; retain last target during silence for 2000 ms and by default continue retaining afterward while valid (optional return to fallback); overlapping speakers do not cause switching by default; choose highest-confidence eligible candidate if overlap switching enabled. Confirm candidate valid in present frame at switch time. Clear candidate on contradictory result or discontinuity. Transition default instant: selected new face locks on current frame. Optional smooth switch duration 300 ms, interpolate pivot/scale/roll using ease-in-out or damped controller and shortest angle; recompute destination from current new face every frame; during transition no guarantee of exact lock. Tracking mode resumes immediately after transition. Manual switch can bypass speaker hold timers, while honoring selected transition. No transition on ordinary same-person motion. Expose warm-up, audio unavailable, ambiguous, speaker ID and switch reason diagnostics.

## 10. Settings and OBS properties

Use OBS data defaults, properties, localized strings, typed validation, and `schema_version`. Values shown below form initial persisted schema; numbers not directly requested are proposed engineering defaults, subject to measured tuning. Internal runtime state (tracked IDs, calibration, queues, GPU handles) not persisted. Normalize old aliases if migrating, including `lock_face_size` -> `lock_scale`, `stabilize_rotation` -> `lock_rotation`; `edge_handling` recognizes only three enums, fallback transparent. Never restore earlier black-border or 1.5× default.

```json
{
  "schema_version": 1,
  "enabled": true,
  "tracking_mode": "hard_lock",
  "processing_mode": "same_frame",
  "tracking_anchor": "weighted_landmarks",
  "lock_position": true,
  "lock_scale": false,
  "lock_rotation": false,
  "target_x": 0.5,
  "target_y": 0.5,
  "zoom": 1.0,
  "edge_handling": "transparent",
  "smoothing": 0.0,
  "deadzone": 0.0,
  "adaptive_min_cutoff_hz": 2.0,
  "adaptive_beta": 5.0,
  "smooth_response_ms": 200,
  "scale_reference": "capture_current",
  "target_face_height": 0.30,
  "scale_min_correction": 0.5,
  "scale_max_correction": 3.0,
  "scale_smoothing": 0.0,
  "rotation_reference": "upright",
  "rotation_strength": 1.0,
  "rotation_max_degrees": 45.0,
  "rotation_smoothing": 0.0,
  "multi_person": false,
  "max_tracked_people": 4,
  "target_selection": "active_speaker",
  "speaker_confirmation_ms": 300,
  "minimum_target_hold_ms": 1000,
  "silence_hold_ms": 2000,
  "retain_last_speaker": true,
  "switch_on_overlapping_speech": false,
  "switch_transition": "instant",
  "transition_duration_ms": 300,
  "audio_sources": [],
  "asd_fps": 30,
  "asd_sample_rate": 16000,
  "asd_fallback": "retain_target",
  "detection_resolution": 640,
  "detection_interval": 1,
  "landmark_count": 68,
  "temporal_optimization": false,
  "lost_face_hold_ms": 500,
  "lost_face_action": "return_to_baseline",
  "lost_face_return_ms": 300,
  "output_resolution": "source",
  "output_width": 1920,
  "output_height": 1080,
  "debug_overlay": false,
  "performance_logging": false,
  "maxine_root": ""
}
```

Properties order: backend status (GPU/SDK/model readiness and error help); Stabilization (independent locks, mode, conditional calibration and smoothing controls); Framing (zoom 1–4, step 0.01, normalized target shown as 0–100%, Edge handling exactly Transparent borders / Black borders / Clamp to source; output source/1080p/1440p/2160p/vertical/custom); Tracking quality (anchor, resolution, cadence, temporal option, lost-face settings); Multi-person (enable, selection mode, candidate count, manual target list or ASD audio mapping, switching timers/transition); Diagnostics (overlay, timing log, reset/recalibrate). Put advanced options in groups, hide irrelevant controls through property modified callbacks. Show tooltip for clamp at 1×; no auto-zoom UI or custom border color. Disable unsupported features with explanatory status, not silent fallback. Validate finite floats, enum values, min/max, dimension bounds against GPU/OBS limits and max SDK batch; don't trust persisted JSON. Render controls update atomically without resource rebuild unless required. Defaults button resets settings and runtime state. Locale file covers UI text. Add OBS hotkeys for recenter/recalibrate and manual next/previous target if feasible; not mandatory for initial UI. Default `processing_mode` same_frame; async/buffered modes discussed earlier are not required in v1; if implemented as additional opt-in modes, label latency, match metadata to frames for buffered mode, document audio sync impact. Do not automatically switch modes behind user's back.

## 11. Diagnostics and performance

Expose backend readiness, selected GPU/device, SDK version, tracking state, selected track ID, valid landmark count/confidence, face anchor, residual error, actual effective scale/roll, border mode, clamp saturation, render tick/frame ID, detection cadence, timing, ASD queue depth/result age/ready/switch reason. Optional overlay should distinguish input geometry from transformed output coordinates (transform landmarks correctly). Overlay off by default; no debug data in production output unless deliberately enabled. Prefer a separate preview or clear warning that debug overlay is recorded/streamed. Logs rate limited; no raw video/audio/biometric data, no credentials. Aggregate latency percentiles without per-frame logging overhead.

Measure capture/downscale, interop wait/copy, landmark run, synchronization, CPU solve, final render and end-to-end CPU render callback. Use appropriate GPU timestamp queries or CUDA events read asynchronously (do not add extra device synchronization just for metrics). Separate render callback wall time from GPU execution, model benchmark and glass-to-glass latency. NVIDIA published standalone Windows landmark benchmarks are approximately sub-ms on several RTX models [R8], but not end-to-end OBS measurements. Provisional target base path 1–3 ms additional processing on suitable RTX at 640 detection; 60 FPS sustained priority, 120 FPS stretch. At 60 fps whole OBS budget 16.67 ms, at 120 fps 8.33 ms; other sources/encoding/game share budget. Report p50/p95/p99, max, dropped/lagged frames and utilization, not just average. Goal zero intentional buffering, zero full-frame readback. No promise of guaranteed 120 FPS or physically zero latency. ASD overhead is optional, can be much higher, and must be separately profiled.

Optimization: preallocate all GPU and common CPU buffers, avoid per-frame allocation and device-wide sync, cache same-tick output, minimize map/unmap, warm up, skip when source not rendered, make inference resolution/cadence configurable. Do not reduce default tracking cadence secretly. Optional runtime fallback on overload must be opt-in or clearly reported; no continuous degraded output represented as Hard Lock. Measure on actual NVIDIA GPU with OBS recording plus representative GPU contention. NVENC encoding may compete for graphics/CUDA resources indirectly; test with NVENC recording, not assume independence.

## 12. Resource and failure management

| Failure | Expected behavior |
|---|---|
| No RTX / wrong adapter / unsupported graphics API | Filter loads, identity pass-through, clear status and instructions |
| SDK/DLL/model missing or wrong version | Base OBS module loads; no crash; show exact dependency problem; retry on explicit request |
| ASD feature missing | Position/scale/roll and geometric modes still work; ASD disabled with reason |
| No valid face / partial occlusion | Hold then configured return; no false lock status |
| Bad landmark/pose | Reject affected component, avoid NaN/Inf transform |
| Multiple faces / ID ambiguity | Keep target or hold, not arbitrary jump |
| Camera resolution or color space changes | Recreate only dependent resources, new generation, safe pass-through during rebuild |
| Source removed / device reset / OBS shutdown | Cancel tasks, detach callbacks, drain safely, no leaks/deadlock/use-after-free |
| Audio missing / timestamp jump / ASD backlog | Retain present target, reset ASD as required, maintain frame-synced geometry |
| Output sizing or clamp infeasible | Fixed requested output, report limitation, no hidden zoom |

Create a state/ownership table in `docs/architecture.md`. Use bounded queues, explicit cancellation, atomic flags and well-defined lock ordering. Audio and ASD workers do not touch UI or render-owned GPU objects without handoff. UI updates scheduled through appropriate OBS mechanism. Avoid plugin module unload while callbacks or worker code executing. Multiple filter instances independent (no shared mutable tracking state); shared SDK library loader ref-counted, model runtime concurrency checked. Log first failure and recovery, not every frame. Test missing runtime and actual unsupported GPU rather than rely on theoretical checks.

## 13. Acceptance and regression tests

### 13.1 Pure math and state (run on every build)

Use synthetic exact coordinates, tolerance <=1e-4 normalized or <=0.01 px where appropriate. Test at 1080p, 4K, portrait, square and arbitrary nonmatching aspect ratio. Golden cases below use input/output 1920×1080, 1×, no scale/roll, target (960,540), perfect detection:

| Case | Input anchor | Expected translation | Expected result |
|---|---|---|---|
| Center | (960,540) | (0,0) | Identity |
| Right edge | (1824,540) | (-864,0) | Anchor center; right 45% transparent/black |
| Left edge | (96,540) | (864,0) | Anchor center; left 45% exposed |
| Top edge | (960,54) | (0,486) | Top 45% exposed |
| Bottom edge | (960,1026) | (0,-486) | Bottom 45% exposed |
| Near corner | (1824,54) | (-864,486) | Right/top exposed, anchor center |
| Clamp at 1× | (1824,540) | (0,0) | No border, anchor remains 1824,540 |

- Property-based test for random anchors, zoom, roll and target position: forward map A -> T in unrestricted mode, inverse roundtrip, correct border coverage. Test corners exactly and epsilon outside. Different output aspect ratio keeps geometry undistorted. Clamp solver verifies all four inverse corners lie inside source when feasible; infeasible case status and no zoom mutation.
- Scale: Scur half of Sref -> c=2; doubled -> c=0.5, within bounds; combined manual zoom multiplies correction. Capture once, no recalibration on each frame. Roll +30° -> correction -30° upright, correct orientation in screen coordinates; wrap +/-180, zero strength, disabled flags. Combined transform keeps anchor centered. Locks independently toggle without unintended translation; all disabled identity at default zoom.
- Motion: synthetic step/ramp/sinusoid at 30/60/120 fps and varying dt; hard lock residual zero for every valid measurement, adaptive jitter/response measurable, smooth converges without overshoot for static target. Invalid face and timing state tests, short occlusion vs expiry, source reset invalidates old data.
- Selection: crossing trajectories, temporary occlusion, changed largest face, manual target removed, duplicate IDs, ambiguous mapping. ASD historical output maps to current ID only, stale generation rejected, candidate confirmation/min hold/overlap/silence rules, instant/smooth transitions. Audio rational sample count over long runs, resampling/timestamp gaps and bounded queues; no drift from rounding.
- Settings serialization/migration/defaults: exactly three edge enums; transparent default, zoom exactly 1, position on, scale/roll/multi off, no auto zoom. Restore defaults and invalid numeric input. Tests verify option state does not initialize unused ASD model.

### 13.2 Windows/OBS integration

1. Load compiled DLL on supported OBS, add filter to webcam/media/capture source; show correct name and properties. Test missing SDK, missing feature, invalid adapter, older unsupported SDK, source disable/re-enable, remove/add 100 times, scene collection reload, OBS shutdown, multiple instances, Studio Mode, source in several scenes, resolution changes, upstream filters and transparent source. Confirm no leaks/crashes/deadlocks and no per-frame resource growth.
2. Use synthetic texture with fiducial face anchor/fake detector in test harness to verify exact same-frame render, no stale render cache, edge pixels and alpha (0 outside transparent; 1 outside black), alpha preserved inside. Render known frame over checkerboard/colored source and compare expected composite. At 1× input/output same dimensions with integer shifts compare pixels; verify no edge smearing. Verify non-square roll and output size API. Fake detector never shipped as production path.
3. Use real recorded consented face clip and live webcam with fast head motion in all directions, camera at 1×; near edge remains centered as long as detected, exposed alpha reveals lower layer. Test blink, talking, side profile, partial occlusion, head enters/leaves, two people cross. Test scale with speaker leaning in/out, roll left/right, and combined locks. Validate actual tracking accuracy against independent annotated anchor, not the same predicted point (which trivially maps exactly). Proposed target for well-lit frontal medium face 95th percentile anchor error <=5 px at 1080p; treat as measured tuning goal, not universal acceptance on all content. Report conditions, failure rate and static jitter separately.
4. Frame latency test: synthetic varying position + frame-coded markers, log source/render sequence and landmark generation. Confirm valid transform source key matches displayed frame key at hard defaults. Use OBS stats, output frame inspection and optional high-speed external measurement to distinguish capture latency from extra processing. No intentional queue or stale-frame reuse. Test 30/60/120 fps where camera/OBS supports. 1080p and 4K sources; OBS preview and NVENC recording/streaming under normal and heavy GPU load. Compare baseline, default, scale+roll, multi geometric, and ASD.
5. Multi-person ASD: use two or more synchronized separate microphone tracks and visible speakers, alternation, silence, overlapping speech and crossovers. Verify startup, actual temporal lag, mapping historical boxes to present IDs, no continuous position lag, manual fallback when ASD unavailable. Test shared mic only with validated diarization; otherwise explicit limitation. Verify no audible changes, no added audio delay, audio callback teardown, overload/reset. Test target switch instant and smooth; reported switch latency includes model context and confirmation.
6. SDR and HDR: test SDR opaque and transparent inputs, HDR source if supported, mixed color-space scene, color match and alpha after transform. Unsupported formats pass through with explicit status until validated. Do not claim HDR support solely because shader compiles.

### 13.3 Release gates

- Clean build and portable unit tests pass; native filter registers and runs on a real target Windows/RTX setup. No default path CPU video readbacks or deliberate frame buffer. Test evidence for exact edge behavior, alpha and frame association required.
- All requested feature modes implemented, with documented SDK restrictions. Actual ASD mode must be demonstrated with supported synchronized audio setup before claiming complete active speaker support. If missing runtime/hardware prevents this, release status is provisional and list blocker.
- Performance report with GPU, driver, OS, OBS and SDK versions, capture/output formats, scene load, sample duration, frame rate, latency percentiles, rendering lag and resource consumption. Include failures as well as passes. Tests not run must be marked NOT RUN, not PASS.
- Package/install/uninstall scripts, README with requirements and limitations, third-party notices, no secrets or restricted redistribution. No unrelated repository changes.

## 14. Implementation sequence / deliverables

| Gate | Work | Completion evidence |
|---|---|---|
| G0 | Inspect repo and pin toolchain/SDK; build official sample; license check | Dependency manifest; actual commands/errors |
| G1 | OBS skeleton, settings, pure geometry, shader with test transform | DLL registration; unit tests; alpha/1× tests |
| G2 | D3D11/CUDA interop, Maxine inference, same-frame pipeline/cache | Live tracking; timing; no readback proof |
| G3 | Persistent target, recovery, adaptive/smooth modes, scale/roll | Replay and synthetic tests; UI controls |
| G4 | Multi geometric/manual selection, ASD worker, audio mapping/history | Multi-person test and separate-mic ASD demo |
| G5 | HDR/SDR, profiling, lifecycle stress, packaging | Test matrix, benchmark, installation docs |

Deliver source files, CMake and scripts, tests, shader assets, localized properties, README, dependency/version manifest, architecture notes, benchmark report, known issues and distributable DLL/ZIP if actually built. Use commit-sized changes with meaningful messages. If Codex can run local Windows commands, build and test iteratively rather than stopping at code generation. Do not auto-download proprietary SDK without user-approved credentials/terms. Final response should enumerate files, build command, install path, tests executed and remaining blockers.

## 15. Open decisions, risks and verification checklist

User explicitly approved 1× default, unrestricted positional tracking with exposed borders, transparent default, exactly three edge modes, optional scale/rotation and multiple-person speaker selection. Design retains prior hard-lock default and optional camera-like smooth following. Other numeric defaults, source-size output, fit behavior for differing aspect ratios, calibration bounds, multi-person timers and fallback policies are proposed engineering choices. Confirm/tune based on tests; do not change approved defaults to work around engineering problems.

Unresolved: target installed OBS version and GPU not provided; pin locally. SDK distribution version/licensing and exact feature files/headers not tested. D3D11 interop sync overhead and GPU scheduling under contention unknown. Exact landmark topology, confidence scale, pose conventions and batch support need sample/header validation. Active speaker latency, timestamp offset, audio input restrictions, SDK ID association and multi-speaker performance need live tests; shared-mic diarization is an additional capability, not guaranteed by base SDK. HDR alpha path and filter chain rendering/cache behavior must be verified. Clamp + rotation/aspect mismatch may be mathematically infeasible without zoom: follow documented relaxation/fallback. No implementation or Windows runtime test has been performed in preparing this document.

## 16. Reference material (official unless noted)

Documentation checked 13 Dec 2026. `latest` documentation can change: pin versioned references when implementing. The installed SDK headers and sample implementation are authoritative for ABI details. References support capability/design choices, not proof of working plugin.

- **R1** OBS plugin template: https://github.com/obsproject/obs-plugintemplate — CMake, dependency metadata, presets and installation conventions. Quick start: https://github.com/obsproject/obs-plugintemplate/wiki/Quick-Start-Guide
- **R2** OBS source and graphics API: https://docs.obsproject.com/reference-sources ; https://docs.obsproject.com/graphics ; https://docs.obsproject.com/reference-core ; https://github.com/obsproject/obs-studio — verify filter callbacks, rendering, audio capture, color-space handling and native texture representation against pinned version.
- **R3** NVIDIA AR SDK feature usage: https://docs.nvidia.com/maxine/ar/latest/API/Architecture/using-ar-features.html — landmark/face detection and active speaker workflow.
- **R4** NVIDIA AR SDK properties: https://docs.nvidia.com/maxine/ar/latest/API/Architecture/properties.html ; https://docs.nvidia.com/maxine/ar/latest/API/Architecture/features.html — feature parameters and input/output contracts.
- **R5** NVIDIA AR structures: https://docs.nvidia.com/maxine/ar/latest/API/Reference/structures.html — audio frame and speaker output structs; use matching headers. Versioned usage reference: https://docs.nvidia.com/maxine/ar/1.1.1.0/API/Architecture/using-ar-features.html
- **R6** NVIDIA Windows AR SDK install/requirements: https://docs.nvidia.com/maxine/ar/latest/WindowsARSDK/InstalltheARSDK.html ; https://docs.nvidia.com/maxine/ar/latest/WindowsARSDK/Windows.html — SDK Core, feature install and support matrix.
- **R7** NVIDIA NvCVImage interop: https://docs.nvidia.com/maxine/nvcvimage/latest/functions.html — graphics map/unmap and transfer functions.
- **R8** NVIDIA Windows performance reference: https://docs.nvidia.com/maxine/ar/latest/WindowsARSDK/PerformanceReference.html — standalone feature metrics, not total OBS filter latency.
- **R9** Official AR SDK samples: https://github.com/NVIDIA-Maxine/AR-SDK-Samples ; older repository https://github.com/NVIDIA-Maxine/Maxine-AR-SDK — inspect release compatibility and actual sample code before coding; do not mix versions.
- **R10** Third-party reference only: https://github.com/leporel/obs-face-autoframe — existing OBS face auto-frame D3D11/NVIDIA integration; different smoothing/async goals and SDK generation. Check license before reuse; do not inherit its crop constraints or asynchronous positional tracking by default.

**Final invariant:** The detected face anchor stays at the chosen output coordinate, and the video moves around it. At default 1× zoom and transparent borders, source boundaries never prevent the lock. Optional scale, roll and speaker selection augment this behavior without compromising the default same-frame pipeline.
