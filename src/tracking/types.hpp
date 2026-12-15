#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace face_lock {

struct Vec2 {
  float x = 0.0f;
  float y = 0.0f;
};

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

struct TriangleU16 {
  uint16_t i0 = 0;
  uint16_t i1 = 0;
  uint16_t i2 = 0;
};

struct RectF {
  float x = 0.0f;
  float y = 0.0f;
  float width = 0.0f;
  float height = 0.0f;
};

// Row-major 2x2 matrix:
// [ m00  m01 ]
// [ m10  m11 ]
struct Mat2 {
  float m00 = 1.0f;
  float m01 = 0.0f;
  float m10 = 0.0f;
  float m11 = 1.0f;
};

struct Quaternion {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float w = 1.0f;
};

struct FaceMeshRenderingParams {
  float frustum_left = -1.0f;
  float frustum_right = 1.0f;
  float frustum_bottom = -1.0f;
  float frustum_top = 1.0f;
  Quaternion rotation{};
  Vec3 translation{};
  bool valid = false;
};

struct FaceMesh3D {
  std::vector<Vec3> vertices;
  std::vector<TriangleU16> triangles;
  FaceMeshRenderingParams rendering_params{};
  bool valid = false;
};

struct FrameKey {
  uint64_t epoch = 0;
  uint64_t render_tick = 0;
  uint32_t width = 0;
  uint32_t height = 0;
};

struct FaceSample {
  uint64_t id = 0;
  FrameKey frame{};
  int64_t timestamp_ns = 0;
  RectF box_px{};
  std::vector<Vec2> landmarks_px;
  std::vector<float> confidence;
  std::optional<Quaternion> pose;
  FaceMesh3D face_mesh{};
  float quality = 0.0f;
  uint32_t detected_faces = 0;
  uint32_t inference_width = 0;
  uint32_t inference_height = 0;
  int nvar_status = 0;
  bool valid = false;
};

enum class StabilizationGeometry : int {
  Rigid10 = 0,
  ExtendedRigid = 1,
  AdaptiveFullFace = 2,
  FullFaceExperimental = 3,
};

enum class LandmarkRegion : uint8_t {
  NoseBridge = 0,
  NoseBase = 1,
  EyeCorners = 2,
  Eyelids = 3,
  Eyebrows = 4,
  Mouth = 5,
  JawContour = 6,
  Count = 7,
};

struct Geometry {
  Vec2 anchor_px{};
  float size_px = 0.0f;
  float roll_rad = 0.0f;
  bool valid = false;
  float anchor_confidence = 0.0f;
  float yaw_rad = 0.0f;
  float pitch_rad = 0.0f;
  float fitting_residual = 0.0f;
  float position_confidence = 0.0f;
  float scale_confidence = 0.0f;
  float rotation_confidence = 0.0f;
  bool position_valid = false;
  bool scale_valid = false;
  bool rotation_valid = false;

  StabilizationGeometry geometry_mode = StabilizationGeometry::Rigid10;
  uint32_t detected_landmarks = 0;
  uint32_t valid_landmarks = 0;
  float effective_landmarks = 0.0f;
  uint32_t rejected_landmarks = 0;
  std::array<float, 7> region_weights{};
  std::vector<float> landmark_weights;
  double geometry_ms = 0.0;
};

struct Transform {
  Mat2 linear{};
  Vec2 translation{};
  Mat2 inv_linear{};
  Vec2 inv_offset{};
  bool valid = false;
  bool clamp_infeasible = false;
  bool scale_saturated = false;
  bool roll_saturated = false;
};

enum class EdgeHandling : int {
  Transparent = 0,
  Black = 1,
  Clamp = 2,
};

enum class TrackingMode : int {
  HardLock = 0,
  AdaptiveLock = 1,
  SmoothFollow = 2,
};

enum class TrackingAnchor : int {
  WeightedLandmarks = 0,
  NoseBridge = 1,
  EyeMidpoint = 2,
  BoundingBoxCenter = 3,
};

enum class ScaleReference : int {
  CaptureCurrent = 0,
  CustomFaceSize = 1,
};

enum class RotationReference : int {
  Upright = 0,
  CaptureCurrent = 1,
};

enum class TargetSelection : int {
  ActiveSpeaker = 0,
  Manual = 1,
  LargestFace = 2,
  ClosestToCenter = 3,
  Leftmost = 4,
  Rightmost = 5,
};

enum class LostFaceAction : int {
  ReturnToBaseline = 0,
  HoldForever = 1,
};

enum class SwitchTransition : int {
  Instant = 0,
  Smooth = 1,
};

enum class OutputResolutionPreset : int {
  Source = 0,
  P1080 = 1,
  P1440 = 2,
  P2160 = 3,
  Vertical1080 = 4,
  Custom = 5,
};

enum class TrackingState : int {
  Uninitialized = 0,
  Acquiring = 1,
  Tracking = 2,
  Holding = 3,
  Returning = 4,
  Unavailable = 5,
  Error = 6,
};

enum class DiagnosticMode : int {
  FullStabilization = 0,
  NativePassthrough = 1,
  CapturedTexturePassthrough = 2,
  DownscaledInputPreview = 3,
  ForcedTranslation200Px = 4,
  LandmarkOverlay = 5,
  AnchorOverlay = 6,
  BeautyMaskPreview = 7,
  FaceMeshOverlay = 8,
};

enum class SmoothingAlgorithm : int {
  None = 0,
  LowPass = 1,
  OneEuro = 2,
  FixedDiagnostic01Hz = 3,
};

enum class StabilizationPreset : int {
  HardLock = 0,
  ResponsiveLock = 1,
  BalancedLock = 2,
  StableLock = 3,
  SmoothFollow = 4,
  Custom = 5,
};

enum class ReshapingPreset : int {
  Neutral = 0,
  Natural = 1,
  Subtle = 2,
  Enhanced = 3,
  Cartoon = 4,
  Custom = 5,
};

enum class BeautyPreset : int {
  Neutral = 0,
  Natural = 1,
  Studio = 2,
  Glamour = 3,
  SoftFocus = 4,
  Custom = 5,
};

enum class BeautyQuality : int {
  Performance = 0,
  Balanced = 1,
  High = 2,
};

enum class GeometryBackend : int {
  GpuCompute = 0,
  CpuCompatibility = 1,
};

enum class FacialMaskBackend : int {
  GpuAtlas = 0,
  AnalyticalGpu = 1,
};

enum class DeformationBackend : int {
  Auto = 0,
  AnalyticalGpu = 1,
  GpuDisplacementMap = 2,
};

enum class BeautyFilterAlgorithm : int {
  OriginalBilateral = 0,
  EnhancedBilateral = 1,
  GuidedFilter = 2,
  FastGuidedFilter = 3,
};

} // namespace face_lock
