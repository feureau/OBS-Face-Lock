#include "tracking/landmark-anchor.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numbers>

namespace face_lock {
namespace {

struct Vec3 {
  float x, y, z;
};

// 10-point canonical rigid eye + nose 3D template normalized by outer-eye width = 1.0.
// Coordinates in OpenGL local head space: +X viewer-right, +Y up, +Z toward camera.
constexpr std::array<Vec3, 10> kCanonicalRigid3D = {{
    {-0.50f,  0.00f, -0.18f}, // 36: R eye outer
    {-0.20f,  0.00f, -0.12f}, // 39: R eye inner
    { 0.20f,  0.00f, -0.12f}, // 42: L eye inner
    { 0.50f,  0.00f, -0.18f}, // 45: L eye outer
    { 0.00f,  0.00f, -0.05f}, // 27: Nose bridge top
    { 0.00f, -0.13f,  0.04f}, // 28: Nose bridge upper-mid
    { 0.00f, -0.26f,  0.14f}, // 29: Nose bridge lower-mid
    { 0.00f, -0.37f,  0.25f}, // 30: Nose tip
    {-0.14f, -0.42f,  0.05f}, // 31: R nostril
    { 0.14f, -0.42f,  0.05f}, // 35: L nostril
}};

constexpr std::array<size_t, 10> kRigidIndices68 = {
    36, 39, 42, 45, 27, 28, 29, 30, 31, 35};
constexpr std::array<size_t, 10> kRigidIndices126 = {
    64, 68, 81, 85, 51, 52, 53, 54, 57, 61};

// Official NVIDIA 68-point -> 126-point index correspondence from
// third_party/maxine/samples/utils/FeatureVertexName.cpp
constexpr std::array<size_t, 68> kMappedIndex126 = {
    // 0..16: Jaw & facial contour
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
    // 17..21: Right eyebrow
    33, 34, 35, 36, 37,
    // 22..26: Left eyebrow
    42, 43, 44, 45, 46,
    // 27..35: Nose bridge & base
    51, 52, 53, 54, 57, 58, 59, 60, 61,
    // 36..41: Right eye
    64, 65, 67, 68, 69, 71,
    // 42..47: Left eye
    81, 82, 84, 85, 86, 88,
    // 48..59: Outer mouth
    98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109,
    // 60..67: Inner mouth
    110, 111, 112, 113, 114, 115, 116, 117,
};

// Clean-room canonical 68-point 3D facial reference normalized by outer-eye width = 1.0.
// Core 10 landmarks match kCanonicalRigid3D identically for consistent scale/anchor calibration.
constexpr std::array<Vec3, 68> kCanonicalFace3D = {{
    // 0..16: Jaw & facial contour
    {-0.76f, -0.02f, -0.64f}, // 0
    {-0.74f, -0.22f, -0.60f}, // 1
    {-0.71f, -0.42f, -0.54f}, // 2
    {-0.65f, -0.62f, -0.46f}, // 3
    {-0.55f, -0.82f, -0.35f}, // 4
    {-0.42f, -0.99f, -0.24f}, // 5
    {-0.27f, -1.12f, -0.14f}, // 6
    {-0.13f, -1.21f, -0.06f}, // 7
    { 0.00f, -1.25f, -0.03f}, // 8: chin bottom
    { 0.13f, -1.21f, -0.06f}, // 9
    { 0.27f, -1.12f, -0.14f}, // 10
    { 0.42f, -0.99f, -0.24f}, // 11
    { 0.55f, -0.82f, -0.35f}, // 12
    { 0.65f, -0.62f, -0.46f}, // 13
    { 0.71f, -0.42f, -0.54f}, // 14
    { 0.74f, -0.22f, -0.60f}, // 15
    { 0.76f, -0.02f, -0.64f}, // 16
    // 17..21: Right eyebrow
    {-0.58f,  0.14f, -0.16f}, // 17
    {-0.47f,  0.20f, -0.10f}, // 18
    {-0.35f,  0.22f, -0.06f}, // 19
    {-0.22f,  0.20f, -0.04f}, // 20
    {-0.11f,  0.16f, -0.04f}, // 21
    // 22..26: Left eyebrow
    { 0.11f,  0.16f, -0.04f}, // 22
    { 0.22f,  0.20f, -0.04f}, // 23
    { 0.35f,  0.22f, -0.06f}, // 24
    { 0.47f,  0.20f, -0.10f}, // 25
    { 0.58f,  0.14f, -0.16f}, // 26
    // 27..35: Nose
    { 0.00f,  0.00f, -0.05f}, // 27
    { 0.00f, -0.13f,  0.04f}, // 28
    { 0.00f, -0.26f,  0.14f}, // 29
    { 0.00f, -0.37f,  0.25f}, // 30
    {-0.14f, -0.42f,  0.05f}, // 31
    {-0.07f, -0.44f,  0.09f}, // 32: nose-lip junction R
    { 0.00f, -0.45f,  0.11f}, // 33: subnasale
    { 0.07f, -0.44f,  0.09f}, // 34: nose-lip junction L
    { 0.14f, -0.42f,  0.05f}, // 35
    // 36..41: Right eye
    {-0.50f,  0.00f, -0.18f}, // 36: R eye outer
    {-0.40f,  0.05f, -0.13f}, // 37: R upper lid outer
    {-0.29f,  0.05f, -0.12f}, // 38: R upper lid inner
    {-0.20f,  0.00f, -0.12f}, // 39: R eye inner
    {-0.29f, -0.04f, -0.13f}, // 40: R lower lid inner
    {-0.40f, -0.04f, -0.14f}, // 41: R lower lid outer
    // 42..47: Left eye
    { 0.20f,  0.00f, -0.12f}, // 42: L eye inner
    { 0.29f,  0.05f, -0.12f}, // 43: L upper lid inner
    { 0.40f,  0.05f, -0.13f}, // 44: L upper lid outer
    { 0.50f,  0.00f, -0.18f}, // 45: L eye outer
    { 0.40f, -0.04f, -0.14f}, // 46: L lower lid outer
    { 0.29f, -0.04f, -0.13f}, // 47: L lower lid inner
    // 48..59: Outer mouth
    {-0.27f, -0.71f, -0.02f}, // 48
    {-0.16f, -0.66f,  0.05f}, // 49
    {-0.06f, -0.64f,  0.08f}, // 50
    { 0.00f, -0.65f,  0.09f}, // 51
    { 0.06f, -0.64f,  0.08f}, // 52
    { 0.16f, -0.66f,  0.05f}, // 53
    { 0.27f, -0.71f, -0.02f}, // 54
    { 0.17f, -0.79f,  0.02f}, // 55
    { 0.07f, -0.82f,  0.05f}, // 56
    { 0.00f, -0.83f,  0.06f}, // 57
    {-0.07f, -0.82f,  0.05f}, // 58
    {-0.17f, -0.79f,  0.02f}, // 59
    // 60..67: Inner mouth
    {-0.22f, -0.71f,  0.00f}, // 60
    {-0.08f, -0.69f,  0.07f}, // 61
    { 0.00f, -0.69f,  0.08f}, // 62
    { 0.08f, -0.69f,  0.07f}, // 63
    { 0.22f, -0.71f,  0.00f}, // 64
    { 0.08f, -0.75f,  0.05f}, // 65
    { 0.00f, -0.75f,  0.06f}, // 66
    {-0.08f, -0.75f,  0.05f}, // 67
}};

// 17-point Extended Rigid subset: 10 core + subnasale (32,33,34) + lower lids (40,41,46,47)
constexpr std::array<size_t, 17> kExtendedRigid68 = {
    36, 39, 42, 45, 27, 28, 29, 30, 31, 35, 32, 33, 34, 40, 41, 46, 47};

constexpr LandmarkRegion region_of_68(size_t i) {
  if (i >= 27 && i <= 30) return LandmarkRegion::NoseBridge;
  if (i >= 31 && i <= 35) return LandmarkRegion::NoseBase;
  if (i == 36 || i == 39 || i == 42 || i == 45) return LandmarkRegion::EyeCorners;
  if ((i >= 37 && i <= 41) || (i >= 43 && i <= 47)) return LandmarkRegion::Eyelids;
  if (i >= 17 && i <= 26) return LandmarkRegion::Eyebrows;
  if (i >= 48 && i <= 67) return LandmarkRegion::Mouth;
  return LandmarkRegion::JawContour;
}

constexpr float anatomical_weight_68(size_t i) {
  switch (region_of_68(i)) {
    case LandmarkRegion::NoseBridge: return 1.00f;
    case LandmarkRegion::EyeCorners: return 1.00f;
    case LandmarkRegion::NoseBase:   return (i == 33) ? 0.80f : 0.75f;
    case LandmarkRegion::Eyelids:
      // Lower eyelids are much more rigid during blinking/expression than upper lids
      return (i == 40 || i == 41 || i == 46 || i == 47) ? 0.55f : 0.18f;
    case LandmarkRegion::Eyebrows:   return 0.16f;
    case LandmarkRegion::Mouth:      return 0.10f;
    case LandmarkRegion::JawContour:
      // Upper-cheek contour near ears is more stable than chin/lower jaw during speech
      return (i <= 2 || i >= 14) ? 0.24f : 0.08f;
    case LandmarkRegion::Count:      return 0.0f;
  }
  return 0.0f;
}

// Region-normalized weight budgets so dense regions (20 mouth, 17 jaw) cannot drown rigid core.
constexpr std::array<float, 7> kRegionBudget = {
    0.28f, // NoseBridge (4 pts)
    0.18f, // NoseBase   (5 pts)
    0.28f, // EyeCorners (4 pts)
    0.11f, // Eyelids    (8 pts)
    0.06f, // Eyebrows   (10 pts)
    0.04f, // Mouth      (20 pts)
    0.05f, // JawContour (17 pts)
};

uint32_t round_even_min(float v, uint32_t min_val) {
  const uint32_t r = static_cast<uint32_t>(std::lround(v));
  const uint32_t even = (r + 1u) & ~1u;
  return std::max(even, min_val);
}

bool is_finite_pt(Vec2 p) {
  return std::isfinite(p.x) && std::isfinite(p.y);
}

Vec2 project_canonical_screen(const std::array<float, 9>& R, Vec3 p) {
  const float rx = R[0] * p.x + R[3] * p.y + R[6] * p.z;
  const float ry = R[1] * p.x + R[4] * p.y + R[7] * p.z;
  // OpenGL +Y is up; screen +Y is down.
  return {rx, -ry};
}

Vec3 canonical_anchor_3d(TrackingAnchor mode) {
  // Mean of {36, 39, 42, 45}
  constexpr Vec3 kEyeMid{0.0f, 0.0f, -0.15f};
  // Mean of {27, 28, 29, 30}
  constexpr Vec3 kNoseBridge{0.0f, -0.19f, 0.095f};
  switch (mode) {
    case TrackingAnchor::NoseBridge:
      return kNoseBridge;
    case TrackingAnchor::EyeMidpoint:
      return kEyeMid;
    case TrackingAnchor::WeightedLandmarks:
    default:
      return {0.6f * kEyeMid.x + 0.4f * kNoseBridge.x,
              0.6f * kEyeMid.y + 0.4f * kNoseBridge.y,
              0.6f * kEyeMid.z + 0.4f * kNoseBridge.z};
  }
}

float compute_pose_visibility(float ref_x, float yaw_rad, float abs_yaw_deg,
                              float abs_pitch_deg, LandmarkRegion region) {
  float vis = 1.0f;
  if (abs_yaw_deg > 25.0f) {
    const bool is_right_side = (ref_x < -0.05f);
    const bool is_left_side = (ref_x > 0.05f);
    // Positive yaw turns nose toward viewer-right (+X), occluding subject's left side (+X)
    const bool occluded_side =
        (yaw_rad > 0.0f && is_left_side) || (yaw_rad < 0.0f && is_right_side);
    if (occluded_side) {
      const float t = std::clamp((abs_yaw_deg - 25.0f) / 35.0f, 0.0f, 1.0f);
      vis *= (1.0f - 0.85f * t);
    }
  }
  if (region == LandmarkRegion::JawContour) {
    const float yaw_atten = 1.0f - 0.70f * std::clamp((abs_yaw_deg - 15.0f) / 35.0f, 0.0f, 1.0f);
    const float pitch_atten = 1.0f - 0.60f * std::clamp((abs_pitch_deg - 10.0f) / 30.0f, 0.0f, 1.0f);
    vis *= std::min(yaw_atten, pitch_atten);
  }
  return vis;
}

template <size_t N>
bool run_irls_fit(const std::array<Vec2, N>& obs,
                  const std::array<Vec2, N>& proj,
                  const std::array<float, N>& base_w,
                  int iterations,
                  float huber_scale_frac,
                  float huber_min_px,
                  float& out_scale,
                  Vec2& out_t,
                  float& out_norm_residual,
                  std::array<float, N>& out_final_w) {
  std::array<float, N> w = base_w;
  out_final_w = base_w;
  bool fit_ok = false;

  // Initialize from current weights; if seed_scale > 0 we still converge cleanly in 3-4 steps.
  for (int iter = 0; iter < iterations; ++iter) {
    double w_sum = 0.0;
    double obs_mx = 0.0, obs_my = 0.0;
    double proj_mx = 0.0, proj_my = 0.0;
    for (size_t i = 0; i < N; ++i) {
      if (w[i] <= 0.0f) continue;
      const double wi = static_cast<double>(w[i]);
      w_sum += wi;
      obs_mx += wi * obs[i].x;
      obs_my += wi * obs[i].y;
      proj_mx += wi * proj[i].x;
      proj_my += wi * proj[i].y;
    }
    if (w_sum <= 1e-6) break;
    obs_mx /= w_sum;
    obs_my /= w_sum;
    proj_mx /= w_sum;
    proj_my /= w_sum;

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < N; ++i) {
      if (w[i] <= 0.0f) continue;
      const double ox = obs[i].x - obs_mx;
      const double oy = obs[i].y - obs_my;
      const double qx = proj[i].x - proj_mx;
      const double qy = proj[i].y - proj_my;
      num += static_cast<double>(w[i]) * (ox * qx + oy * qy);
      den += static_cast<double>(w[i]) * (qx * qx + qy * qy);
    }
    if (den <= 1e-5 || num <= 1e-3) break;

    out_scale = static_cast<float>(num / den);
    out_t = {static_cast<float>(obs_mx - out_scale * proj_mx),
             static_cast<float>(obs_my - out_scale * proj_my)};
    fit_ok = true;

    const float huber_delta = std::max(huber_scale_frac * out_scale, huber_min_px);
    double res_sq = 0.0;
    double res_w_sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
      if (base_w[i] <= 0.0f) {
        w[i] = 0.0f;
        continue;
      }
      const float ex = obs[i].x - (out_scale * proj[i].x + out_t.x);
      const float ey = obs[i].y - (out_scale * proj[i].y + out_t.y);
      const float err = std::hypot(ex, ey);
      res_sq += static_cast<double>(base_w[i]) * err * err;
      res_w_sum += static_cast<double>(base_w[i]);
      const float huber = (err <= huber_delta) ? 1.0f : (huber_delta / err);
      w[i] = base_w[i] * huber;
    }
    out_norm_residual = (res_w_sum > 1e-6)
                            ? (static_cast<float>(std::sqrt(res_sq / res_w_sum)) /
                               std::max(out_scale, 1.0f))
                            : 1.0f;
  }
  out_final_w = w;
  return fit_ok;
}

void populate_weight_diagnostics(const std::array<float, 68>& w68,
                                 const std::array<bool, 68>& present68,
                                 bool has_126,
                                 bool compute_landmark_weights,
                                 Geometry& out) {
  if (compute_landmark_weights) {
    out.landmark_weights.assign(out.detected_landmarks, 0.0f);
  }
  double w_sum = 0.0;
  double w_sq_sum = 0.0;
  float max_w = 0.0f;
  uint32_t valid_cnt = 0;
  uint32_t rej_cnt = 0;
  out.region_weights.fill(0.0f);

  for (size_t i = 0; i < 68; ++i) {
    if (!present68[i]) {
      ++rej_cnt;
      continue;
    }
    const float wi = std::max(0.0f, w68[i]);
    if (wi > 1e-4f) {
      ++valid_cnt;
      w_sum += static_cast<double>(wi);
      w_sq_sum += static_cast<double>(wi) * wi;
      max_w = std::max(max_w, wi);
      out.region_weights[static_cast<size_t>(region_of_68(i))] += wi;
    } else {
      ++rej_cnt;
    }
  }

  out.valid_landmarks = valid_cnt;
  out.rejected_landmarks = rej_cnt;
  out.effective_landmarks =
      (w_sq_sum > 1e-12) ? static_cast<float>((w_sum * w_sum) / w_sq_sum) : 0.0f;

  if (w_sum > 1e-9) {
    for (float& rw : out.region_weights) {
      rw = static_cast<float>(rw / w_sum);
    }
  }
  if (compute_landmark_weights && max_w > 1e-9f) {
    for (size_t i = 0; i < 68; ++i) {
      const size_t dst = has_126 ? kMappedIndex126[i] : i;
      if (dst < out.landmark_weights.size()) {
        out.landmark_weights[dst] = std::clamp(w68[i] / max_w, 0.0f, 1.0f);
      }
    }
  }
}

} // namespace

PoseAngles extract_pose_angles(const Quaternion& q) {
  PoseAngles out{};
  if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w)) {
    return out;
  }
  const float norm_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  if (norm_sq < 1e-6f) {
    return out;
  }
  const float inv_norm = 1.0f / std::sqrt(norm_sq);
  const float x = q.x * inv_norm;
  const float y = q.y * inv_norm;
  const float z = q.z * inv_norm;
  const float w = q.w * inv_norm;

  // Column-major 3x3 rotation matrix matching NVIDIA RenderingUtils.cpp
  const float xx = x * x, yy = y * y, zz = z * z;
  const float xy = x * y, zw = z * w, yz = y * z, xw = x * w, xz = x * z, yw = y * w;

  auto& M = out.rot_col_major;
  M[0] = 1.0f - 2.0f * (yy + zz);
  M[1] = 2.0f * (xy + zw);
  M[2] = 2.0f * (xz - yw);
  M[3] = 2.0f * (xy - zw);
  M[4] = 1.0f - 2.0f * (xx + zz);
  M[5] = 2.0f * (yz + xw);
  M[6] = 2.0f * (xz + yw);
  M[7] = 2.0f * (yz - xw);
  M[8] = 1.0f - 2.0f * (xx + yy);

  out.yaw_rad = std::atan2(M[6], M[8]);
  out.pitch_rad = std::asin(std::clamp(-M[7], -1.0f, 1.0f));
  out.roll_rad = std::atan2(-M[1], M[0]);
  out.valid = std::isfinite(out.yaw_rad) && std::isfinite(out.pitch_rad) &&
              std::isfinite(out.roll_rad);
  return out;
}

std::pair<uint32_t, uint32_t> compute_inference_dimensions(uint32_t src_w,
                                                           uint32_t src_h,
                                                           int target_long_edge) {
  if (src_w == 0 || src_h == 0) {
    return {640u, 360u};
  }
  const uint32_t long_edge = std::max(src_w, src_h);
  if (target_long_edge <= 0 || long_edge <= static_cast<uint32_t>(target_long_edge)) {
    return {round_even_min(static_cast<float>(src_w), 64u),
            round_even_min(static_cast<float>(src_h), 64u)};
  }

  const float scale = static_cast<float>(target_long_edge) / static_cast<float>(long_edge);
  const uint32_t det_w = round_even_min(static_cast<float>(src_w) * scale, 64u);
  const uint32_t det_h = round_even_min(static_cast<float>(src_h) * scale, 64u);
  return {det_w, det_h};
}

Geometry extract_face_geometry(const FaceSample& sample,
                               TrackingAnchor anchor_mode,
                               float min_avg_confidence,
                               StabilizationGeometry geometry_mode,
                               bool compute_landmark_weights) {
  const auto t0 = std::chrono::steady_clock::now();
  Geometry out{};
  out.geometry_mode = geometry_mode;
  if (!sample.valid) {
    return out;
  }

  const size_t n = sample.landmarks_px.size();
  out.detected_landmarks = static_cast<uint32_t>(n);
  const bool has_68 = (n == 68);
  const bool has_126 = (n == 126);

  float overall_conf = sample.quality;
  if (!sample.confidence.empty()) {
    double conf_sum = 0.0;
    size_t valid_conf = 0;
    for (float c : sample.confidence) {
      if (std::isfinite(c)) {
        conf_sum += static_cast<double>(c);
        ++valid_conf;
      }
    }
    if (valid_conf == 0) {
      return out;
    }
    overall_conf = static_cast<float>(conf_sum / static_cast<double>(valid_conf));
    if (overall_conf < min_avg_confidence) {
      return out;
    }
  } else if (overall_conf < min_avg_confidence) {
    return out;
  }

  PoseAngles pose{};
  if (sample.pose.has_value()) {
    pose = extract_pose_angles(*sample.pose);
  }
  if (!pose.valid) {
    pose.rot_col_major = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  }
  out.yaw_rad = pose.yaw_rad;
  out.pitch_rad = pose.pitch_rad;

  const bool valid_box = std::isfinite(sample.box_px.x) && std::isfinite(sample.box_px.y) &&
                         std::isfinite(sample.box_px.width) && std::isfinite(sample.box_px.height) &&
                         sample.box_px.width > 1.0f && sample.box_px.height > 1.0f;

  if (anchor_mode == TrackingAnchor::BoundingBoxCenter || (!has_68 && !has_126)) {
    if (!valid_box) {
      return out;
    }
    out.anchor_px = {sample.box_px.x + 0.5f * sample.box_px.width,
                     sample.box_px.y + 0.5f * sample.box_px.height};
    out.size_px = sample.box_px.height;
    out.roll_rad = pose.valid ? pose.roll_rad : 0.0f;
    out.anchor_confidence = overall_conf;
    out.position_confidence = overall_conf;
    out.scale_confidence = overall_conf * 0.5f;
    out.rotation_confidence = pose.valid ? overall_conf : 0.0f;
    out.position_valid = true;
    out.scale_valid = true;
    out.rotation_valid = pose.valid;
    out.valid = true;
    out.geometry_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
  }

  const auto& rigid_idx = has_68 ? kRigidIndices68 : kRigidIndices126;

  // Compute confidence-weighted eye midpoint and nose bridge for position anchor & fallback
  auto weighted_mean = [&](const std::array<size_t, 4>& idxs, float& out_conf) -> std::pair<Vec2, bool> {
    float wsum = 0.0f;
    Vec2 psum{};
    int count = 0;
    for (size_t idx : idxs) {
      if (idx >= n || !is_finite_pt(sample.landmarks_px[idx])) {
        return {{}, false};
      }
      float c = 1.0f;
      if (idx < sample.confidence.size() && std::isfinite(sample.confidence[idx])) {
        c = std::clamp(sample.confidence[idx], 0.05f, 1.0f);
      }
      psum.x += sample.landmarks_px[idx].x * c;
      psum.y += sample.landmarks_px[idx].y * c;
      wsum += c;
      ++count;
    }
    if (wsum <= 1e-6f || count == 0) return {{}, false};
    out_conf = wsum / static_cast<float>(count);
    return {{psum.x / wsum, psum.y / wsum}, true};
  };

  float eye_conf = 0.0f, nose_conf = 0.0f;
  const auto [eye_mid, eye_ok] =
      weighted_mean({rigid_idx[0], rigid_idx[1], rigid_idx[2], rigid_idx[3]}, eye_conf);
  const auto [nose_bridge, nose_ok] =
      weighted_mean({rigid_idx[4], rigid_idx[5], rigid_idx[6], rigid_idx[7]}, nose_conf);
  if (!eye_ok || !nose_ok) {
    return out;
  }

  Vec2 core_anchor_px{};
  switch (anchor_mode) {
    case TrackingAnchor::NoseBridge:
      core_anchor_px = nose_bridge;
      break;
    case TrackingAnchor::EyeMidpoint:
      core_anchor_px = eye_mid;
      break;
    case TrackingAnchor::WeightedLandmarks:
    default:
      core_anchor_px = {0.6f * eye_mid.x + 0.4f * nose_bridge.x,
                        0.6f * eye_mid.y + 0.4f * nose_bridge.y};
      break;
  }
  out.anchor_px = core_anchor_px;
  out.anchor_confidence = 0.6f * eye_conf + 0.4f * nose_conf;
  out.position_confidence = out.anchor_confidence;
  out.position_valid = std::isfinite(out.anchor_px.x) && std::isfinite(out.anchor_px.y);

  constexpr float kDegToRad = std::numbers::pi_v<float> / 180.0f;
  const float abs_yaw_deg = std::abs(pose.yaw_rad) / kDegToRad;
  const float abs_pitch_deg = std::abs(pose.pitch_rad) / kDegToRad;

  float fitted_scale = 0.0f;
  Vec2 t_fit{};
  float norm_residual = 1.0f;
  bool fit_ok = false;
  int reliable_count = 0;

  std::array<float, 68> diag_w68{};
  std::array<bool, 68> present68{};

  if (geometry_mode == StabilizationGeometry::Rigid10) {
    std::array<Vec2, 10> obs{};
    std::array<Vec2, 10> proj{};
    std::array<float, 10> base_w{};
    std::array<float, 10> final_w{};

    for (size_t i = 0; i < 10; ++i) {
      const size_t idx = rigid_idx[i];
      if (idx >= n || !is_finite_pt(sample.landmarks_px[idx])) {
        base_w[i] = 0.0f;
        continue;
      }
      present68[kRigidIndices68[i]] = true;
      obs[i] = sample.landmarks_px[idx];
      proj[i] = project_canonical_screen(pose.rot_col_major, kCanonicalRigid3D[i]);

      float c = 1.0f;
      if (idx < sample.confidence.size() && std::isfinite(sample.confidence[idx])) {
        c = std::clamp(sample.confidence[idx], 0.0f, 1.0f);
      }
      float vis_w = 1.0f;
      if (abs_yaw_deg > 30.0f) {
        const bool is_right_side = (kCanonicalRigid3D[i].x < -0.05f);
        const bool is_left_side = (kCanonicalRigid3D[i].x > 0.05f);
        const bool occluded_side =
            (pose.yaw_rad > 0.0f && is_left_side) || (pose.yaw_rad < 0.0f && is_right_side);
        if (occluded_side) {
          const float t = std::clamp((abs_yaw_deg - 30.0f) / 35.0f, 0.0f, 1.0f);
          vis_w = 1.0f - 0.8f * t;
        }
      }
      base_w[i] = (c >= 0.05f) ? (c * vis_w) : 0.0f;
      if (base_w[i] > 0.1f) {
        ++reliable_count;
      }
    }

    if (reliable_count >= 6) {
      fit_ok = run_irls_fit(obs, proj, base_w, 3, 0.06f, 2.0f, fitted_scale, t_fit, norm_residual, final_w);
    }
    for (size_t i = 0; i < 10; ++i) {
      diag_w68[kRigidIndices68[i]] = final_w[i];
    }
  } else {
    // ExtendedRigid (17), AdaptiveFullFace (68), FullFaceExperimental (68)
    std::array<Vec2, 68> obs{};
    std::array<Vec2, 68> proj{};
    std::array<float, 68> base_w{};
    std::array<float, 68> final_w{};
    std::array<bool, 68> in_subset{};

    if (geometry_mode == StabilizationGeometry::ExtendedRigid) {
      for (size_t idx68 : kExtendedRigid68) {
        in_subset[idx68] = true;
      }
    } else {
      in_subset.fill(true);
    }

    // Dynamic expression cues for AdaptiveFullFace
    float mouth_expr_w = 1.0f;
    float brow_lid_expr_w = 1.0f;
    if (geometry_mode == StabilizationGeometry::AdaptiveFullFace) {
      const auto pt_at = [&](size_t idx68) -> Vec2 {
        const size_t idx = has_126 ? kMappedIndex126[idx68] : idx68;
        return (idx < n) ? sample.landmarks_px[idx] : Vec2{};
      };
      const float r_eye_w = std::hypot(pt_at(39).x - pt_at(36).x, pt_at(39).y - pt_at(36).y);
      const float l_eye_w = std::hypot(pt_at(45).x - pt_at(42).x, pt_at(45).y - pt_at(42).y);
      const float eye_w_avg = std::max(0.5f * (r_eye_w + l_eye_w), 2.0f);

      const float r_open = std::hypot(pt_at(41).x - pt_at(37).x, pt_at(41).y - pt_at(37).y) / eye_w_avg;
      const float l_open = std::hypot(pt_at(47).x - pt_at(43).x, pt_at(47).y - pt_at(43).y) / eye_w_avg;
      const float ear = 0.5f * (r_open + l_open);
      // Nominal open EAR ~ 0.30; blinking drops < 0.20
      const float blink_severity = std::clamp((0.24f - ear) / 0.12f, 0.0f, 1.0f);
      brow_lid_expr_w = 1.0f - 0.80f * blink_severity;

      const float mouth_w = std::hypot(pt_at(54).x - pt_at(48).x, pt_at(54).y - pt_at(48).y);
      const float mouth_h = std::hypot(pt_at(66).x - pt_at(62).x, pt_at(66).y - pt_at(62).y);
      const float mar = mouth_h / std::max(mouth_w, 2.0f);
      // Nominal closed MAR ~ 0.05..0.10; speech/yawn rises > 0.16
      const float speech_severity = std::clamp((mar - 0.12f) / 0.20f, 0.0f, 1.0f);
      mouth_expr_w = 1.0f - 0.85f * speech_severity;
    }

    std::array<uint32_t, 7> region_counts{};
    std::array<float, 68> pre_w{};

    for (size_t i = 0; i < 68; ++i) {
      if (!in_subset[i]) continue;
      const size_t idx = has_126 ? kMappedIndex126[i] : i;
      if (idx >= n || !is_finite_pt(sample.landmarks_px[idx])) continue;
      present68[i] = true;
      obs[i] = sample.landmarks_px[idx];
      proj[i] = project_canonical_screen(pose.rot_col_major, kCanonicalFace3D[i]);

      float c = 1.0f;
      if (idx < sample.confidence.size() && std::isfinite(sample.confidence[idx])) {
        c = std::clamp(sample.confidence[idx], 0.0f, 1.0f);
      }
      if (c < 0.05f) continue;

      const LandmarkRegion reg = region_of_68(i);
      float anat_w = 1.0f;
      float vis_w = 1.0f;
      float expr_w = 1.0f;

      if (geometry_mode == StabilizationGeometry::ExtendedRigid) {
        anat_w = anatomical_weight_68(i);
        vis_w = compute_pose_visibility(kCanonicalFace3D[i].x, pose.yaw_rad, abs_yaw_deg, abs_pitch_deg, reg);
      } else if (geometry_mode == StabilizationGeometry::AdaptiveFullFace) {
        anat_w = anatomical_weight_68(i);
        vis_w = compute_pose_visibility(kCanonicalFace3D[i].x, pose.yaw_rad, abs_yaw_deg, abs_pitch_deg, reg);
        if (reg == LandmarkRegion::Mouth) {
          expr_w = mouth_expr_w;
        } else if (reg == LandmarkRegion::JawContour && i >= 4 && i <= 12) {
          expr_w = 0.5f + 0.5f * mouth_expr_w;
        } else if (reg == LandmarkRegion::Eyelids || reg == LandmarkRegion::Eyebrows) {
          expr_w = brow_lid_expr_w;
        }
      } else {
        // FullFaceExperimental: equal anatomical base weight, basic confidence + far-side visibility
        anat_w = 1.0f;
        vis_w = compute_pose_visibility(kCanonicalFace3D[i].x, pose.yaw_rad, abs_yaw_deg, abs_pitch_deg, LandmarkRegion::NoseBase);
      }

      const float w_raw = anat_w * c * vis_w * expr_w;
      if (w_raw > 0.005f) {
        pre_w[i] = w_raw;
        ++region_counts[static_cast<size_t>(reg)];
      }
    }

    for (size_t i = 0; i < 68; ++i) {
      if (pre_w[i] <= 0.0f) continue;
      if (geometry_mode == StabilizationGeometry::AdaptiveFullFace) {
        const size_t r = static_cast<size_t>(region_of_68(i));
        const uint32_t rc = std::max(region_counts[r], 1u);
        base_w[i] = pre_w[i] * (kRegionBudget[r] / static_cast<float>(rc));
      } else {
        base_w[i] = pre_w[i];
      }
      if (base_w[i] > 0.001f) {
        ++reliable_count;
      }
    }

    if (reliable_count >= 6) {
      fit_ok = run_irls_fit(obs, proj, base_w, 4, 0.05f, 1.5f, fitted_scale, t_fit, norm_residual, final_w);
    }
    diag_w68 = final_w;

    if (fit_ok && std::isfinite(fitted_scale) && fitted_scale > 2.0f) {
      const Vec2 p_anc = project_canonical_screen(pose.rot_col_major, canonical_anchor_3d(anchor_mode));
      const Vec2 fitted_anchor{fitted_scale * p_anc.x + t_fit.x,
                               fitted_scale * p_anc.y + t_fit.y};
      if (is_finite_pt(fitted_anchor)) {
        out.anchor_px = fitted_anchor;
      }
    }
  }

  populate_weight_diagnostics(diag_w68, present68, has_126, compute_landmark_weights, out);

  // Fallback raw outer-eye distance only if pose-aware fit failed completely
  const Vec2 r_outer = sample.landmarks_px[rigid_idx[0]];
  const Vec2 l_outer = sample.landmarks_px[rigid_idx[3]];
  const float outer_dist = std::hypot(l_outer.x - r_outer.x, l_outer.y - r_outer.y);

  const int min_reliable = (geometry_mode == StabilizationGeometry::ExtendedRigid) ? 8 : 6;
  if (fit_ok && std::isfinite(fitted_scale) && fitted_scale > 2.0f) {
    out.size_px = fitted_scale * 2.1f;
    out.fitting_residual = norm_residual;
    out.scale_confidence = out.anchor_confidence * std::clamp(1.0f - norm_residual * 2.5f, 0.0f, 1.0f);
    out.scale_valid = (abs_yaw_deg <= 65.0f) && (abs_pitch_deg <= 45.0f) &&
                      (norm_residual <= 0.25f) && (reliable_count >= min_reliable);
  } else if (outer_dist > 2.0f) {
    out.size_px = outer_dist * 2.1f;
    out.fitting_residual = 1.0f;
    out.scale_confidence = out.anchor_confidence * 0.5f;
    out.scale_valid = (abs_yaw_deg <= 30.0f) && (abs_pitch_deg <= 30.0f);
  } else if (valid_box) {
    out.size_px = sample.box_px.height;
    out.fitting_residual = 1.0f;
    out.scale_confidence = 0.2f;
    out.scale_valid = false;
  }

  // Roll estimation: prefer validated quaternion screen-space roll (immune to yaw foreshortening)
  if (pose.valid) {
    out.roll_rad = pose.roll_rad;
    out.rotation_confidence = out.anchor_confidence;
    out.rotation_valid = std::isfinite(out.roll_rad) && (abs_yaw_deg <= 75.0f);
  } else {
    const Vec2 r_eye_c{0.5f * (sample.landmarks_px[rigid_idx[0]].x + sample.landmarks_px[rigid_idx[1]].x),
                       0.5f * (sample.landmarks_px[rigid_idx[0]].y + sample.landmarks_px[rigid_idx[1]].y)};
    const Vec2 l_eye_c{0.5f * (sample.landmarks_px[rigid_idx[2]].x + sample.landmarks_px[rigid_idx[3]].x),
                       0.5f * (sample.landmarks_px[rigid_idx[2]].y + sample.landmarks_px[rigid_idx[3]].y)};
    const float dx_eye = l_eye_c.x - r_eye_c.x;
    const float dy_eye = l_eye_c.y - r_eye_c.y;
    const float eye_dist = std::hypot(dx_eye, dy_eye);
    out.roll_rad = (eye_dist > 1.0f) ? std::atan2(dy_eye, dx_eye) : 0.0f;
    out.rotation_confidence = eye_conf;
    out.rotation_valid = (eye_dist > 4.0f) && (abs_yaw_deg <= 50.0f);
  }

  out.valid = out.position_valid && std::isfinite(out.size_px) && std::isfinite(out.roll_rad);
  out.geometry_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

} // namespace face_lock
