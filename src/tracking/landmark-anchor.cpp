#include "tracking/landmark-anchor.hpp"

#include <algorithm>
#include <array>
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
    {-0.50f,  0.00f, -0.18f}, // R eye outer
    {-0.20f,  0.00f, -0.12f}, // R eye inner
    { 0.20f,  0.00f, -0.12f}, // L eye inner
    { 0.50f,  0.00f, -0.18f}, // L eye outer
    { 0.00f,  0.00f, -0.05f}, // Nose bridge top
    { 0.00f, -0.13f,  0.04f}, // Nose bridge upper-mid
    { 0.00f, -0.26f,  0.14f}, // Nose bridge lower-mid
    { 0.00f, -0.37f,  0.25f}, // Nose tip
    {-0.14f, -0.42f,  0.05f}, // R nostril
    { 0.14f, -0.42f,  0.05f}, // L nostril
}};

constexpr std::array<size_t, 10> kRigidIndices68 = {
    36, 39, 42, 45, 27, 28, 29, 30, 31, 35};
constexpr std::array<size_t, 10> kRigidIndices126 = {
    64, 68, 81, 85, 51, 52, 53, 54, 57, 61};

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
                               float min_avg_confidence) {
  Geometry out{};
  if (!sample.valid) {
    return out;
  }

  const size_t n = sample.landmarks_px.size();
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
    return out;
  }

  const auto& rigid_idx = has_68 ? kRigidIndices68 : kRigidIndices126;

  // Compute confidence-weighted eye midpoint and nose bridge for position anchor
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

  switch (anchor_mode) {
    case TrackingAnchor::NoseBridge:
      out.anchor_px = nose_bridge;
      break;
    case TrackingAnchor::EyeMidpoint:
      out.anchor_px = eye_mid;
      break;
    case TrackingAnchor::WeightedLandmarks:
    default:
      out.anchor_px = {0.6f * eye_mid.x + 0.4f * nose_bridge.x,
                       0.6f * eye_mid.y + 0.4f * nose_bridge.y};
      break;
  }
  out.anchor_confidence = 0.6f * eye_conf + 0.4f * nose_conf;
  out.position_confidence = out.anchor_confidence;
  out.position_valid = std::isfinite(out.anchor_px.x) && std::isfinite(out.anchor_px.y);

  // --- Pose-aware weak-perspective 3D rigid fitting with IRLS Huber weighting ---
  constexpr float kDegToRad = std::numbers::pi_v<float> / 180.0f;
  const float abs_yaw_deg = std::abs(pose.yaw_rad) / kDegToRad;
  const float abs_pitch_deg = std::abs(pose.pitch_rad) / kDegToRad;

  std::array<Vec2, 10> obs{};
  std::array<Vec2, 10> proj{};
  std::array<float, 10> base_w{};
  int reliable_count = 0;

  for (size_t i = 0; i < 10; ++i) {
    const size_t idx = rigid_idx[i];
    if (idx >= n || !is_finite_pt(sample.landmarks_px[idx])) {
      base_w[i] = 0.0f;
      continue;
    }
    obs[i] = sample.landmarks_px[idx];
    proj[i] = project_canonical_screen(pose.rot_col_major, kCanonicalRigid3D[i]);

    float c = 1.0f;
    if (idx < sample.confidence.size() && std::isfinite(sample.confidence[idx])) {
      c = std::clamp(sample.confidence[idx], 0.0f, 1.0f);
    }
    // Downweight occluded far-side landmarks when |yaw| > 30 deg
    float vis_w = 1.0f;
    if (abs_yaw_deg > 30.0f) {
      const bool is_right_side = (kCanonicalRigid3D[i].x < -0.05f);
      const bool is_left_side = (kCanonicalRigid3D[i].x > 0.05f);
      // Positive yaw turns nose toward viewer-right (+X), occluding subject's left side (+X)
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

  float fitted_scale = 0.0f;
  float norm_residual = 1.0f;
  bool fit_ok = false;

  if (reliable_count >= 6) {
    std::array<float, 10> w = base_w;
    Vec2 t_fit{};
    for (int iter = 0; iter < 3; ++iter) {
      float w_sum = 0.0f;
      Vec2 obs_mean{}, proj_mean{};
      for (size_t i = 0; i < 10; ++i) {
        if (w[i] <= 0.0f) continue;
        w_sum += w[i];
        obs_mean.x += w[i] * obs[i].x;
        obs_mean.y += w[i] * obs[i].y;
        proj_mean.x += w[i] * proj[i].x;
        proj_mean.y += w[i] * proj[i].y;
      }
      if (w_sum <= 1e-6f) break;
      obs_mean.x /= w_sum;
      obs_mean.y /= w_sum;
      proj_mean.x /= w_sum;
      proj_mean.y /= w_sum;

      double num = 0.0, den = 0.0;
      for (size_t i = 0; i < 10; ++i) {
        if (w[i] <= 0.0f) continue;
        const double ox = obs[i].x - obs_mean.x;
        const double oy = obs[i].y - obs_mean.y;
        const double qx = proj[i].x - proj_mean.x;
        const double qy = proj[i].y - proj_mean.y;
        num += static_cast<double>(w[i]) * (ox * qx + oy * qy);
        den += static_cast<double>(w[i]) * (qx * qx + qy * qy);
      }
      if (den <= 1e-5 || num <= 1e-3) break;

      fitted_scale = static_cast<float>(num / den);
      t_fit = {obs_mean.x - fitted_scale * proj_mean.x,
               obs_mean.y - fitted_scale * proj_mean.y};
      fit_ok = true;

      // Huber reweighting
      const float huber_delta = std::max(0.06f * fitted_scale, 2.0f);
      double res_sq = 0.0;
      for (size_t i = 0; i < 10; ++i) {
        if (base_w[i] <= 0.0f) continue;
        const float ex = obs[i].x - (fitted_scale * proj[i].x + t_fit.x);
        const float ey = obs[i].y - (fitted_scale * proj[i].y + t_fit.y);
        const float err = std::hypot(ex, ey);
        res_sq += static_cast<double>(base_w[i]) * err * err;
        const float huber = (err <= huber_delta) ? 1.0f : (huber_delta / err);
        w[i] = base_w[i] * huber;
      }
      norm_residual = static_cast<float>(std::sqrt(res_sq / w_sum)) / std::max(fitted_scale, 1.0f);
    }
  }

  // Fallback raw outer-eye distance only if pose-aware fit failed completely
  const Vec2 r_outer = sample.landmarks_px[rigid_idx[0]];
  const Vec2 l_outer = sample.landmarks_px[rigid_idx[3]];
  const float outer_dist = std::hypot(l_outer.x - r_outer.x, l_outer.y - r_outer.y);

  if (fit_ok && std::isfinite(fitted_scale) && fitted_scale > 2.0f) {
    out.size_px = fitted_scale * 2.1f;
    out.fitting_residual = norm_residual;
    out.scale_confidence = out.anchor_confidence * std::clamp(1.0f - norm_residual * 2.5f, 0.0f, 1.0f);
    out.scale_valid = (abs_yaw_deg <= 65.0f) && (abs_pitch_deg <= 45.0f) &&
                      (norm_residual <= 0.25f) && (reliable_count >= 6);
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
  return out;
}

} // namespace face_lock
