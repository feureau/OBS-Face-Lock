#include "tracking/landmark-anchor.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace face_lock {
namespace {

uint32_t round_even_min(float v, uint32_t min_val) {
  const uint32_t r = static_cast<uint32_t>(std::lround(v));
  const uint32_t even = (r + 1u) & ~1u;
  return std::max(even, min_val);
}

bool is_finite_pt(Vec2 p) {
  return std::isfinite(p.x) && std::isfinite(p.y);
}

Vec2 mean_of(const std::vector<Vec2>& pts, const std::array<size_t, 4>& indices, bool& ok) {
  Vec2 sum{};
  for (size_t idx : indices) {
    if (idx >= pts.size() || !is_finite_pt(pts[idx])) {
      ok = false;
      return {};
    }
    sum.x += pts[idx].x;
    sum.y += pts[idx].y;
  }
  const float inv = 1.0f / static_cast<float>(indices.size());
  return {sum.x * inv, sum.y * inv};
}

} // namespace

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

  if (!sample.confidence.empty()) {
    double conf_sum = 0.0;
    size_t valid_conf = 0;
    for (float c : sample.confidence) {
      if (std::isfinite(c)) {
        conf_sum += static_cast<double>(c);
        ++valid_conf;
      }
    }
    if (valid_conf == 0 ||
        (conf_sum / static_cast<double>(valid_conf)) < static_cast<double>(min_avg_confidence)) {
      return out;
    }
  } else if (sample.quality < min_avg_confidence) {
    return out;
  }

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
    out.roll_rad = 0.0f;
    out.anchor_confidence = sample.quality;
    out.valid = true;
    return out;
  }

  // Verified indices from third_party/maxine/samples/utils/FeatureVertexName.cpp:
  // 68-pt:  R_eye=(36,39), L_eye=(42,45), NoseBridge=(27,28,29,30)
  // 126-pt: R_eye=(64,68), L_eye=(81,85), NoseBridge=(51,52,53,54)
  const size_t idx_r_outer = has_68 ? 36 : 64;
  const size_t idx_r_inner = has_68 ? 39 : 68;
  const size_t idx_l_inner = has_68 ? 42 : 81;
  const size_t idx_l_outer = has_68 ? 45 : 85;
  const std::array<size_t, 4> nose_indices =
      has_68 ? std::array<size_t, 4>{27, 28, 29, 30} : std::array<size_t, 4>{51, 52, 53, 54};

  bool ok = true;
  const Vec2 eye_mid =
      mean_of(sample.landmarks_px, {idx_r_outer, idx_r_inner, idx_l_inner, idx_l_outer}, ok);
  const Vec2 nose_bridge = mean_of(sample.landmarks_px, nose_indices, ok);
  if (!ok) {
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

  const Vec2 r_eye_center{
      0.5f * (sample.landmarks_px[idx_r_outer].x + sample.landmarks_px[idx_r_inner].x),
      0.5f * (sample.landmarks_px[idx_r_outer].y + sample.landmarks_px[idx_r_inner].y)};
  const Vec2 l_eye_center{
      0.5f * (sample.landmarks_px[idx_l_inner].x + sample.landmarks_px[idx_l_outer].x),
      0.5f * (sample.landmarks_px[idx_l_inner].y + sample.landmarks_px[idx_l_outer].y)};

  const float dx_eye = l_eye_center.x - r_eye_center.x;
  const float dy_eye = l_eye_center.y - r_eye_center.y;
  const float eye_dist = std::hypot(dx_eye, dy_eye);

  // Calibrated equivalent face height from rigid interocular distance, fallback to bbox height
  const Vec2 r_outer = sample.landmarks_px[idx_r_outer];
  const Vec2 l_outer = sample.landmarks_px[idx_l_outer];
  const float outer_dist = std::hypot(l_outer.x - r_outer.x, l_outer.y - r_outer.y);
  if (outer_dist > 2.0f) {
    out.size_px = outer_dist * 2.1f;
  } else if (valid_box) {
    out.size_px = sample.box_px.height;
  } else {
    return out;
  }

  out.roll_rad = (eye_dist > 1.0f) ? std::atan2(dy_eye, dx_eye) : 0.0f;

  // Compute average confidence over the rigid eye + nose anchor landmarks
  if (!sample.confidence.empty()) {
    const std::array<size_t, 8> anchor_indices = {
        idx_r_outer, idx_r_inner, idx_l_inner, idx_l_outer,
        nose_indices[0], nose_indices[1], nose_indices[2], nose_indices[3]};
    float sum_c = 0.0f;
    int count_c = 0;
    for (size_t idx : anchor_indices) {
      if (idx < sample.confidence.size() && std::isfinite(sample.confidence[idx])) {
        sum_c += sample.confidence[idx];
        ++count_c;
      }
    }
    out.anchor_confidence = (count_c > 0) ? (sum_c / static_cast<float>(count_c)) : sample.quality;
  } else {
    out.anchor_confidence = sample.quality;
  }

  out.valid = std::isfinite(out.anchor_px.x) && std::isfinite(out.anchor_px.y) &&
              std::isfinite(out.size_px) && std::isfinite(out.roll_rad);
  return out;
}

} // namespace face_lock
