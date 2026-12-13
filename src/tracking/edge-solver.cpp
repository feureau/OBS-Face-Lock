#include "tracking/edge-solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace face_lock {
namespace {

Mat2 make_linear(float scale, float theta_rad, bool mirror_horizontal) {
  const float c = std::cos(theta_rad);
  const float s = std::sin(theta_rad);
  const float sx = mirror_horizontal ? -scale : scale;
  return {sx * c, -sx * s, scale * s, scale * c};
}

Mat2 invert_mat2(const Mat2& m) {
  const float det = m.m00 * m.m11 - m.m01 * m.m10;
  if (std::abs(det) < 1e-12f) {
    return {1.0f, 0.0f, 0.0f, 1.0f};
  }
  const float inv_det = 1.0f / det;
  return {
      m.m11 * inv_det,
      -m.m01 * inv_det,
      -m.m10 * inv_det,
      m.m00 * inv_det,
  };
}

Vec2 mul(const Mat2& m, Vec2 v) {
  return {m.m00 * v.x + m.m01 * v.y, m.m10 * v.x + m.m11 * v.y};
}

struct BoundsInterval {
  float min_kx = 0.0f;
  float max_kx = 0.0f;
  float min_ky = 0.0f;
  float max_ky = 0.0f;
  bool feasible_x() const { return min_kx <= max_kx + 1e-4f; }
  bool feasible_y() const { return min_ky <= max_ky + 1e-4f; }
  bool feasible() const { return feasible_x() && feasible_y(); }
};

BoundsInterval compute_clamp_bounds(float W, float H, float Ow, float Oh, const Mat2& B) {
  const std::array<Vec2, 4> corners = {
      Vec2{0.0f, 0.0f},
      Vec2{Ow, 0.0f},
      Vec2{0.0f, Oh},
      Vec2{Ow, Oh},
  };
  float min_px = 1e30f;
  float max_px = -1e30f;
  float min_py = 1e30f;
  float max_py = -1e30f;
  for (const auto& q : corners) {
    const Vec2 p = mul(B, q);
    min_px = std::min(min_px, p.x);
    max_px = std::max(max_px, p.x);
    min_py = std::min(min_py, p.y);
    max_py = std::max(max_py, p.y);
  }
  return {-min_px, W - max_px, -min_py, H - max_py};
}

} // namespace

EdgeSolveResult solve_edge_handling(const EdgeSolveInput& in) {
  const float W = static_cast<float>(in.source_width);
  const float H = static_cast<float>(in.source_height);
  const float Ow = static_cast<float>(in.output_width);
  const float Oh = static_cast<float>(in.output_height);

  const float s_desired = in.base_scale * in.zoom * in.scale_correction;
  const Mat2 M_desired = make_linear(s_desired, in.theta_rad, in.mirror_horizontal);
  const Vec2 ma = mul(M_desired, in.anchor_px);
  const Vec2 D_desired = {in.target_px.x - ma.x, in.target_px.y - ma.y};

  if (in.edge_handling != EdgeHandling::Clamp) {
    return {M_desired, D_desired, false, in.scale_correction, in.theta_rad};
  }

  float used_theta = in.theta_rad;
  float used_c = in.scale_correction;
  bool infeasible = false;

  auto test_feasible = [&](float c, float theta) -> bool {
    const Mat2 M = make_linear(in.base_scale * in.zoom * c, theta, in.mirror_horizontal);
    const Mat2 B = invert_mat2(M);
    return compute_clamp_bounds(W, H, Ow, Oh, B).feasible();
  };

  if (!test_feasible(used_c, used_theta)) {
    // Step 1: relax rotation toward 0 while preserving scale_correction.
    if (std::abs(used_theta) > 1e-5f) {
      if (test_feasible(used_c, 0.0f)) {
        float lo = 0.0f;
        float hi = 1.0f;
        for (int i = 0; i < 16; ++i) {
          const float mid = 0.5f * (lo + hi);
          if (test_feasible(used_c, in.theta_rad * mid)) {
            lo = mid;
          } else {
            hi = mid;
          }
        }
        used_theta = in.theta_rad * lo;
      } else {
        used_theta = 0.0f;
      }
    }

    // Step 2: if still infeasible, relax scale_correction toward 1.0 (never change zoom).
    if (!test_feasible(used_c, used_theta) && std::abs(used_c - 1.0f) > 1e-5f) {
      if (test_feasible(1.0f, used_theta)) {
        float lo = 0.0f;
        float hi = 1.0f;
        for (int i = 0; i < 16; ++i) {
          const float mid = 0.5f * (lo + hi);
          const float c_try = 1.0f + (in.scale_correction - 1.0f) * mid;
          if (test_feasible(c_try, used_theta)) {
            lo = mid;
          } else {
            hi = mid;
          }
        }
        used_c = 1.0f + (in.scale_correction - 1.0f) * lo;
      } else {
        used_c = 1.0f;
      }
    }
  }

  const float s_used = in.base_scale * in.zoom * used_c;
  const Mat2 M = make_linear(s_used, used_theta, in.mirror_horizontal);
  const Mat2 B = invert_mat2(M);
  const BoundsInterval bounds = compute_clamp_bounds(W, H, Ow, Oh, B);

  const Vec2 ma_used = mul(M, in.anchor_px);
  const Vec2 D_want = {in.target_px.x - ma_used.x, in.target_px.y - ma_used.y};
  const Vec2 neg_B_D = mul(B, D_want);
  Vec2 k = {-neg_B_D.x, -neg_B_D.y};

  if (bounds.feasible_x()) {
    const float lo = std::min(bounds.min_kx, bounds.max_kx);
    const float hi = std::max(bounds.min_kx, bounds.max_kx);
    k.x = std::clamp(k.x, lo, hi);
  } else {
    infeasible = true;
    k.x = 0.5f * (bounds.min_kx + bounds.max_kx);
  }

  if (bounds.feasible_y()) {
    const float lo = std::min(bounds.min_ky, bounds.max_ky);
    const float hi = std::max(bounds.min_ky, bounds.max_ky);
    k.y = std::clamp(k.y, lo, hi);
  } else {
    infeasible = true;
    k.y = 0.5f * (bounds.min_ky + bounds.max_ky);
  }

  const Vec2 mk = mul(M, k);
  const Vec2 D = {-mk.x, -mk.y};
  return {M, D, infeasible, used_c, used_theta};
}

} // namespace face_lock
