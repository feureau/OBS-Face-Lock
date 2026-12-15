#include "effects/masking/face-mask-geometry.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace face_lock {
namespace {

constexpr float kPi = std::numbers::pi_v<float>;

float lpf_alpha(float cutoff_hz, float dt_sec) {
  if (cutoff_hz <= 0.0f || dt_sec <= 0.0f) return 1.0f;
  const float tau = 1.0f / (2.0f * kPi * cutoff_hz);
  return std::clamp(dt_sec / (dt_sec + tau), 0.0f, 1.0f);
}

MaskEllipse make_ellipse(Vec2 center, Vec2 u, Vec2 v, float rx, float ry, float strength = 1.0f) {
  MaskEllipse e{};
  e.center_px = center;
  e.u_axis = u;
  e.v_axis = v;
  e.radius_x = std::max(rx, 2.0f);
  e.radius_y = std::max(ry, 2.0f);
  e.strength = std::clamp(strength, 0.0f, 1.0f);
  e.active = (e.strength > 0.01f);
  return e;
}

} // namespace

void FaceMaskTracker::reset() {
  initialized_ = false;
  smooth_rx_ = 0.0f;
  smooth_ry_ = 0.0f;
  smooth_fade_ = 0.0f;
  last_valid_ = {};
}

BeautyMaskParams FaceMaskTracker::update(const FaceTrackingFrame& tracking,
                                         const FrameTiming& timing,
                                         float mask_width,
                                         float mask_top) {
  const TrackedFace* face = tracking.primary_face();
  if (!face || !face->landmarks_valid || !face->semantic.contour.valid || !face->semantic.nose.valid) {
    const float a = lpf_alpha(6.0f, timing.dt_sec);
    smooth_fade_ *= (1.0f - a);
    if (smooth_fade_ <= 0.01f || !last_valid_.valid) {
      last_valid_.valid = false;
      return BeautyMaskParams{};
    }
    BeautyMaskParams faded = last_valid_;
    faded.tracking_confidence *= smooth_fade_;
    return faded;
  }

  const SemanticLandmarks& sem = face->semantic;
  const SemanticContour& contour = sem.contour;
  const SemanticNose& nose = sem.nose;

  float vx = nose.subnasale.x - nose.bridge_top.x;
  float vy = nose.subnasale.y - nose.bridge_top.y;
  const float vlen = std::hypot(vx, vy);
  if (vlen <= 2.0f) {
    return BeautyMaskParams{};
  }
  vx /= vlen;
  vy /= vlen;
  const Vec2 v_axis{vx, vy};
  Vec2 u_axis{vy, -vx};
  const float lr_dot = (contour.points[16].x - contour.points[0].x) * u_axis.x +
                       (contour.points[16].y - contour.points[0].y) * u_axis.y;
  if (lr_dot < 0.0f) {
    u_axis.x = -u_axis.x;
    u_axis.y = -u_axis.y;
  }

  const float face_w = std::hypot(contour.points[15].x - contour.points[1].x,
                                  contour.points[15].y - contour.points[1].y);
  const float lower_h = std::hypot(contour.chin.x - nose.bridge_top.x,
                                   contour.chin.y - nose.bridge_top.y);
  const float top_scale = 1.0f + std::clamp(mask_top, -0.50f, 0.50f);
  const float width_scale = 1.0f + std::clamp(mask_width, -0.50f, 0.50f);
  // Conservative forehead extrapolation (0.48 * top_scale * lower_h above bridge_top)
  const Vec2 forehead_top{nose.bridge_top.x - v_axis.x * (0.48f * top_scale * lower_h),
                          nose.bridge_top.y - v_axis.y * (0.48f * top_scale * lower_h)};
  const Vec2 face_center{0.5f * (forehead_top.x + contour.chin.x),
                         0.5f * (forehead_top.y + contour.chin.y)};
  const float raw_rx = std::max(0.50f * face_w * width_scale, 12.0f);
  const float raw_ry = std::max(0.52f * (lower_h * (1.0f + 0.48f * top_scale)), 14.0f);

  if (!initialized_) {
    smooth_rx_ = raw_rx;
    smooth_ry_ = raw_ry;
    smooth_fade_ = 1.0f;
    initialized_ = true;
  } else {
    const float a = lpf_alpha(3.5f, timing.dt_sec);
    smooth_rx_ += a * (raw_rx - smooth_rx_);
    smooth_ry_ += a * (raw_ry - smooth_ry_);
    smooth_fade_ += lpf_alpha(12.0f, timing.dt_sec) * (1.0f - smooth_fade_);
  }

  const float abs_yaw_deg = std::abs(face->geometry.yaw_rad) * (180.0f / kPi);
  const float pose_vis = 1.0f - 0.35f * std::clamp((abs_yaw_deg - 65.0f) / 25.0f, 0.0f, 1.0f);
  const float conf = std::clamp((face->tracking_confidence - 0.10f) / 0.45f, 0.0f, 1.0f) * smooth_fade_;

  BeautyMaskParams out{};
  out.face_center_px = face_center;
  out.u_axis = u_axis;
  out.v_axis = v_axis;
  out.face_rx = smooth_rx_;
  out.face_ry = smooth_ry_;
  out.tracking_confidence = conf;
  out.pose_visibility = pose_vis;

  // Eye & under-eye masks
  auto populate_eye = [&](const SemanticEye& eye, MaskEllipse& excl, MaskEllipse& under, MaskEllipse& bright) {
    if (!eye.valid) return;
    float ex = eye.inner_corner.x - eye.outer_corner.x;
    float ey = eye.inner_corner.y - eye.outer_corner.y;
    const float el = std::hypot(ex, ey);
    if (el <= 1.0f) return;
    ex /= el;
    ey /= el;
    if (ex < 0.0f) {
      ex = -ex;
      ey = -ey;
    }
    const Vec2 eu{ex, ey};
    const Vec2 ev{-ey, ex};
    excl = make_ellipse(eye.center, eu, ev, 0.80f * eye.width_px, 0.52f * eye.width_px, 1.0f);
    // Under-eye sits below the lower eyelid, avoiding eyelashes and eye opening
    const Vec2 under_c{eye.center.x + ev.x * (0.56f * eye.width_px),
                       eye.center.y + ev.y * (0.56f * eye.width_px)};
    under = make_ellipse(under_c, eu, ev, 0.78f * eye.width_px, 0.34f * eye.width_px, 1.0f);
    // Conservative inner eye region for subtle sclera brightening
    bright = make_ellipse(eye.center, eu, ev, 0.58f * eye.width_px, 0.28f * eye.width_px, 1.0f);
  };
  populate_eye(sem.right_eye, out.right_eye, out.right_under_eye, out.right_eye_bright);
  populate_eye(sem.left_eye, out.left_eye, out.left_under_eye, out.left_eye_bright);

  // Eyebrows
  if (sem.brows.valid) {
    const float rw = std::hypot(sem.brows.right_inner.x - sem.brows.right_outer.x,
                                sem.brows.right_inner.y - sem.brows.right_outer.y);
    const float lw = std::hypot(sem.brows.left_outer.x - sem.brows.left_inner.x,
                                sem.brows.left_outer.y - sem.brows.left_inner.y);
    out.right_brow = make_ellipse(sem.brows.right_center, u_axis, v_axis, 0.62f * rw, 0.22f * rw, 1.0f);
    out.left_brow = make_ellipse(sem.brows.left_center, u_axis, v_axis, 0.62f * lw, 0.22f * lw, 1.0f);
  }

  // Nostrils
  out.nostrils = make_ellipse(
      {0.5f * (nose.right_wing.x + nose.left_wing.x), 0.5f * (nose.right_wing.y + nose.left_wing.y)},
      u_axis, v_axis, 0.58f * nose.width_px, 0.30f * nose.width_px, 0.90f);

  // Mouth exclusion & conservative teeth whitening region (only when mouth is open)
  if (sem.mouth.valid) {
    out.mouth = make_ellipse(sem.mouth.center, u_axis, v_axis,
                             0.60f * sem.mouth.width_px,
                             std::max(0.68f * sem.mouth.height_px, 0.24f * sem.mouth.width_px), 1.0f);
    if (sem.mouth.openness_ratio > 0.12f) {
      const Vec2 inner_c{0.5f * (sem.mouth.upper_lip_center.x + sem.mouth.lower_lip_center.x),
                         0.5f * (sem.mouth.upper_lip_center.y + sem.mouth.lower_lip_center.y)};
      const float inner_h = std::hypot(sem.mouth.lower_lip_center.x - sem.mouth.upper_lip_center.x,
                                       sem.mouth.lower_lip_center.y - sem.mouth.upper_lip_center.y);
      const float open_w = std::clamp((sem.mouth.openness_ratio - 0.12f) / 0.10f, 0.0f, 1.0f);
      out.teeth_region = make_ellipse(inner_c, u_axis, v_axis,
                                      0.42f * sem.mouth.width_px,
                                      std::max(0.55f * inner_h, 3.5f), open_w);
    }
  }

  // Landmark + forehead bounded ROI clamped to source dimensions
  if (tracking.source_width > 0 && tracking.source_height > 0) {
    float min_x = forehead_top.x, max_x = forehead_top.x;
    float min_y = forehead_top.y, max_y = forehead_top.y;
    const Vec2 fh_l{forehead_top.x - u_axis.x * (0.5f * face_w),
                    forehead_top.y - u_axis.y * (0.5f * face_w)};
    const Vec2 fh_r{forehead_top.x + u_axis.x * (0.5f * face_w),
                    forehead_top.y + u_axis.y * (0.5f * face_w)};
    min_x = std::min({min_x, fh_l.x, fh_r.x});
    max_x = std::max({max_x, fh_l.x, fh_r.x});
    min_y = std::min({min_y, fh_l.y, fh_r.y});
    max_y = std::max({max_y, fh_l.y, fh_r.y});
    if (face->sample && !face->sample->landmarks_px.empty()) {
      for (const Vec2& pt : face->sample->landmarks_px) {
        if (std::isfinite(pt.x) && std::isfinite(pt.y)) {
          min_x = std::min(min_x, pt.x);
          max_x = std::max(max_x, pt.x);
          min_y = std::min(min_y, pt.y);
          max_y = std::max(max_y, pt.y);
        }
      }
    } else {
      for (const Vec2& pt : contour.points) {
        min_x = std::min(min_x, pt.x);
        max_x = std::max(max_x, pt.x);
        min_y = std::min(min_y, pt.y);
        max_y = std::max(max_y, pt.y);
      }
    }
    const float span_x = std::max(max_x - min_x, 20.0f);
    const float span_y = std::max(max_y - min_y, 20.0f);
    const float pad_side = span_x * (0.35f + std::max(mask_width, 0.0f) * 0.60f);
    const float pad_top = span_y * (0.30f + std::max(mask_top, 0.0f) * 0.65f);
    const float pad_bot = span_y * 0.25f;
    const float x0 = std::clamp(min_x - pad_side, 0.0f, static_cast<float>(tracking.source_width - 1));
    const float y0 = std::clamp(min_y - pad_top, 0.0f, static_cast<float>(tracking.source_height - 1));
    const float x1 = std::clamp(max_x + pad_side, x0 + 2.0f, static_cast<float>(tracking.source_width));
    const float y1 = std::clamp(max_y + pad_bot, y0 + 2.0f, static_cast<float>(tracking.source_height));
    out.roi.x = static_cast<uint32_t>(std::floor(x0));
    out.roi.y = static_cast<uint32_t>(std::floor(y0));
    out.roi.width = std::max(2u, static_cast<uint32_t>(std::ceil(x1)) - out.roi.x);
    out.roi.height = std::max(2u, static_cast<uint32_t>(std::ceil(y1)) - out.roi.y);
    out.roi.valid = (out.roi.width >= 4 && out.roi.height >= 4);
  }

  out.valid = out.roi.valid && (conf > 0.02f);
  if (out.valid) {
    last_valid_ = out;
  }
  return out;
}

} // namespace face_lock
