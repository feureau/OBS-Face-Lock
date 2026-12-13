#include "tracking/landmark-mapping.hpp"

#include <algorithm>
#include <cmath>

namespace face_lock {
namespace {

bool read_lm(const FaceSample& s, size_t idx68, Vec2& out_pt, float& out_conf) {
  const size_t n = s.landmarks_px.size();
  const size_t idx = map_canonical_index(idx68, n);
  if (idx >= n) return false;
  const Vec2 pt = s.landmarks_px[idx];
  if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) return false;
  float c = 1.0f;
  if (idx < s.confidence.size() && std::isfinite(s.confidence[idx])) {
    c = std::clamp(s.confidence[idx], 0.0f, 1.0f);
  }
  out_pt = pt;
  out_conf = c;
  return true;
}

SemanticEye extract_eye(const FaceSample& s,
                        size_t i_outer,
                        size_t i_up_out,
                        size_t i_up_in,
                        size_t i_inner,
                        size_t i_lo_in,
                        size_t i_lo_out) {
  SemanticEye eye{};
  float c0, c1, c2, c3, c4, c5;
  if (!read_lm(s, i_outer, eye.outer_corner, c0) ||
      !read_lm(s, i_up_out, eye.upper_outer, c1) ||
      !read_lm(s, i_up_in, eye.upper_inner, c2) ||
      !read_lm(s, i_inner, eye.inner_corner, c3) ||
      !read_lm(s, i_lo_in, eye.lower_inner, c4) ||
      !read_lm(s, i_lo_out, eye.lower_outer, c5)) {
    return eye;
  }

  eye.width_px = std::hypot(eye.inner_corner.x - eye.outer_corner.x,
                            eye.inner_corner.y - eye.outer_corner.y);
  const Vec2 corner_mid{0.5f * (eye.outer_corner.x + eye.inner_corner.x),
                        0.5f * (eye.outer_corner.y + eye.inner_corner.y)};
  const Vec2 lid_mid{
      0.25f * (eye.upper_outer.x + eye.upper_inner.x + eye.lower_inner.x + eye.lower_outer.x),
      0.25f * (eye.upper_outer.y + eye.upper_inner.y + eye.lower_inner.y + eye.lower_outer.y)};
  // 80% corner midpoint + 20% eyelid center keeps eye center stable during blinks
  eye.center = {0.80f * corner_mid.x + 0.20f * lid_mid.x,
                0.80f * corner_mid.y + 0.20f * lid_mid.y};
  eye.confidence = (c0 + c1 + c2 + c3 + c4 + c5) / 6.0f;
  eye.valid = (eye.width_px > 2.0f) && (eye.confidence >= 0.05f);
  return eye;
}

} // namespace

SemanticLandmarks extract_semantic_landmarks(const FaceSample& sample) {
  SemanticLandmarks out{};
  if (!sample.valid) return out;
  const size_t n = sample.landmarks_px.size();
  if (n != 68 && n != 126) return out;

  // Anatomical right eye (viewer-left) and anatomical left eye (viewer-right)
  out.right_eye = extract_eye(sample, 36, 37, 38, 39, 40, 41);
  out.left_eye = extract_eye(sample, 45, 44, 43, 42, 47, 46);

  // Nose
  {
    float cb0, cb1, ct, cr, cs, cl;
    if (read_lm(sample, 27, out.nose.bridge_top, cb0) &&
        read_lm(sample, 28, out.nose.bridge_mid, cb1) &&
        read_lm(sample, 30, out.nose.tip, ct) &&
        read_lm(sample, 31, out.nose.right_wing, cr) &&
        read_lm(sample, 33, out.nose.subnasale, cs) &&
        read_lm(sample, 35, out.nose.left_wing, cl)) {
      out.nose.width_px = std::hypot(out.nose.left_wing.x - out.nose.right_wing.x,
                                     out.nose.left_wing.y - out.nose.right_wing.y);
      out.nose.length_px = std::hypot(out.nose.subnasale.x - out.nose.bridge_top.x,
                                      out.nose.subnasale.y - out.nose.bridge_top.y);
      out.nose.center = {0.55f * out.nose.tip.x + 0.45f * out.nose.subnasale.x,
                         0.55f * out.nose.tip.y + 0.45f * out.nose.subnasale.y};
      out.nose.confidence = (cb0 + cb1 + ct + cr + cs + cl) / 6.0f;
      out.nose.valid = (out.nose.width_px > 2.0f) && (out.nose.length_px > 2.0f) &&
                       (out.nose.confidence >= 0.05f);
    }
  }

  // Contour (0..16)
  {
    bool ok = true;
    float csum = 0.0f;
    for (size_t i = 0; i < 17; ++i) {
      if (!read_lm(sample, i, out.contour.points[i], out.contour.confidences[i])) {
        ok = false;
        break;
      }
      csum += out.contour.confidences[i];
    }
    if (ok) {
      auto mean3 = [&](size_t a, size_t b, size_t c) -> Vec2 {
        return {(out.contour.points[a].x + out.contour.points[b].x + out.contour.points[c].x) / 3.0f,
                (out.contour.points[a].y + out.contour.points[b].y + out.contour.points[c].y) / 3.0f};
      };
      out.contour.right_cheek_center = mean3(1, 2, 3);
      out.contour.left_cheek_center = mean3(13, 14, 15);
      out.contour.right_jaw_center = mean3(4, 5, 6);
      out.contour.left_jaw_center = mean3(10, 11, 12);
      out.contour.right_cheekbone = out.contour.points[1];
      out.contour.left_cheekbone = out.contour.points[15];
      out.contour.right_jaw_corner = out.contour.points[4];
      out.contour.left_jaw_corner = out.contour.points[12];
      out.contour.chin = out.contour.points[8];
      out.contour.confidence = csum / 17.0f;
      out.contour.valid = (out.contour.confidence >= 0.05f);
    }
  }

  // Mouth (48, 51, 54, 57, 62, 66)
  {
    float c0, c1, c2, c3, c4, c5;
    if (read_lm(sample, 48, out.mouth.right_corner, c0) &&
        read_lm(sample, 54, out.mouth.left_corner, c1) &&
        read_lm(sample, 51, out.mouth.upper_lip_top, c4) &&
        read_lm(sample, 57, out.mouth.lower_lip_bottom, c5) &&
        read_lm(sample, 62, out.mouth.upper_lip_center, c2) &&
        read_lm(sample, 66, out.mouth.lower_lip_center, c3)) {
      const float mw = std::hypot(out.mouth.left_corner.x - out.mouth.right_corner.x,
                                  out.mouth.left_corner.y - out.mouth.right_corner.y);
      const float mh_inner = std::hypot(out.mouth.lower_lip_center.x - out.mouth.upper_lip_center.x,
                                        out.mouth.lower_lip_center.y - out.mouth.upper_lip_center.y);
      const float mh_outer = std::hypot(out.mouth.lower_lip_bottom.x - out.mouth.upper_lip_top.x,
                                        out.mouth.lower_lip_bottom.y - out.mouth.upper_lip_top.y);
      out.mouth.width_px = mw;
      out.mouth.height_px = std::max(mh_outer, 2.0f);
      out.mouth.center = {
          0.25f * (out.mouth.right_corner.x + out.mouth.left_corner.x +
                   out.mouth.upper_lip_top.x + out.mouth.lower_lip_bottom.x),
          0.25f * (out.mouth.right_corner.y + out.mouth.left_corner.y +
                   out.mouth.upper_lip_top.y + out.mouth.lower_lip_bottom.y)};
      out.mouth.openness_ratio = mh_inner / std::max(mw, 2.0f);
      out.mouth.confidence = (c0 + c1 + c2 + c3 + c4 + c5) / 6.0f;
      out.mouth.valid = (mw > 2.0f) && (out.mouth.confidence >= 0.05f);
    }
  }

  // Eyebrows (17..21 right, 22..26 left)
  {
    float cb[6]{};
    if (read_lm(sample, 17, out.brows.right_outer, cb[0]) &&
        read_lm(sample, 19, out.brows.right_center, cb[1]) &&
        read_lm(sample, 21, out.brows.right_inner, cb[2]) &&
        read_lm(sample, 22, out.brows.left_inner, cb[3]) &&
        read_lm(sample, 24, out.brows.left_center, cb[4]) &&
        read_lm(sample, 26, out.brows.left_outer, cb[5])) {
      out.brows.confidence = (cb[0] + cb[1] + cb[2] + cb[3] + cb[4] + cb[5]) / 6.0f;
      out.brows.valid = (out.brows.confidence >= 0.05f);
    }
  }

  out.valid = out.right_eye.valid || out.left_eye.valid || out.nose.valid;
  return out;
}

} // namespace face_lock
