#include "effects/effect-stack.hpp"
#include "filter/settings.hpp"
#include "filter/settings-registry.hpp"
#include "tracking/edge-solver.hpp"
#include "tracking/face-geometry.hpp"
#include "tracking/landmark-anchor.hpp"
#include "tracking/landmark-mapping.hpp"
#include "tracking/motion-filter.hpp"
#include "tracking/tracking-frame.hpp"
#include "tracking/transform.hpp"
#include "tracking/types.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <string>

using namespace face_lock;

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

bool near(float a, float b, float eps = 1e-2f) {
  return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= eps;
}

Vec2 apply_forward(const Transform& t, Vec2 p) {
  return {
      t.linear.m00 * p.x + t.linear.m01 * p.y + t.translation.x,
      t.linear.m10 * p.x + t.linear.m11 * p.y + t.translation.y,
  };
}

Vec2 apply_inverse(const Transform& t, Vec2 q) {
  return {
      t.inv_linear.m00 * q.x + t.inv_linear.m01 * q.y + t.inv_offset.x,
      t.inv_linear.m10 * q.x + t.inv_linear.m11 * q.y + t.inv_offset.y,
  };
}

void test_golden_1080p_cases() {
  FilterSettings s{};
  const uint32_t W = 1920, H = 1080;

  struct GoldenCase {
    const char* name;
    Vec2 anchor;
    EdgeHandling edge;
    Vec2 expected_D;
  };

  const std::array<GoldenCase, 7> cases = {{
      {"Center", {960.0f, 540.0f}, EdgeHandling::Transparent, {0.0f, 0.0f}},
      {"Right edge", {1824.0f, 540.0f}, EdgeHandling::Transparent, {-864.0f, 0.0f}},
      {"Left edge", {96.0f, 540.0f}, EdgeHandling::Transparent, {864.0f, 0.0f}},
      {"Top edge", {960.0f, 54.0f}, EdgeHandling::Transparent, {0.0f, 486.0f}},
      {"Bottom edge", {960.0f, 1026.0f}, EdgeHandling::Transparent, {0.0f, -486.0f}},
      {"Near corner", {1824.0f, 54.0f}, EdgeHandling::Transparent, {-864.0f, 486.0f}},
      {"Clamp at 1x", {1824.0f, 540.0f}, EdgeHandling::Clamp, {0.0f, 0.0f}},
  }};

  for (const auto& c : cases) {
    s.edge_handling = c.edge;
    const Transform t = compute_transform(W, H, W, H, s, c.anchor, true, 1.0f, false, 0.0f, false);
    check(t.valid, std::string("Golden valid: ") + c.name);
    check(near(t.translation.x, c.expected_D.x, 0.01f) &&
              near(t.translation.y, c.expected_D.y, 0.01f),
          std::string("Golden translation: ") + c.name);
    if (c.edge != EdgeHandling::Clamp) {
      const Vec2 mapped = apply_forward(t, c.anchor);
      check(near(mapped.x, 960.0f, 0.01f) && near(mapped.y, 540.0f, 0.01f),
            std::string("Golden anchor centered: ") + c.name);
    }
  }
}

void test_property_roundtrip_and_aspect() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist01(0.0f, 1.0f);
  std::uniform_real_distribution<float> dist_zoom(1.0f, 4.0f);
  std::uniform_real_distribution<float> dist_roll(-0.6f, 0.6f);

  struct SizePair {
    uint32_t sw, sh, ow, oh;
  };
  const std::array<SizePair, 5> sizes = {{
      {1920, 1080, 1920, 1080},
      {3840, 2160, 3840, 2160},
      {1080, 1920, 1080, 1920},
      {1080, 1080, 1080, 1080},
      {1920, 1080, 1080, 1920},
  }};

  for (const auto& sz : sizes) {
    for (int i = 0; i < 120; ++i) {
      FilterSettings s{};
      s.lock_position = true;
      s.lock_rotation = true;
      s.target_x = dist01(rng);
      s.target_y = dist01(rng);
      s.zoom = dist_zoom(rng);
      s.edge_handling = (i % 2 == 0) ? EdgeHandling::Transparent : EdgeHandling::Black;

      const Vec2 anchor{dist01(rng) * sz.sw, dist01(rng) * sz.sh};
      const float theta = dist_roll(rng);
      const Transform t =
          compute_transform(sz.sw, sz.sh, sz.ow, sz.oh, s, anchor, true, 1.0f, false, theta, false);
      check(t.valid, "Property transform valid");

      const Vec2 mapped_A = apply_forward(t, anchor);
      check(near(mapped_A.x, s.target_x * sz.ow, 0.05f) &&
                near(mapped_A.y, s.target_y * sz.oh, 0.05f),
            "Property forward A -> T");

      const Vec2 roundtrip = apply_inverse(t, mapped_A);
      check(near(roundtrip.x, anchor.x, 0.05f) && near(roundtrip.y, anchor.y, 0.05f),
            "Property inverse roundtrip");
    }
  }
}

void test_clamp_solver() {
  FilterSettings s{};
  s.edge_handling = EdgeHandling::Clamp;
  s.zoom = 2.0f;
  s.lock_rotation = true;

  // Feasible rotated clamp at 2x zoom
  const Transform t1 = compute_transform(1920, 1080, 1920, 1080, s, {1800.0f, 900.0f}, true,
                                         1.0f, false, 0.25f, false);
  check(t1.valid && !t1.clamp_infeasible, "Rotated 2x clamp feasible");
  const std::array<Vec2, 4> corners = {
      Vec2{0.0f, 0.0f}, Vec2{1920.0f, 0.0f}, Vec2{0.0f, 1080.0f}, Vec2{1920.0f, 1080.0f}};
  for (const auto& q : corners) {
    const Vec2 p = apply_inverse(t1, q);
    check(p.x >= -0.05f && p.x <= 1920.05f && p.y >= -0.05f && p.y <= 1080.05f,
          "Clamped inverse corner inside source");
  }

  // Infeasible clamp: 1x zoom + mismatched aspect (1920x1080 -> 1080x1920)
  s.zoom = 1.0f;
  const Transform t2 = compute_transform(1920, 1080, 1080, 1920, s, {960.0f, 540.0f}, true,
                                         1.0f, false, 0.3f, false);
  check(t2.valid && t2.clamp_infeasible, "Mismatched aspect 1x clamp reports infeasible");
}

void test_scale_and_roll_locks() {
  FilterSettings s{};
  s.lock_scale = true;
  s.scale_reference = ScaleReference::CaptureCurrent;
  s.scale_min_correction = 0.5f;
  s.scale_max_correction = 3.0f;

  ScaleLockController scale_ctrl;
  auto make_geom = [](float sz, float roll) {
    Geometry g{};
    g.anchor_px = {960.0f, 540.0f};
    g.size_px = sz;
    g.roll_rad = roll;
    g.valid = true;
    g.position_valid = true;
    g.scale_valid = true;
    g.rotation_valid = true;
    return g;
  };
  // Capture reference size = 200 px
  auto r1 = scale_ctrl.update(make_geom(200.0f, 0.0f), s, 1.0f, 1080);
  check(near(r1.correction, 1.0f, 1e-4f) && !r1.saturated, "Scale capture first frame = 1.0");

  // Half size -> 2.0x correction
  auto r2 = scale_ctrl.update(make_geom(100.0f, 0.0f), s, 1.0f, 1080);
  check(near(r2.correction, 2.0f, 1e-4f) && !r2.saturated, "Scale half -> c=2.0");

  // Double size -> 0.5x correction
  auto r3 = scale_ctrl.update(make_geom(400.0f, 0.0f), s, 1.0f, 1080);
  check(near(r3.correction, 0.5f, 1e-4f) && !r3.saturated, "Scale double -> c=0.5");

  // Saturated clamp
  auto r4 = scale_ctrl.update(make_geom(20.0f, 0.0f), s, 1.0f, 1080);
  check(near(r4.correction, 3.0f, 1e-4f) && r4.saturated, "Scale upper saturation");

  // Roll lock
  s.lock_rotation = true;
  s.rotation_reference = RotationReference::Upright;
  s.rotation_strength = 1.0f;
  s.rotation_max_degrees = 45.0f;
  RollLockController roll_ctrl;
  const float deg30 = 30.0f * (std::numbers::pi_v<float> / 180.0f);
  auto rr1 = roll_ctrl.update(make_geom(200.0f, deg30), s);
  check(near(rr1.theta_rad, -deg30, 1e-4f) && !rr1.saturated, "Roll +30 deg -> -30 deg");

  // Wrap around +/- pi
  const float pi = std::numbers::pi_v<float>;
  check(near(wrap_angle_pi(pi + 0.1f), -pi + 0.1f, 1e-4f), "Wrap +pi");
  check(near(wrap_angle_pi(-pi - 0.1f), pi - 0.1f, 1e-4f), "Wrap -pi");

  // Scale/roll without position lock pivots around baseline zoomed anchor
  FilterSettings s_no_pos{};
  s_no_pos.lock_position = false;
  s_no_pos.lock_scale = true;
  s_no_pos.zoom = 1.5f;
  const Vec2 off_anchor{1200.0f, 600.0f};
  const Transform t_no_pos = compute_transform(1920, 1080, 1920, 1080, s_no_pos, off_anchor, true,
                                               2.0f, false, 0.0f, false);
  const Vec2 mapped = apply_forward(t_no_pos, off_anchor);
  const Vec2 expected_pivot{960.0f + 1.5f * (1200.0f - 960.0f),
                            540.0f + 1.5f * (600.0f - 540.0f)};
  check(near(mapped.x, expected_pivot.x, 0.05f) && near(mapped.y, expected_pivot.y, 0.05f),
        "No-position-lock scale pivots at baseline zoomed anchor");
}

void test_motion_modes_and_state_machine() {
  FilterSettings s{};
  MotionController ctrl;

  // Hard lock: zero residual
  s.tracking_mode = TrackingMode::HardLock;
  auto m1 = ctrl.update(1, 100'000'000LL, 1920, 1080, true, {700.0f, 400.0f}, 1.0f, 0.0f, s);
  check(m1.state == TrackingState::Tracking && near(m1.anchor_px.x, 700.0f, 1e-4f),
        "Hard lock exact match");

  // Lost face hold (500 ms) then return (300 ms)
  auto m_hold = ctrl.update(1, 300'000'000LL, 1920, 1080, false, {}, 1.0f, 0.0f, s);
  check(m_hold.state == TrackingState::Holding && near(m_hold.anchor_px.x, 700.0f, 1e-4f),
        "Lost face holds last anchor");

  auto m_ret = ctrl.update(1, 900'000'000LL, 1920, 1080, false, {}, 1.0f, 0.0f, s);
  check(m_ret.state == TrackingState::Returning, "Lost face enters Returning after 500ms");

  auto m_acq = ctrl.update(1, 1'300'000'000LL, 1920, 1080, false, {}, 1.0f, 0.0f, s);
  check(m_acq.state == TrackingState::Acquiring && !m_acq.has_valid_pose,
        "Lost face finishes Returning to Acquiring");

  // Generation reset invalidates held pose
  ctrl.update(1, 1'400'000'000LL, 1920, 1080, true, {400.0f, 300.0f}, 1.0f, 0.0f, s);
  auto m_gen2 = ctrl.update(2, 1'416'000'000LL, 1920, 1080, false, {}, 1.0f, 0.0f, s);
  check(m_gen2.state == TrackingState::Acquiring && !m_gen2.has_valid_pose,
        "New generation invalidates old pose");

  // Smooth Follow converges without overshoot on static target
  ctrl.reset(3);
  s.tracking_mode = TrackingMode::SmoothFollow;
  s.smooth_response_ms = 200;
  ctrl.update(3, 1'000'000'000LL, 1920, 1080, true, {500.0f, 540.0f}, 1.0f, 0.0f, s);
  float prev_x = 500.0f;
  bool no_overshoot = true;
  for (int i = 1; i <= 40; ++i) {
    const int64_t ts = 1'000'000'000LL + static_cast<int64_t>(i) * 16'666'667LL;
    auto ms = ctrl.update(3, ts, 1920, 1080, true, {900.0f, 540.0f}, 1.0f, 0.0f, s);
    if (ms.anchor_px.x < prev_x - 1e-3f || ms.anchor_px.x > 900.05f) {
      no_overshoot = false;
    }
    prev_x = ms.anchor_px.x;
  }
  check(no_overshoot && near(prev_x, 900.0f, 1.0f), "Smooth follow converges without overshoot");
}

void test_settings_defaults_and_sanitization() {
  FilterSettings def{};
  check(def.enabled == true, "Default enabled");
  check(def.lock_position == true && def.lock_scale == true && def.lock_rotation == true,
        "Default lock flags (all three enabled)");
  check(def.edge_handling == EdgeHandling::Transparent, "Default edge transparent");
  check(near(def.zoom, 1.0f, 1e-6f), "Default zoom 1.0");
  check(def.tracking_mode == TrackingMode::HardLock, "Default HardLock");
  check(def.multi_person == false, "Default multi_person off");

  FilterSettings bad{};
  bad.zoom = std::numeric_limits<float>::quiet_NaN();
  bad.target_x = 5.0f;
  bad.target_y = -2.0f;
  bad.detection_resolution = 999;
  sanitize_settings(bad);
  check(near(bad.zoom, 1.0f, 1e-6f), "NaN zoom sanitized to 1.0");
  check(near(bad.target_x, 1.0f, 1e-6f) && near(bad.target_y, 0.0f, 1e-6f),
        "Out-of-range target clamped");
  check(bad.detection_resolution == 640, "Invalid detection resolution reset to 640");

  check(parse_edge_handling("unknown_mode") == EdgeHandling::Transparent,
        "Invalid edge enum falls back to transparent");
  check(normalize_legacy_setting_key("lock_face_size") == "lock_scale",
        "Legacy lock_face_size migration");
  check(normalize_legacy_setting_key("stabilize_rotation") == "lock_rotation",
        "Legacy stabilize_rotation migration");
}

void test_landmark_anchor_and_inference_dims() {
  auto d1 = compute_inference_dimensions(1920, 1080, 640);
  check(d1.first == 640 && d1.second == 360, "1080p -> 640x360");

  auto d2 = compute_inference_dimensions(1080, 1920, 640);
  check(d2.first == 360 && d2.second == 640, "Portrait 1080x1920 -> 360x640");

  auto d3 = compute_inference_dimensions(480, 270, 640);
  check(d3.first == 480 && d3.second == 270, "Small source never upscales");

  // 68-point synthetic face tilted +30 deg clockwise in screen coords
  FaceSample s68{};
  s68.valid = true;
  s68.quality = 0.9f;
  s68.box_px = {800.0f, 380.0f, 320.0f, 320.0f};
  s68.landmarks_px.assign(68, {960.0f, 540.0f});
  s68.confidence.assign(68, 0.9f);

  const float theta = 30.0f * (std::numbers::pi_v<float> / 180.0f);
  auto rot_pt = [&](float lx, float ly) -> Vec2 {
    return {960.0f + lx * std::cos(theta) - ly * std::sin(theta),
            540.0f + lx * std::sin(theta) + ly * std::cos(theta)};
  };
  s68.landmarks_px[36] = rot_pt(-60.0f, -20.0f);
  s68.landmarks_px[39] = rot_pt(-25.0f, -20.0f);
  s68.landmarks_px[42] = rot_pt(25.0f, -20.0f);
  s68.landmarks_px[45] = rot_pt(60.0f, -20.0f);
  s68.landmarks_px[27] = rot_pt(0.0f, -20.0f);
  s68.landmarks_px[28] = rot_pt(0.0f, 0.0f);
  s68.landmarks_px[29] = rot_pt(0.0f, 20.0f);
  s68.landmarks_px[30] = rot_pt(0.0f, 40.0f);
  s68.landmarks_px[31] = rot_pt(-16.0f, 36.0f);
  s68.landmarks_px[35] = rot_pt(16.0f, 36.0f);

  const Geometry g68 = extract_face_geometry(s68, TrackingAnchor::WeightedLandmarks);
  check(g68.valid, "68-pt geometry valid");
  check(near(g68.roll_rad, theta, 1e-3f), "68-pt clockwise roll positive");
  check(g68.size_px > 200.0f && g68.size_px < 300.0f, "68-pt rigid size_px");

  // Low confidence rejected
  FaceSample low = s68;
  low.confidence.assign(68, 0.05f);
  const Geometry g_low = extract_face_geometry(low, TrackingAnchor::WeightedLandmarks);
  check(!g_low.valid, "Low confidence sample rejected");

  // 126-point synthetic face
  FaceSample s126{};
  s126.valid = true;
  s126.quality = 0.9f;
  s126.box_px = {800.0f, 380.0f, 320.0f, 320.0f};
  s126.landmarks_px.assign(126, {960.0f, 540.0f});
  s126.confidence.assign(126, 0.9f);
  s126.landmarks_px[64] = {900.0f, 520.0f};
  s126.landmarks_px[68] = {935.0f, 520.0f};
  s126.landmarks_px[81] = {985.0f, 520.0f};
  s126.landmarks_px[85] = {1020.0f, 520.0f};
  s126.landmarks_px[51] = {960.0f, 520.0f};
  s126.landmarks_px[52] = {960.0f, 530.0f};
  s126.landmarks_px[53] = {960.0f, 540.0f};
  s126.landmarks_px[54] = {960.0f, 550.0f};
  const Geometry g126 = extract_face_geometry(s126, TrackingAnchor::EyeMidpoint);
  check(g126.valid && near(g126.anchor_px.x, 960.0f, 0.01f) &&
            near(g126.anchor_px.y, 520.0f, 0.01f),
        "126-pt EyeMidpoint anchor");
  check(near(g126.anchor_confidence, 0.9f, 1e-4f), "Anchor confidence computed");
}

void test_regression_defaults_and_diagnostics() {
  FilterSettings s{};
  check(s.lock_position == true, "Req default: position lock enabled");
  check(s.tracking_mode == TrackingMode::HardLock, "Req default: Hard Lock");
  check(s.processing_mode == "same_frame", "Req default: same_frame");
  check(near(s.zoom, 1.0f, 1e-6f), "Req default: 1.0x zoom");
  check(s.edge_handling == EdgeHandling::Transparent, "Req default: Transparent borders");
  check(near(s.target_x, 0.5f, 1e-6f) && near(s.target_y, 0.5f, 1e-6f),
        "Req default: target 0.5/0.5");
  check(s.detection_interval == 1, "Req default: detection every frame");
  check(near(s.smoothing, 0.0f, 1e-6f) && near(s.deadzone, 0.0f, 1e-6f),
        "Req default: no smoothing, no deadzone");
  check(s.debug_overlay == false, "Req default: debug_overlay off");
  check(s.diagnostic_mode == DiagnosticMode::FullStabilization,
        "Req default: FullStabilization");

  // Forced +200 px horizontal translation inverse shader check
  Transform t_forced = compute_baseline_transform(1920, 1080, 1920, 1080, s);
  t_forced.translation.x = 200.0f;
  t_forced.inv_offset.x = -200.0f;
  const Vec2 out_pt = apply_forward(t_forced, {500.0f, 300.0f});
  check(near(out_pt.x, 700.0f, 0.01f) && near(out_pt.y, 300.0f, 0.01f),
        "Forced +200px forward");
  const Vec2 src_pt = apply_inverse(t_forced, out_pt);
  check(near(src_pt.x, 500.0f, 0.01f) && near(src_pt.y, 300.0f, 0.01f),
        "Forced +200px inverse shader mapping");

  // Detection failure fallback: MotionController holds then returns cleanly without NaN
  MotionController mc;
  mc.update(1, 100'000'000LL, 1920, 1080, true, {800.0f, 400.0f}, 1.0f, 0.0f, s);
  auto held = mc.update(1, 200'000'000LL, 1920, 1080, false, {}, 1.0f, 0.0f, s);
  check(held.state == TrackingState::Holding && std::isfinite(held.anchor_px.x) &&
            near(held.anchor_px.x, 800.0f, 0.01f),
        "Detection failure holds finite anchor");
}

Quaternion euler_to_quat_opengl(float yaw_rad, float pitch_rad, float roll_screen_rad) {
  // OpenGL: yaw around +Y, pitch around +X, screen clockwise roll = -roll around +Z
  const float cy = std::cos(yaw_rad * 0.5f), sy = std::sin(yaw_rad * 0.5f);
  const float cp = std::cos(pitch_rad * 0.5f), sp = std::sin(pitch_rad * 0.5f);
  const float cr = std::cos(-roll_screen_rad * 0.5f), sr = std::sin(-roll_screen_rad * 0.5f);
  // q = q_yaw * q_pitch * q_roll
  auto mul = [](Quaternion a, Quaternion b) -> Quaternion {
    return {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    };
  };
  const Quaternion qy{0.0f, sy, 0.0f, cy};
  const Quaternion qp{sp, 0.0f, 0.0f, cp};
  const Quaternion qr{0.0f, 0.0f, sr, cr};
  return mul(mul(qy, qp), qr);
}

FaceSample make_synthetic_3d_sample(float yaw_deg,
                                    float pitch_deg,
                                    float roll_deg,
                                    float true_scale_px,
                                    Vec2 center_px = {960.0f, 540.0f},
                                    float noise_px = 0.0f,
                                    std::mt19937* rng = nullptr) {
  constexpr float kDegToRad = std::numbers::pi_v<float> / 180.0f;
  const Quaternion q =
      euler_to_quat_opengl(yaw_deg * kDegToRad, pitch_deg * kDegToRad, roll_deg * kDegToRad);
  const PoseAngles pa = extract_pose_angles(q);

  struct Vec3 { float x, y, z; };
  constexpr std::array<Vec3, 10> kPts3D = {{
      {-0.50f,  0.00f, -0.18f},
      {-0.20f,  0.00f, -0.12f},
      { 0.20f,  0.00f, -0.12f},
      { 0.50f,  0.00f, -0.18f},
      { 0.00f,  0.00f, -0.05f},
      { 0.00f, -0.13f,  0.04f},
      { 0.00f, -0.26f,  0.14f},
      { 0.00f, -0.37f,  0.25f},
      {-0.14f, -0.42f,  0.05f},
      { 0.14f, -0.42f,  0.05f},
  }};
  constexpr std::array<size_t, 10> kIdx68 = {36, 39, 42, 45, 27, 28, 29, 30, 31, 35};

  FaceSample sample{};
  sample.valid = true;
  sample.quality = 0.9f;
  sample.pose = q;
  sample.box_px = {center_px.x - true_scale_px, center_px.y - true_scale_px,
                   true_scale_px * 2.0f, true_scale_px * 2.0f};
  sample.landmarks_px.assign(68, center_px);
  sample.confidence.assign(68, 0.9f);

  std::normal_distribution<float> nd(0.0f, noise_px > 0.0f ? noise_px : 1e-6f);
  const auto& R = pa.rot_col_major;
  for (size_t i = 0; i < 10; ++i) {
    const float rx = R[0] * kPts3D[i].x + R[3] * kPts3D[i].y + R[6] * kPts3D[i].z;
    const float ry = R[1] * kPts3D[i].x + R[4] * kPts3D[i].y + R[7] * kPts3D[i].z;
    const float nx = (noise_px > 0.0f && rng) ? nd(*rng) : 0.0f;
    const float ny = (noise_px > 0.0f && rng) ? nd(*rng) : 0.0f;
    sample.landmarks_px[kIdx68[i]] = {
        center_px.x + true_scale_px * rx + nx,
        center_px.y - true_scale_px * ry + ny,
    };
  }
  return sample;
}

void test_pose_aware_scale_and_roll_invariance() {
  const float base_scale_px = 140.0f;
  const FaceSample ref_s = make_synthetic_3d_sample(0.0f, 0.0f, 0.0f, base_scale_px);
  const Geometry ref_g = extract_face_geometry(ref_s, TrackingAnchor::WeightedLandmarks);
  check(ref_g.valid && ref_g.scale_valid && ref_g.rotation_valid, "Ref 3D geometry valid");

  // 1. Yaw invariance (-45..+45 deg) with smoothing completely OFF
  for (float yaw : {-45.0f, -30.0f, -15.0f, 0.0f, 15.0f, 30.0f, 45.0f}) {
    const FaceSample s = make_synthetic_3d_sample(yaw, 0.0f, 0.0f, base_scale_px);
    const Geometry g = extract_face_geometry(s, TrackingAnchor::WeightedLandmarks);
    const float rel_err = std::abs(g.size_px - ref_g.size_px) / ref_g.size_px;
    check(g.scale_valid && rel_err < 0.02f,
          "Yaw " + std::to_string(static_cast<int>(yaw)) + " deg scale invariance < 2%");
    check(g.rotation_valid && std::abs(g.roll_rad) < 0.01f,
          "Pure yaw " + std::to_string(static_cast<int>(yaw)) + " deg roll ~0");
  }

  // 2. Pitch invariance (-30..+30 deg)
  for (float pitch : {-30.0f, -15.0f, 15.0f, 30.0f}) {
    const FaceSample s = make_synthetic_3d_sample(0.0f, pitch, 0.0f, base_scale_px);
    const Geometry g = extract_face_geometry(s, TrackingAnchor::WeightedLandmarks);
    const float rel_err = std::abs(g.size_px - ref_g.size_px) / ref_g.size_px;
    check(g.scale_valid && rel_err < 0.02f,
          "Pitch " + std::to_string(static_cast<int>(pitch)) + " deg scale invariance < 2%");
    check(g.rotation_valid && std::abs(g.roll_rad) < 0.01f,
          "Pure pitch roll ~0");
  }

  // 3. Genuine depth change (0.7x and 1.5x)
  ScaleLockController scl;
  FilterSettings fs{};
  fs.lock_scale = true;
  scl.update(ref_g, fs, 1.0f, 1080);
  const Geometry g_close = extract_face_geometry(
      make_synthetic_3d_sample(25.0f, 0.0f, 0.0f, base_scale_px * 1.5f),
      TrackingAnchor::WeightedLandmarks);
  const auto res_close = scl.update(g_close, fs, 1.0f, 1080);
  check(res_close.valid && near(res_close.correction, 1.0f / 1.5f, 0.02f),
        "Depth 1.5x closer -> zoom out ~0.667x even at 25 deg yaw");

  // 4. Extreme yaw > 65 deg triggers scale hold without resetting to 1.0
  const Geometry g_ext = extract_face_geometry(
      make_synthetic_3d_sample(72.0f, 0.0f, 0.0f, base_scale_px),
      TrackingAnchor::WeightedLandmarks);
  const auto res_ext = scl.update(g_ext, fs, 1.0f, 1080);
  check(!res_ext.valid && res_ext.held && near(res_ext.correction, 1.0f / 1.5f, 0.02f),
        "Extreme yaw > 65 deg holds last reliable scale");
}

void test_smoothing_and_settings_integration() {
  // 1. Diagnostic fixed 0.1 Hz at 60 FPS -> alpha ~ 0.01036
  LowPassFilter1D lp;
  const float dt60 = 1.0f / 60.0f;
  lp.filter(0.0f, dt60, 0.1f);
  float alpha_measured = 0.0f;
  const float out1 = lp.filter(100.0f, dt60, 0.1f, &alpha_measured);
  check(near(alpha_measured, 0.01036f, 0.001f), "0.1 Hz at 60 FPS alpha ~ 0.01036");
  check(out1 > 0.5f && out1 < 2.0f, "0.1 Hz step response strongly smoothed");

  // 2. HardLock + explicit FixedDiagnostic01Hz must NOT bypass smoothing, and reaches Transform
  FilterSettings s_diag{};
  s_diag.tracking_mode = TrackingMode::HardLock;
  s_diag.smoothing_algorithm = SmoothingAlgorithm::FixedDiagnostic01Hz;
  MotionController mc;
  mc.update(1, 0, 1920, 1080, true, {960.0f, 540.0f}, 1.0f, 0.0f, s_diag);
  const auto mo = mc.update(1, 16'666'667LL, 1920, 1080, true, {1260.0f, 540.0f}, 1.0f, 0.0f, s_diag);
  check(mo.anchor_px.x < 970.0f, "0.1 Hz diagnostic smoothing strongly damps 300px step");
  const Transform tf = compute_transform(1920, 1080, 1920, 1080, s_diag, mo.anchor_px,
                                         mo.has_valid_pose, mo.scale_correction, false,
                                         mo.theta_rad, false);
  check(std::abs(tf.translation.x) < 10.0f && std::abs(tf.inv_offset.x) < 10.0f,
        "Filtered anchor reaches final Transform and shader inv_offset");

  // 3. Stationary jitter reduction & benchmark (Balanced Lock preset)
  FilterSettings s_bal{};
  s_bal.lock_position = true;
  s_bal.lock_scale = true;
  s_bal.lock_rotation = true;
  s_bal.smoothing_algorithm = SmoothingAlgorithm::OneEuro;
  s_bal.adaptive_smoothing = true;
  s_bal.position_smoothing = 0.20f;
  s_bal.scale_smoothing = 0.65f;
  s_bal.rotation_smoothing = 0.60f;
  s_bal.motion_responsiveness = 0.85f;

  MotionController mc_raw, mc_filt;
  FilterSettings s_raw = s_bal;
  s_raw.smoothing_algorithm = SmoothingAlgorithm::None;
  ScaleLockController scl;
  RollLockController rol;

  std::mt19937 rng(123);
  std::normal_distribution<float> rot_noise(0.0f, 0.02f);
  std::vector<Vec2> raw_pos, filt_pos;
  std::vector<float> raw_scl, filt_scl, raw_rot, filt_rot;
  const int N = 240;

  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < N; ++i) {
    const int64_t ts = static_cast<int64_t>(i) * 16'666'667LL;
    FaceSample fsamp = make_synthetic_3d_sample(0.0f, 0.0f, 0.0f, 140.0f, {960.0f, 540.0f}, 2.0f, &rng);
    Geometry g = extract_face_geometry(fsamp, TrackingAnchor::WeightedLandmarks);
    g.roll_rad += rot_noise(rng);
    const auto sr = scl.update(g, s_bal, 1.0f, 1080);
    const auto rr = rol.update(g, s_bal);

    const auto mr = mc_raw.update(1, ts, 1920, 1080, g.position_valid, g.anchor_px,
                                  sr.valid, sr.correction, rr.valid, rr.theta_rad, s_raw);
    const auto mf = mc_filt.update(1, ts, 1920, 1080, g.position_valid, g.anchor_px,
                                   sr.valid, sr.correction, rr.valid, rr.theta_rad, s_bal);
    if (i >= 30) {
      raw_pos.push_back(mr.anchor_px);
      filt_pos.push_back(mf.anchor_px);
      raw_scl.push_back(mr.scale_correction);
      filt_scl.push_back(mf.scale_correction);
      raw_rot.push_back(mr.theta_rad);
      filt_rot.push_back(mf.theta_rad);
    }
  }
  const double us_per_frame =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;

  auto stddev_2d = [](const std::vector<Vec2>& v) {
    Vec2 mean{};
    for (auto p : v) { mean.x += p.x; mean.y += p.y; }
    mean.x /= static_cast<float>(v.size());
    mean.y /= static_cast<float>(v.size());
    double sq = 0.0;
    for (auto p : v) { sq += std::pow(p.x - mean.x, 2) + std::pow(p.y - mean.y, 2); }
    return std::sqrt(sq / static_cast<double>(v.size()));
  };
  auto stddev_1d = [](const std::vector<float>& v) {
    double mean = 0.0;
    for (float x : v) mean += x;
    mean /= static_cast<double>(v.size());
    double sq = 0.0;
    for (float x : v) sq += std::pow(x - mean, 2);
    return std::sqrt(sq / static_cast<double>(v.size()));
  };

  const double pos_red = 1.0 - stddev_2d(filt_pos) / std::max(stddev_2d(raw_pos), 1e-12);
  const double scl_red = 1.0 - stddev_1d(filt_scl) / std::max(stddev_1d(raw_scl), 1e-12);
  const double rot_red = 1.0 - stddev_1d(filt_rot) / std::max(stddev_1d(raw_rot), 1e-12);
  std::cout << "[BENCH] Balanced Lock jitter reduction: pos=" << (pos_red * 100.0)
            << "% scale=" << (scl_red * 100.0) << "% rot=" << (rot_red * 100.0)
            << "% | overhead=" << (us_per_frame * 0.5) << " us/frame\n";
  check(pos_red >= 0.50, "Balanced Lock reduces position jitter >= 50%");
  check(scl_red >= 0.75, "Balanced Lock reduces scale jitter >= 75%");
  check(rot_red >= 0.75, "Balanced Lock reduces rotation jitter >= 75%");
  check((us_per_frame * 0.5) < 200.0, "Geometry + filter overhead < 0.2 ms");
}

void test_horizontal_mirroring() {
  FilterSettings def{};
  check(def.mirror_horizontal == false, "Default mirror_horizontal is false");

  const uint32_t W = 1920, H = 1080;
  const Vec2 anchor{700.0f, 400.0f};

  // 1. Unmirrored vs mirrored at centered target (0.5, 0.5)
  FilterSettings s_unmirrored{};
  s_unmirrored.mirror_horizontal = false;
  const Transform t_un = compute_transform(W, H, W, H, s_unmirrored, anchor, true, 1.0f, false, 0.0f, false);

  FilterSettings s_mirrored = s_unmirrored;
  s_mirrored.mirror_horizontal = true;
  const Transform t_mir = compute_transform(W, H, W, H, s_mirrored, anchor, true, 1.0f, false, 0.0f, false);

  // Anchor stays at (960, 540), +dx flips to -dx, +dy stays +dy
  const Vec2 out_anchor = apply_forward(t_mir, anchor);
  check(near(out_anchor.x, 960.0f, 0.01f) && near(out_anchor.y, 540.0f, 0.01f),
        "Mirrored centered anchor remains at (960, 540)");

  const Vec2 pt_offset{anchor.x + 120.0f, anchor.y + 80.0f};
  const Vec2 out_offset = apply_forward(t_mir, pt_offset);
  check(near(out_offset.x, 960.0f - 120.0f, 0.01f) && near(out_offset.y, 540.0f + 80.0f, 0.01f),
        "Mirrored horizontal offset flipped, vertical offset preserved");

  // Inverse roundtrip
  const Vec2 rt = apply_inverse(t_mir, out_offset);
  check(near(rt.x, pt_offset.x, 0.01f) && near(rt.y, pt_offset.y, 0.01f),
        "Mirrored inverse roundtrip");

  // 2. Off-center target (0.25, 0.70) + zoom 1.5x + scale 1.2x + roll 0.25 rad
  s_mirrored.target_x = 0.25f;
  s_mirrored.target_y = 0.70f;
  s_mirrored.zoom = 1.5f;
  s_mirrored.lock_scale = true;
  s_mirrored.lock_rotation = true;
  const Transform t_combo = compute_transform(W, H, W, H, s_mirrored, anchor, true, 1.2f, false, 0.25f, false);
  const Vec2 out_combo = apply_forward(t_combo, anchor);
  check(near(out_combo.x, 0.25f * W, 0.02f) && near(out_combo.y, 0.70f * H, 0.02f),
        "Mirrored off-center combined lock pins anchor at target");
  check(!near(t_un.linear.m00, t_mir.linear.m00, 0.1f), "Mirrored matrix differs from unmirrored");

  // 3. Position lock OFF + mirror ON: mirrors around horizontal output center
  FilterSettings s_no_pos = s_mirrored;
  s_no_pos.lock_position = false;
  s_no_pos.lock_scale = false;
  s_no_pos.lock_rotation = false;
  s_no_pos.zoom = 1.0f;
  const Transform t_no_pos = compute_transform(W, H, W, H, s_no_pos, anchor, true, 1.0f, false, 0.0f, false);
  const Vec2 out_no_pos = apply_forward(t_no_pos, anchor);
  check(near(out_no_pos.x, static_cast<float>(W) - anchor.x, 0.01f) &&
            near(out_no_pos.y, anchor.y, 0.01f),
        "Mirrored without position lock reflects around output horizontal center");

  // 4. Clamp to source with mirroring + zoom 2x + rotation 0.25 rad
  FilterSettings s_clamp = s_mirrored;
  s_clamp.zoom = 2.0f;
  s_clamp.edge_handling = EdgeHandling::Clamp;
  const Transform t_clamp = compute_transform(W, H, W, H, s_clamp, {1800.0f, 900.0f}, true, 1.0f, false, 0.25f, false);
  check(t_clamp.valid && !t_clamp.clamp_infeasible, "Mirrored 2x rotated clamp feasible");
  const std::array<Vec2, 4> corners = {
      Vec2{0.0f, 0.0f}, Vec2{1920.0f, 0.0f}, Vec2{0.0f, 1080.0f}, Vec2{1920.0f, 1080.0f}};
  for (const auto& q : corners) {
    const Vec2 p = apply_inverse(t_clamp, q);
    check(p.x >= -0.05f && p.x <= 1920.05f && p.y >= -0.05f && p.y <= 1080.05f,
          "Mirrored clamped inverse corner inside source");
  }

  // 5. Toggling mirror_horizontal does not reset MotionController temporal state
  MotionController mc;
  FilterSettings s_smooth{};
  s_smooth.smoothing_algorithm = SmoothingAlgorithm::OneEuro;
  s_smooth.adaptive_smoothing = true;
  s_smooth.position_smoothing = 0.20f;
  mc.update(1, 0, W, H, true, {700.0f, 400.0f}, 1.0f, 0.0f, s_smooth);
  const auto m1 = mc.update(1, 16'666'667LL, W, H, true, {720.0f, 400.0f}, 1.0f, 0.0f, s_smooth);
  s_smooth.mirror_horizontal = true;
  const auto m2 = mc.update(1, 33'333'334LL, W, H, true, {720.0f, 400.0f}, 1.0f, 0.0f, s_smooth);
  check(m2.reset_count == m1.reset_count && m2.init_count == m1.init_count,
        "Toggling mirror_horizontal does not reset MotionController");
}

void test_responsive_lock_vs_balanced_lock() {
  auto make_balanced = []() {
    FilterSettings s{};
    s.stabilization_preset = StabilizationPreset::BalancedLock;
    s.lock_position = true;
    s.lock_scale = true;
    s.lock_rotation = true;
    s.smoothing_algorithm = SmoothingAlgorithm::OneEuro;
    s.adaptive_smoothing = true;
    s.responsive_motion_boost = false;
    s.position_smoothing = 0.20f;
    s.scale_smoothing = 0.65f;
    s.rotation_smoothing = 0.60f;
    s.motion_responsiveness = 0.85f;
    s.derivative_cutoff_hz = 1.0f;
    return s;
  };
  auto make_responsive = []() {
    FilterSettings s{};
    s.stabilization_preset = StabilizationPreset::ResponsiveLock;
    s.lock_position = true;
    s.lock_scale = true;
    s.lock_rotation = true;
    s.smoothing_algorithm = SmoothingAlgorithm::OneEuro;
    s.adaptive_smoothing = true;
    s.responsive_motion_boost = true;
    s.position_smoothing = 0.20f;
    s.scale_smoothing = 0.65f;
    s.rotation_smoothing = 0.60f;
    s.motion_responsiveness = 1.00f;
    s.derivative_cutoff_hz = 2.0f;
    return s;
  };

  const FilterSettings s_bal = make_balanced();
  const FilterSettings s_res = make_responsive();

  // 1. Stationary jitter comparison
  MotionController mc_bal, mc_res;
  ScaleLockController scl_bal, scl_res;
  RollLockController rol_bal, rol_res;
  std::mt19937 rng(777);
  std::normal_distribution<float> rot_noise(0.0f, 0.02f);

  std::vector<Vec2> bal_pos, res_pos;
  std::vector<float> bal_scl, res_scl, bal_rot, res_rot;
  for (int i = 0; i < 240; ++i) {
    const int64_t ts = static_cast<int64_t>(i) * 16'666'667LL;
    FaceSample fsamp = make_synthetic_3d_sample(0.0f, 0.0f, 0.0f, 140.0f, {960.0f, 540.0f}, 2.0f, &rng);
    Geometry g = extract_face_geometry(fsamp, TrackingAnchor::WeightedLandmarks);
    g.roll_rad += rot_noise(rng);

    const auto sb = scl_bal.update(g, s_bal, 1.0f, 1080);
    const auto rb = rol_bal.update(g, s_bal);
    const auto mb = mc_bal.update(1, ts, 1920, 1080, g.position_valid, g.anchor_px,
                                  sb.valid, sb.correction, rb.valid, rb.theta_rad, s_bal,
                                  g.position_confidence);

    const auto sr = scl_res.update(g, s_res, 1.0f, 1080);
    const auto rr = rol_res.update(g, s_res);
    const auto mr = mc_res.update(1, ts, 1920, 1080, g.position_valid, g.anchor_px,
                                  sr.valid, sr.correction, rr.valid, rr.theta_rad, s_res,
                                  g.position_confidence);

    if (i >= 30) {
      bal_pos.push_back(mb.anchor_px);
      res_pos.push_back(mr.anchor_px);
      bal_scl.push_back(mb.scale_correction);
      res_scl.push_back(mr.scale_correction);
      bal_rot.push_back(mb.theta_rad);
      res_rot.push_back(mr.theta_rad);
    }
  }

  auto stddev_2d = [](const std::vector<Vec2>& v) {
    Vec2 m{};
    for (auto p : v) { m.x += p.x; m.y += p.y; }
    m.x /= static_cast<float>(v.size());
    m.y /= static_cast<float>(v.size());
    double sq = 0.0;
    for (auto p : v) sq += std::pow(p.x - m.x, 2) + std::pow(p.y - m.y, 2);
    return std::sqrt(sq / static_cast<double>(v.size()));
  };
  auto stddev_1d = [](const std::vector<float>& v) {
    double m = 0.0;
    for (float x : v) m += x;
    m /= static_cast<double>(v.size());
    double sq = 0.0;
    for (float x : v) sq += std::pow(x - m, 2);
    return std::sqrt(sq / static_cast<double>(v.size()));
  };

  const double bal_pos_std = stddev_2d(bal_pos);
  const double res_pos_std = stddev_2d(res_pos);
  const double bal_scl_std = stddev_1d(bal_scl);
  const double res_scl_std = stddev_1d(res_scl);
  const double bal_rot_std = stddev_1d(bal_rot);
  const double res_rot_std = stddev_1d(res_rot);

  check(res_pos_std <= bal_pos_std * 1.20,
        "Responsive Lock stationary pos jitter <= 1.20x Balanced Lock");
  check(res_scl_std <= bal_scl_std * 1.10,
        "Responsive Lock stationary scale jitter ~ Balanced Lock");
  check(res_rot_std <= bal_rot_std * 1.10,
        "Responsive Lock stationary rot jitter ~ Balanced Lock");

  // 2. Dynamic sequence: slow ramp, rapid sweep, sinusoid accel/decel, abrupt stop
  mc_bal.reset(2);
  mc_res.reset(2);
  double bal_lag_sq = 0.0, res_lag_sq = 0.0;
  double bal_peak = 0.0, res_peak = 0.0;
  int dyn_count = 0;

  for (int i = 0; i < 180; ++i) {
    const int64_t ts = static_cast<int64_t>(i) * 16'666'667LL;
    Vec2 target{960.0f, 540.0f};
    if (i >= 20 && i < 60) {
      // Slow ramp (150 px/s)
      target.x += static_cast<float>(i - 20) * 2.5f;
    } else if (i >= 60 && i < 90) {
      // Rapid movement (600 px/s)
      target.x = 1060.0f + static_cast<float>(i - 60) * 10.0f;
    } else if (i >= 90 && i < 150) {
      // Sinusoidal accel/decel
      const float ph = static_cast<float>(i - 90) * (2.0f * std::numbers::pi_v<float> / 60.0f);
      target.x = 1360.0f + 160.0f * std::sin(ph);
      target.y = 540.0f + 90.0f * std::cos(ph);
    } else if (i >= 150) {
      // Abrupt stop
      target = {1360.0f, 630.0f};
    }

    const auto mb = mc_bal.update(2, ts, 1920, 1080, true, target, true, 1.0f, true, 0.0f, s_bal, 0.9f);
    const auto mr = mc_res.update(2, ts, 1920, 1080, true, target, true, 1.0f, true, 0.0f, s_res, 0.9f);

    if (i >= 20) {
      const double eb = std::hypot(mb.anchor_px.x - target.x, mb.anchor_px.y - target.y);
      const double er = std::hypot(mr.anchor_px.x - target.x, mr.anchor_px.y - target.y);
      bal_lag_sq += eb * eb;
      res_lag_sq += er * er;
      bal_peak = std::max(bal_peak, eb);
      res_peak = std::max(res_peak, er);
      ++dyn_count;
    }
  }

  const double bal_rms_lag = std::sqrt(bal_lag_sq / dyn_count);
  const double res_rms_lag = std::sqrt(res_lag_sq / dyn_count);
  const double lag_reduction = 1.0 - (res_rms_lag / std::max(bal_rms_lag, 1e-6));

  std::cout << "[BENCH] Responsive vs Balanced: pos_std=(" << res_pos_std << " vs " << bal_pos_std
            << " px), dyn_rms_lag=(" << res_rms_lag << " vs " << bal_rms_lag
            << " px, reduction=" << (lag_reduction * 100.0) << "%), peak=("
            << res_peak << " vs " << bal_peak << " px)\n";
  check(lag_reduction >= 0.50, "Responsive Lock >= 50% dynamic lag reduction vs Balanced Lock");

  // 3. Low-confidence spike does not trigger boost snap
  mc_res.reset(3);
  mc_res.update(3, 0, 1920, 1080, true, {960.0f, 540.0f}, true, 1.0f, true, 0.0f, s_res, 0.9f);
  const auto m_low = mc_res.update(3, 16'666'667LL, 1920, 1080, true, {1010.0f, 540.0f},
                                   true, 1.0f, true, 0.0f, s_res, 0.10f);
  check(m_low.anchor_px.x < 978.0f, "Low-confidence spike does not trigger motion boost snap");
}

FaceSample make_synthetic_68_sample(float yaw_deg,
                                    float pitch_deg,
                                    float roll_deg,
                                    float scale,
                                    Vec2 center,
                                    float speech_open,
                                    float blink_close,
                                    float proportion_perturb,
                                    uint32_t seed,
                                    float noise_std_px,
                                    bool occlude_left_side) {
  constexpr float kDegToRad = std::numbers::pi_v<float> / 180.0f;
  const float yaw = yaw_deg * kDegToRad;
  const float pitch = pitch_deg * kDegToRad;
  const float roll = roll_deg * kDegToRad;

  // Build quaternion matching extract_pose_angles YXZ convention
  const float cy = std::cos(yaw * 0.5f), sy = std::sin(yaw * 0.5f);
  const float cp = std::cos(pitch * 0.5f), sp = std::sin(pitch * 0.5f);
  const float cr = std::cos(roll * 0.5f), sr = std::sin(roll * 0.5f);
  Quaternion q{
      cy * sp * cr + sy * cp * sr,
      sy * cp * cr - cy * sp * sr,
      cy * cp * sr - sy * sp * cr,
      cy * cp * cr + sy * sp * sr,
  };
  const PoseAngles pa = extract_pose_angles(q);
  const auto& R = pa.rot_col_major;

  struct Vec3f { float x, y, z; };
  constexpr std::array<Vec3f, 68> kRef = {{
      {-0.76f,-0.02f,-0.64f},{-0.74f,-0.22f,-0.60f},{-0.71f,-0.42f,-0.54f},{-0.65f,-0.62f,-0.46f},
      {-0.55f,-0.82f,-0.35f},{-0.42f,-0.99f,-0.24f},{-0.27f,-1.12f,-0.14f},{-0.13f,-1.21f,-0.06f},
      { 0.00f,-1.25f,-0.03f},{ 0.13f,-1.21f,-0.06f},{ 0.27f,-1.12f,-0.14f},{ 0.42f,-0.99f,-0.24f},
      { 0.55f,-0.82f,-0.35f},{ 0.65f,-0.62f,-0.46f},{ 0.71f,-0.42f,-0.54f},{ 0.74f,-0.22f,-0.60f},
      { 0.76f,-0.02f,-0.64f},
      {-0.58f, 0.14f,-0.16f},{-0.47f, 0.20f,-0.10f},{-0.35f, 0.22f,-0.06f},{-0.22f, 0.20f,-0.04f},{-0.11f, 0.16f,-0.04f},
      { 0.11f, 0.16f,-0.04f},{ 0.22f, 0.20f,-0.04f},{ 0.35f, 0.22f,-0.06f},{ 0.47f, 0.20f,-0.10f},{ 0.58f, 0.14f,-0.16f},
      { 0.00f, 0.00f,-0.05f},{ 0.00f,-0.13f, 0.04f},{ 0.00f,-0.26f, 0.14f},{ 0.00f,-0.37f, 0.25f},
      {-0.14f,-0.42f, 0.05f},{-0.07f,-0.44f, 0.09f},{ 0.00f,-0.45f, 0.11f},{ 0.07f,-0.44f, 0.09f},{ 0.14f,-0.42f, 0.05f},
      {-0.50f, 0.00f,-0.18f},{-0.40f, 0.05f,-0.13f},{-0.29f, 0.05f,-0.12f},{-0.20f, 0.00f,-0.12f},
      {-0.29f,-0.04f,-0.13f},{-0.40f,-0.04f,-0.14f},
      { 0.20f, 0.00f,-0.12f},{ 0.29f, 0.05f,-0.12f},{ 0.40f, 0.05f,-0.13f},{ 0.50f, 0.00f,-0.18f},
      { 0.40f,-0.04f,-0.14f},{ 0.29f,-0.04f,-0.13f},
      {-0.27f,-0.71f,-0.02f},{-0.16f,-0.66f, 0.05f},{-0.06f,-0.64f, 0.08f},{ 0.00f,-0.65f, 0.09f},
      { 0.06f,-0.64f, 0.08f},{ 0.16f,-0.66f, 0.05f},{ 0.27f,-0.71f,-0.02f},{ 0.17f,-0.79f, 0.02f},
      { 0.07f,-0.82f, 0.05f},{ 0.00f,-0.83f, 0.06f},{-0.07f,-0.82f, 0.05f},{-0.17f,-0.79f, 0.02f},
      {-0.22f,-0.71f, 0.00f},{-0.08f,-0.69f, 0.07f},{ 0.00f,-0.69f, 0.08f},{ 0.08f,-0.69f, 0.07f},
      { 0.22f,-0.71f, 0.00f},{ 0.08f,-0.75f, 0.05f},{ 0.00f,-0.75f, 0.06f},{-0.08f,-0.75f, 0.05f},
  }};

  std::mt19937 rng(seed);
  std::normal_distribution<float> noise(0.0f, noise_std_px);

  FaceSample fs{};
  fs.valid = true;
  fs.detected_faces = 1;
  fs.quality = 0.90f;
  fs.pose = q;
  fs.landmarks_px.resize(68);
  fs.confidence.assign(68, 0.92f);

  float min_x = 1e9f, min_y = 1e9f, max_x = -1e9f, max_y = -1e9f;
  for (size_t i = 0; i < 68; ++i) {
    Vec3f p = kRef[i];
    if (i <= 16) {
      p.y -= proportion_perturb * 0.12f;
      p.x *= (1.0f + proportion_perturb * 0.08f);
    }
    if (i >= 48 && i <= 67) {
      p.y -= proportion_perturb * 0.06f;
    }
    if (speech_open > 0.0f) {
      if ((i >= 55 && i <= 59) || (i >= 65 && i <= 67)) {
        p.y -= 0.22f * speech_open;
      } else if (i >= 5 && i <= 11) {
        p.y -= 0.16f * speech_open;
      }
    }
    if (blink_close > 0.0f) {
      if (i == 37 || i == 38 || i == 43 || i == 44) {
        p.y -= 0.045f * blink_close;
      } else if (i >= 17 && i <= 26) {
        p.y -= 0.040f * blink_close;
      }
    }

    const float rx = R[0] * p.x + R[3] * p.y + R[6] * p.z;
    const float ry = R[1] * p.x + R[4] * p.y + R[7] * p.z;
    // Lower-rigidity landmarks have slightly higher real-world detector jitter
    const float reg_noise_mult = (i >= 48 || i <= 16) ? 1.4f : 1.0f;
    const float px_out = center.x + scale * rx + noise(rng) * reg_noise_mult;
    const float py_out = center.y + scale * (-ry) + noise(rng) * reg_noise_mult;
    fs.landmarks_px[i] = {px_out, py_out};
    min_x = std::min(min_x, px_out);
    min_y = std::min(min_y, py_out);
    max_x = std::max(max_x, px_out);
    max_y = std::max(max_y, py_out);

    if (occlude_left_side && p.x > 0.10f) {
      fs.confidence[i] = 0.02f;
    }
  }
  fs.box_px = {min_x, min_y, max_x - min_x, max_y - min_y};
  return fs;
}

void test_stabilization_geometry_modes_and_benchmarks() {
  // 1. Settings round-trip & preset independence
  for (auto gm : {StabilizationGeometry::Rigid10, StabilizationGeometry::ExtendedRigid,
                  StabilizationGeometry::AdaptiveFullFace, StabilizationGeometry::FullFaceExperimental}) {
    check(parse_stabilization_geometry(to_string(gm)) == gm,
          "StabilizationGeometry string round-trip");
  }
  FilterSettings s_def{};
  check(s_def.stabilization_geometry == StabilizationGeometry::ExtendedRigid,
        "Default StabilizationGeometry is ExtendedRigid");

  constexpr std::array<StabilizationGeometry, 4> kModes = {
      StabilizationGeometry::Rigid10,
      StabilizationGeometry::ExtendedRigid,
      StabilizationGeometry::AdaptiveFullFace,
      StabilizationGeometry::FullFaceExperimental,
  };

  std::cout << "\n[BENCH] === Geometry Estimator Comparison (Smoothing OFF, 68-pt synthetic) ===\n";
  for (auto mode : kModes) {
    // A. Stationary noise (120 frames, 0.8 px detector noise)
    double pos_sq = 0.0, scl_sq = 0.0, rot_sq = 0.0, cpu_ms_sum = 0.0;
    const Geometry ref_g = extract_face_geometry(
        make_synthetic_68_sample(0.0f, 0.0f, 0.0f, 200.0f, {960.0f, 540.0f}, 0.0f, 0.0f, 0.0f, 1, 0.0f, false),
        TrackingAnchor::WeightedLandmarks, 0.15f, mode);
    check(ref_g.valid && ref_g.scale_valid && ref_g.rotation_valid, "Geometry mode valid on frontal frame");

    for (int f = 0; f < 120; ++f) {
      const FaceSample fs = make_synthetic_68_sample(
          0.0f, 0.0f, 0.0f, 200.0f, {960.0f, 540.0f}, 0.0f, 0.0f, 0.0f,
          static_cast<uint32_t>(100 + f), 0.8f, false);
      const Geometry g = extract_face_geometry(fs, TrackingAnchor::WeightedLandmarks, 0.15f, mode);
      const double dp = std::hypot(g.anchor_px.x - ref_g.anchor_px.x, g.anchor_px.y - ref_g.anchor_px.y);
      const double ds = (g.size_px - ref_g.size_px) / ref_g.size_px * 100.0;
      const double dr = (g.roll_rad - ref_g.roll_rad) * (180.0 / std::numbers::pi_v<double>);
      pos_sq += dp * dp;
      scl_sq += ds * ds;
      rot_sq += dr * dr;
      cpu_ms_sum += g.geometry_ms;
    }
    const double pos_rms = std::sqrt(pos_sq / 120.0);
    const double scl_rms = std::sqrt(scl_sq / 120.0);
    const double rot_rms = std::sqrt(rot_sq / 120.0);
    const double avg_us = (cpu_ms_sum / 120.0) * 1000.0;

    // B. Speaking + blinking expression drift (no noise, pure deformation)
    const Geometry g_expr = extract_face_geometry(
        make_synthetic_68_sample(0.0f, 0.0f, 0.0f, 200.0f, {960.0f, 540.0f}, 1.0f, 1.0f, 0.0f, 2, 0.0f, false),
        TrackingAnchor::WeightedLandmarks, 0.15f, mode);
    const double expr_pos_err = std::hypot(g_expr.anchor_px.x - ref_g.anchor_px.x,
                                           g_expr.anchor_px.y - ref_g.anchor_px.y);
    const double expr_scl_err = std::abs(g_expr.size_px - ref_g.size_px) / ref_g.size_px * 100.0;

    // C. Pose-induced scale error at Yaw 45 deg & Pitch 25 deg with perturbed subject proportions (+0.5)
    const Geometry g_base_pert = extract_face_geometry(
        make_synthetic_68_sample(0.0f, 0.0f, 0.0f, 200.0f, {960.0f, 540.0f}, 0.0f, 0.0f, 0.5f, 3, 0.0f, false),
        TrackingAnchor::WeightedLandmarks, 0.15f, mode);
    const Geometry g_yaw45 = extract_face_geometry(
        make_synthetic_68_sample(45.0f, 0.0f, 0.0f, 200.0f, {960.0f, 540.0f}, 0.0f, 0.0f, 0.5f, 4, 0.0f, false),
        TrackingAnchor::WeightedLandmarks, 0.15f, mode);
    const Geometry g_pitch25 = extract_face_geometry(
        make_synthetic_68_sample(0.0f, 25.0f, 0.0f, 200.0f, {960.0f, 540.0f}, 0.0f, 0.0f, 0.5f, 5, 0.0f, false),
        TrackingAnchor::WeightedLandmarks, 0.15f, mode);
    const double yaw_scl_err = std::abs(g_yaw45.size_px - g_base_pert.size_px) / g_base_pert.size_px * 100.0;
    const double pitch_scl_err = std::abs(g_pitch25.size_px - g_base_pert.size_px) / g_base_pert.size_px * 100.0;

    // D. Partial occlusion (left side confidence = 0.02)
    const Geometry g_occ = extract_face_geometry(
        make_synthetic_68_sample(15.0f, 0.0f, 0.0f, 200.0f, {960.0f, 540.0f}, 0.0f, 0.0f, 0.0f, 6, 0.0f, true),
        TrackingAnchor::WeightedLandmarks, 0.15f, mode);

    std::cout << "[BENCH] mode=" << to_string(mode)
              << " eff_lm=" << ref_g.effective_landmarks
              << " rej=" << ref_g.rejected_landmarks
              << " | stat_pos=" << pos_rms << "px stat_scl=" << scl_rms << "% stat_rot=" << rot_rms << "deg"
              << " | expr_pos=" << expr_pos_err << "px expr_scl=" << expr_scl_err << "%"
              << " | yaw45_scl=" << yaw_scl_err << "% pitch25_scl=" << pitch_scl_err << "%"
              << " | occ_valid=" << (g_occ.valid && g_occ.position_valid ? 1 : 0)
              << " | cpu=" << avg_us << "us\n";

    if (mode != StabilizationGeometry::FullFaceExperimental) {
      check(expr_pos_err < 1.5, "Non-experimental geometry resists speech/blink position drift");
      check(expr_scl_err < 2.5, "Non-experimental geometry resists speech/blink scale drift");
      check(yaw_scl_err < 6.0, "Non-experimental geometry preserves yaw=45 scale invariance");
      check(pitch_scl_err < 6.0, "Non-experimental geometry preserves pitch=25 scale invariance");
    }
    check(g_occ.valid && g_occ.position_valid, "Partial occlusion maintains valid position tracking");
  }

  // 2. Stability-vs-Lag trade-off across presets (Rigid10 vs ExtendedRigid vs AdaptiveFullFace)
  std::cout << "[BENCH] === Stability vs Dynamic Lag (Stationary Jitter px / Dynamic RMS Lag px) ===\n";
  for (auto mode : {StabilizationGeometry::Rigid10, StabilizationGeometry::ExtendedRigid,
                    StabilizationGeometry::AdaptiveFullFace}) {
    for (auto preset : {StabilizationPreset::HardLock, StabilizationPreset::ResponsiveLock,
                        StabilizationPreset::BalancedLock, StabilizationPreset::StableLock}) {
      FilterSettings sp{};
      sp.stabilization_preset = preset;
      sp.smoothing_algorithm = (preset == StabilizationPreset::HardLock) ? SmoothingAlgorithm::None
                                                                          : SmoothingAlgorithm::OneEuro;
      sp.adaptive_smoothing = (preset != StabilizationPreset::HardLock);
      sp.responsive_motion_boost = (preset == StabilizationPreset::ResponsiveLock);
      if (preset == StabilizationPreset::ResponsiveLock) {
        sp.position_smoothing = 0.20f; sp.motion_responsiveness = 1.00f;
      } else if (preset == StabilizationPreset::BalancedLock) {
        sp.position_smoothing = 0.20f; sp.motion_responsiveness = 0.85f;
      } else if (preset == StabilizationPreset::StableLock) {
        sp.position_smoothing = 0.40f; sp.motion_responsiveness = 0.75f;
      }

      MotionController mc;
      double stat_sq = 0.0, dyn_sq = 0.0;
      for (int f = 0; f < 90; ++f) {
        const FaceSample fs = make_synthetic_68_sample(
            0.0f, 0.0f, 0.0f, 200.0f, {960.0f, 540.0f}, 0.0f, 0.0f, 0.0f,
            static_cast<uint32_t>(300 + f), 0.8f, false);
        const Geometry g = extract_face_geometry(fs, TrackingAnchor::WeightedLandmarks, 0.15f, mode);
        const auto m = mc.update(1, static_cast<int64_t>(f) * 16'666'667LL, 1920, 1080,
                                 g.position_valid, g.anchor_px, g.scale_valid, 1.0f,
                                 g.rotation_valid, 0.0f, sp, g.position_confidence);
        if (f >= 15) {
          const double e = std::hypot(m.anchor_px.x - 960.0, m.anchor_px.y - 540.0);
          stat_sq += e * e;
        }
      }
      mc.reset(2);
      for (int f = 0; f < 90; ++f) {
        const float cx = 960.0f + ((f >= 15) ? 140.0f * std::sin((f - 15) * 0.12f) : 0.0f);
        const FaceSample fs = make_synthetic_68_sample(
            0.0f, 0.0f, 0.0f, 200.0f, {cx, 540.0f}, 0.0f, 0.0f, 0.0f,
            static_cast<uint32_t>(500 + f), 0.8f, false);
        const Geometry g = extract_face_geometry(fs, TrackingAnchor::WeightedLandmarks, 0.15f, mode);
        const auto m = mc.update(2, static_cast<int64_t>(f) * 16'666'667LL, 1920, 1080,
                                 g.position_valid, g.anchor_px, g.scale_valid, 1.0f,
                                 g.rotation_valid, 0.0f, sp, g.position_confidence);
        if (f >= 15) {
          const double e = std::hypot(m.anchor_px.x - cx, m.anchor_px.y - 540.0);
          dyn_sq += e * e;
        }
      }
      std::cout << "[BENCH]   " << to_string(mode) << " + " << to_string(preset)
                << ": stat_jit=" << std::sqrt(stat_sq / 75.0) << "px"
                << " dyn_lag=" << std::sqrt(dyn_sq / 75.0) << "px\n";
    }
  }
}

void test_fx0_to_fx3_infrastructure_and_math() {
  // 1. Default settings: all FX disabled/neutral
  FilterSettings def{};
  check(!def.fx_reshape_enabled, "FX0: fx_reshape_enabled defaults to false");
  check(def.fx_eye_size == 0.0f && def.fx_nose_size == 0.0f && def.fx_face_width == 0.0f,
        "FX0: all reshaping sliders default to 0");

  // 2. Semantic landmark mapping for both 68-pt and 126-pt models
  const FaceSample fs68 = make_synthetic_68_sample(
      0.0f, 0.0f, 0.0f, 200.0f, {960.0f, 540.0f}, 0.0f, 0.0f, 0.0f, 77, 0.0f, false);
  const SemanticLandmarks sem68 = extract_semantic_landmarks(fs68);
  check(sem68.valid && sem68.right_eye.valid && sem68.left_eye.valid &&
            sem68.nose.valid && sem68.contour.valid,
        "FX0: 68-pt semantic landmark extraction valid");
  check(sem68.right_eye.center.x < sem68.left_eye.center.x,
        "FX0: anatomical right eye is viewer-left on unmirrored image");

  FaceSample fs126{};
  fs126.valid = true;
  fs126.quality = 0.90f;
  fs126.pose = fs68.pose;
  fs126.box_px = fs68.box_px;
  fs126.landmarks_px.assign(126, {0.0f, 0.0f});
  fs126.confidence.assign(126, 0.92f);
  for (size_t i = 0; i < 68; ++i) {
    fs126.landmarks_px[map_canonical_index(i, 126)] = fs68.landmarks_px[i];
  }
  const SemanticLandmarks sem126 = extract_semantic_landmarks(fs126);
  check(sem126.valid && std::abs(sem126.right_eye.center.x - sem68.right_eye.center.x) < 0.01f &&
            std::abs(sem126.nose.center.y - sem68.nose.center.y) < 0.01f,
        "FX0: 126-pt semantic mapping matches 68-pt coordinates");

  // 3. EffectStack bypass when disabled or neutral
  FaceTrackingFrame frame{};
  frame.frame_id = 1;
  frame.source_width = 1920;
  frame.source_height = 1080;
  frame.faces.resize(1);
  frame.faces[0].sample = &fs68;
  frame.faces[0].geometry = extract_face_geometry(fs68, TrackingAnchor::WeightedLandmarks);
  frame.faces[0].semantic = sem68;
  frame.faces[0].landmarks_valid = true;
  frame.faces[0].pose_valid = true;

  EffectStack stack;
  FrameTiming timing{16'666'667LL, 1.0f / 60.0f, 1, 1};
  stack.update(frame, timing, def);
  check(!stack.reshape_params().active, "FX0: EffectStack bypasses when disabled");

  FilterSettings neutral_en = def;
  neutral_en.fx_reshape_enabled = true;
  stack.update(frame, timing, neutral_en);
  check(!stack.reshape_params().active, "FX0: EffectStack bypasses when enabled with 0% sliders");

  // 4. FX1 Eye enlargement vs reduction & independent eye controls
  FilterSettings s_eye = neutral_en;
  s_eye.fx_eye_size = 0.80f;
  stack.update(frame, timing, s_eye);
  const auto& rp_eye = stack.reshape_params();
  check(rp_eye.active && rp_eye.eyes_active && !rp_eye.nose_active && !rp_eye.face_width_active,
        "FX1: Eye enlargement activates eyes only");
  check(rp_eye.right_eye.log_gain_x > 0.20f && rp_eye.left_eye.log_gain_x > 0.20f,
        "FX1: Positive eye size produces positive log gain");

  // Inverse sampling for enlargement must sample closer to eye center
  const Vec2 sample_pt{sem68.right_eye.center.x + 15.0f, sem68.right_eye.center.y};
  const Vec2 inv_enlarge = apply_inverse_reshape_px(sample_pt, rp_eye);
  check((inv_enlarge.x - sem68.right_eye.center.x) < 15.0f &&
            (inv_enlarge.x - sem68.right_eye.center.x) > 0.0f,
        "FX1: Enlargement inverse warp pulls source sample inward monotonically");

  FilterSettings s_eye_ind = neutral_en;
  s_eye_ind.fx_eye_independent = true;
  s_eye_ind.fx_eye_left_size = 0.70f;
  s_eye_ind.fx_eye_right_size = -0.60f;
  stack.reset();
  stack.update(frame, timing, s_eye_ind);
  check(stack.reshape_params().left_eye.log_gain_x > 0.15f &&
            stack.reshape_params().right_eye.log_gain_x < -0.15f,
        "FX1: Independent eye controls support opposite signs");

  // 5. FX2 Nose reshaping (size, width, length)
  FilterSettings s_nose = neutral_en;
  s_nose.fx_nose_width = -0.80f;
  s_nose.fx_nose_length = 0.70f;
  stack.reset();
  stack.update(frame, timing, s_nose);
  const auto& rp_nose = stack.reshape_params();
  check(rp_nose.active && rp_nose.nose_active &&
            rp_nose.nose.log_gain_x < -0.15f && rp_nose.nose.log_gain_y > 0.15f,
        "FX2: Anisotropic nose width (-) and length (+) gains valid");

  // 6. FX3 Face slimming & background preservation + foldover-free Jacobian check
  FilterSettings s_face = neutral_en;
  s_face.fx_face_width = -0.90f;
  s_face.fx_eye_size = 0.70f;
  s_face.fx_nose_size = -0.50f;
  stack.reset();
  stack.update(frame, timing, s_face);
  const auto rp_all = stack.reshape_params();
  check(rp_all.active && rp_all.eyes_active && rp_all.nose_active && rp_all.face_width_active,
        "FX3: Combined FX1 + FX2 + FX3 active simultaneously");

  // Background point far outside face contour must have zero displacement
  const Vec2 bg_pt{150.0f, 150.0f};
  const Vec2 bg_inv = apply_inverse_reshape_px(bg_pt, rp_all);
  check(std::hypot(bg_inv.x - bg_pt.x, bg_inv.y - bg_pt.y) < 1e-4f,
        "FX3: Background pixels outside facial contour have zero distortion");

  // Dense Jacobian determinant check over the face bounding region (must be > 0 everywhere)
  bool foldover = false;
  const float eps = 1.0f;
  for (int y = 380; y <= 820; y += 8) {
    for (int x = 760; x <= 1160; x += 8) {
      const Vec2 p{static_cast<float>(x), static_cast<float>(y)};
      const Vec2 px1 = apply_inverse_reshape_px({p.x + eps, p.y}, rp_all);
      const Vec2 px0 = apply_inverse_reshape_px({p.x - eps, p.y}, rp_all);
      const Vec2 py1 = apply_inverse_reshape_px({p.x, p.y + eps}, rp_all);
      const Vec2 py0 = apply_inverse_reshape_px({p.x, p.y - eps}, rp_all);
      const float dudx = (px1.x - px0.x) / (2.0f * eps);
      const float dudy = (py1.x - py0.x) / (2.0f * eps);
      const float dvdx = (px1.y - px0.y) / (2.0f * eps);
      const float dvdy = (py1.y - py0.y) / (2.0f * eps);
      const float det = dudx * dvdy - dudy * dvdx;
      if (!std::isfinite(det) || det <= 0.05f) {
        foldover = true;
      }
    }
  }
  check(!foldover, "FX1-FX3: Combined inverse warp Jacobian determinant > 0.05 everywhere (no foldover)");

  // 7. Pose attenuation at yaw=55 deg & tracking loss fade
  const FaceSample fs_yaw55 = make_synthetic_68_sample(
      55.0f, 0.0f, 0.0f, 200.0f, {960.0f, 540.0f}, 0.0f, 0.0f, 0.0f, 88, 0.0f, false);
  FaceTrackingFrame f_yaw = frame;
  f_yaw.faces[0].sample = &fs_yaw55;
  f_yaw.faces[0].geometry = extract_face_geometry(fs_yaw55, TrackingAnchor::WeightedLandmarks);
  f_yaw.faces[0].semantic = extract_semantic_landmarks(fs_yaw55);
  stack.reset();
  stack.update(f_yaw, timing, s_face);
  check(std::abs(stack.reshape_params().left_eye.log_gain_x) <
            std::abs(stack.reshape_params().right_eye.log_gain_x),
        "FX1: Far-side occluded eye is attenuated at yaw=55 deg");

  FaceTrackingFrame f_lost = frame;
  f_lost.faces.clear();
  for (int i = 0; i < 15; ++i) {
    stack.update(f_lost, timing, s_face);
  }
  check(std::abs(stack.reshape_params().right_eye.log_gain_x) <
            std::abs(rp_all.right_eye.log_gain_x) * 0.25f,
        "FX0-FX3: Tracking loss smoothly fades deformation");
}

void test_fx4_and_fx5_infrastructure_and_math() {
  // 1. Preset & Quality enum round-trips and defaults
  FilterSettings def{};
  check(!def.beauty_enabled, "FX5: beauty_enabled defaults to false");
  check(def.beauty_preset == BeautyPreset::Neutral && def.beauty_quality == BeautyQuality::Balanced,
        "FX5: defaults are Neutral / Balanced");
  check(def.fx_reshape_preset == ReshapingPreset::Neutral,
        "FX4: fx_reshape_preset defaults to Neutral");
  for (auto rp : {ReshapingPreset::Neutral, ReshapingPreset::Natural, ReshapingPreset::Subtle,
                  ReshapingPreset::Enhanced, ReshapingPreset::Cartoon, ReshapingPreset::Custom}) {
    check(parse_reshaping_preset(to_string(rp)) == rp, "FX4: ReshapingPreset round-trip");
  }
  for (auto bp : {BeautyPreset::Neutral, BeautyPreset::Natural, BeautyPreset::Studio,
                  BeautyPreset::Glamour, BeautyPreset::SoftFocus, BeautyPreset::Custom}) {
    check(parse_beauty_preset(to_string(bp)) == bp, "FX5: BeautyPreset round-trip");
  }
  for (auto bq : {BeautyQuality::Performance, BeautyQuality::Balanced, BeautyQuality::High}) {
    check(parse_beauty_quality(to_string(bq)) == bq, "FX5: BeautyQuality round-trip");
  }

  // 2. FX4 Combined Deformation + Dense Jacobian Check
  const FaceSample fs68 = make_synthetic_68_sample(
      0.0f, 0.0f, 0.0f, 200.0f, {960.0f, 540.0f}, 0.0f, 0.0f, 0.0f, 99, 0.0f, false);
  FaceTrackingFrame frame{};
  frame.frame_id = 1;
  frame.source_width = 1920;
  frame.source_height = 1080;
  frame.faces.resize(1);
  frame.faces[0].sample = &fs68;
  frame.faces[0].geometry = extract_face_geometry(fs68, TrackingAnchor::WeightedLandmarks);
  frame.faces[0].semantic = extract_semantic_landmarks(fs68);
  frame.faces[0].tracking_confidence = fs68.quality;
  frame.faces[0].landmarks_valid = frame.faces[0].semantic.valid;
  frame.faces[0].pose_valid = true;

  FilterSettings s_fx4{};
  s_fx4.fx_reshape_enabled = true;
  s_fx4.fx_eye_size = 0.60f;
  s_fx4.fx_eye_spacing = 0.50f;
  s_fx4.fx_eye_vertical = 0.40f;
  s_fx4.fx_eye_width = 0.40f;
  s_fx4.fx_eye_height = 0.40f;
  s_fx4.fx_eye_tilt = 0.50f;
  s_fx4.fx_nose_size = -0.50f;
  s_fx4.fx_face_width = -0.50f;
  s_fx4.fx_jaw_width = -0.40f;
  s_fx4.fx_chin_length = 0.50f;
  s_fx4.fx_chin_width = -0.40f;
  s_fx4.fx_lip_size = 0.60f;
  s_fx4.fx_lip_thickness = 0.40f;
  s_fx4.fx_mouth_width = -0.30f;
  s_fx4.fx_cheekbone_width = 0.30f;

  EffectStack stack;
  const FrameTiming timing{16'666'667LL, 1.0f / 60.0f, 1, 1};
  stack.update(frame, timing, s_fx4);
  const auto rp4 = stack.reshape_params();
  check(rp4.active && rp4.eyes_active && rp4.nose_active &&
            rp4.face_width_active && rp4.mouth_active && rp4.chin_active,
        "FX4: All FX1-FX4 deformation channels active simultaneously");

  bool foldover = false;
  const float eps = 1.0f;
  for (int y = 380; y <= 840; y += 8) {
    for (int x = 760; x <= 1160; x += 8) {
      const Vec2 p{static_cast<float>(x), static_cast<float>(y)};
      const Vec2 px1 = apply_inverse_reshape_px({p.x + eps, p.y}, rp4);
      const Vec2 px0 = apply_inverse_reshape_px({p.x - eps, p.y}, rp4);
      const Vec2 py1 = apply_inverse_reshape_px({p.x, p.y + eps}, rp4);
      const Vec2 py0 = apply_inverse_reshape_px({p.x, p.y - eps}, rp4);
      const float det = ((px1.x - px0.x) / (2.0f * eps)) * ((py1.y - py0.y) / (2.0f * eps)) -
                        ((py1.x - py0.x) / (2.0f * eps)) * ((px1.y - px0.y) / (2.0f * eps));
      if (!std::isfinite(det) || det <= 0.05f) {
        foldover = true;
      }
    }
  }
  check(!foldover, "FX4: Combined FX1-FX4 Jacobian determinant > 0.05 everywhere (no foldover)");

  // 3. FX5 Mask Geometry & Capability Scheduling
  FilterSettings s_col{};
  s_col.beauty_enabled = true;
  s_col.beauty_skin_brightness = 0.25f;
  stack.reset();
  stack.update(frame, timing, s_col);
  const auto& bp_col = stack.beauty_params();
  check(bp_col.active && bp_col.color_active && !bp_col.smoothing_active && !bp_col.retouch_active,
        "FX5: Color-only beauty skips smoothing ROI pass");
  check(bp_col.masks.valid && bp_col.masks.roi.valid &&
            bp_col.masks.roi.x + bp_col.masks.roi.width <= 1920 &&
            bp_col.masks.roi.y + bp_col.masks.roi.height <= 1080,
        "FX5: Face ROI is valid and clamped inside source bounds");
  check(!bp_col.masks.teeth_region.active,
        "FX5: Teeth whitening region stays inactive when mouth is closed");

  // Open mouth activates teeth region
  const FaceSample fs_open = make_synthetic_68_sample(
      0.0f, 0.0f, 0.0f, 200.0f, {960.0f, 540.0f}, 1.0f, 0.0f, 0.0f, 100, 0.0f, false);
  FaceTrackingFrame frame_open = frame;
  frame_open.faces[0].sample = &fs_open;
  frame_open.faces[0].semantic = extract_semantic_landmarks(fs_open);
  FilterSettings s_all = s_col;
  s_all.beauty_skin_smoothing = 0.50f;
  s_all.beauty_teeth_whitening = 0.50f;
  s_all.beauty_under_eye = 0.40f;
  stack.update(frame_open, timing, s_all);
  const auto& bp_open = stack.beauty_params();
  check(bp_open.active && bp_open.smoothing_active && bp_open.color_active && bp_open.retouch_active,
        "FX5: Full beauty enables smoothing + color + retouching");
  check(bp_open.masks.teeth_region.active && bp_open.masks.right_under_eye.active &&
            bp_open.masks.left_under_eye.active,
        "FX5: Open mouth activates teeth mask and under-eye masks");
}

void test_gpu_backend_settings_and_defaults() {
  const FilterSettings def{};
  check(def.geometry_backend == GeometryBackend::GpuCompute, "default geometry_backend == GpuCompute");
  check(def.geometry_auto_fallback == true, "default geometry_auto_fallback == true");
  check(def.facial_mask_backend == FacialMaskBackend::GpuAtlas, "default facial_mask_backend == GpuAtlas");
  check(def.deformation_backend == DeformationBackend::Auto, "default deformation_backend == Auto");
  check(def.beauty_filter_algorithm == BeautyFilterAlgorithm::EnhancedBilateral, "default beauty_filter_algorithm == EnhancedBilateral");

  check(std::string(to_string(GeometryBackend::GpuCompute)) == "gpu_compute", "to_string GpuCompute");
  check(std::string(to_string(GeometryBackend::CpuCompatibility)) == "cpu", "to_string CpuCompatibility");
  check(parse_geometry_backend("gpu_compute") == GeometryBackend::GpuCompute, "parse gpu_compute");
  check(parse_geometry_backend("cpu") == GeometryBackend::CpuCompatibility, "parse cpu");
  check(parse_geometry_backend("") == GeometryBackend::GpuCompute, "parse empty geometry_backend defaults to gpu_compute");

  check(parse_facial_mask_backend(to_string(FacialMaskBackend::GpuAtlas)) == FacialMaskBackend::GpuAtlas, "roundtrip GpuAtlas");
  check(parse_facial_mask_backend(to_string(FacialMaskBackend::AnalyticalGpu)) == FacialMaskBackend::AnalyticalGpu, "roundtrip AnalyticalGpu");
  check(parse_facial_mask_backend("") == FacialMaskBackend::GpuAtlas, "parse empty mask backend defaults to GpuAtlas");

  check(parse_deformation_backend(to_string(DeformationBackend::Auto)) == DeformationBackend::Auto, "roundtrip DeformationBackend::Auto");
  check(parse_deformation_backend(to_string(DeformationBackend::AnalyticalGpu)) == DeformationBackend::AnalyticalGpu, "roundtrip DeformationBackend::AnalyticalGpu");
  check(parse_deformation_backend(to_string(DeformationBackend::GpuDisplacementMap)) == DeformationBackend::GpuDisplacementMap, "roundtrip DeformationBackend::GpuDisplacementMap");

  check(parse_beauty_filter_algorithm(to_string(BeautyFilterAlgorithm::OriginalBilateral)) == BeautyFilterAlgorithm::OriginalBilateral, "roundtrip OriginalBilateral");
  check(parse_beauty_filter_algorithm(to_string(BeautyFilterAlgorithm::EnhancedBilateral)) == BeautyFilterAlgorithm::EnhancedBilateral, "roundtrip EnhancedBilateral");
  check(parse_beauty_filter_algorithm(to_string(BeautyFilterAlgorithm::GuidedFilter)) == BeautyFilterAlgorithm::GuidedFilter, "roundtrip GuidedFilter");
  check(parse_beauty_filter_algorithm(to_string(BeautyFilterAlgorithm::FastGuidedFilter)) == BeautyFilterAlgorithm::FastGuidedFilter, "roundtrip FastGuidedFilter");
}

void test_factory_defaults_and_reset_system() {
  const FilterSettings& def = factory_default_settings();
  check(def.lock_position == true, "Factory default lock_position=true");
  check(def.lock_scale == true, "Factory default lock_scale=true");
  check(def.lock_rotation == true, "Factory default lock_rotation=true");
  check(def.stabilization_preset == StabilizationPreset::HardLock, "Factory default preset=HardLock");
  check(def.smoothing_algorithm == SmoothingAlgorithm::None, "Factory default smoothing_algorithm=None");
  check(near(def.position_smoothing, 0.0f, 1e-6f), "Factory default position_smoothing=0");
  check(near(def.scale_smoothing, 0.0f, 1e-6f), "Factory default scale_smoothing=0");
  check(near(def.rotation_smoothing, 0.0f, 1e-6f), "Factory default rotation_smoothing=0");
  check(def.landmark_count == 126, "Factory default landmark_count=126");
  check(def.stabilization_geometry == StabilizationGeometry::ExtendedRigid, "Factory default geometry=ExtendedRigid");
  check(def.geometry_backend == GeometryBackend::GpuCompute, "Factory default geometry_backend=GpuCompute");
  check(def.geometry_auto_fallback == true, "Factory default geometry_auto_fallback=true");

  // Unchanged defaults preserved
  check(near(def.zoom, 1.0f, 1e-6f), "Factory default zoom=1.0");
  check(near(def.target_x, 0.5f, 1e-6f) && near(def.target_y, 0.5f, 1e-6f), "Factory default target=0.5/0.5");
  check(def.edge_handling == EdgeHandling::Transparent, "Factory default edge=Transparent");
  check(def.mirror_horizontal == false, "Factory default mirror=false");
  check(near(def.fx_reshape_strength, 1.0f, 1e-6f), "Factory default fx_reshape_strength=1.0");
  check(near(def.beauty_master_strength, 1.0f, 1e-6f), "Factory default beauty_master_strength=1.0");
  check(near(def.beauty_detail_preservation, 1.0f, 1e-6f), "Factory default beauty_detail_preservation=1.0");

  // Hard Lock applies zero intentional smoothing
  {
    FilterSettings hl = def;
    apply_stabilization_preset(hl, StabilizationPreset::HardLock);
    check(hl.smoothing_algorithm == SmoothingAlgorithm::None &&
              near(hl.position_smoothing, 0.0f, 1e-6f) &&
              near(hl.scale_smoothing, 0.0f, 1e-6f) &&
              near(hl.rotation_smoothing, 0.0f, 1e-6f),
          "HardLock preset has zero smoothing");
    MotionController mc;
    const MotionOutput m1 = mc.update(1, 0, 1920, 1080, true, {500.0f, 300.0f}, 1.25f, 0.15f, hl);
    const MotionOutput m2 = mc.update(1, 16666667LL, 1920, 1080, true, {620.0f, 340.0f}, 1.35f, 0.25f, hl);
    (void)m1;
    check(near(m2.anchor_px.x, 620.0f, 1e-3f) && near(m2.anchor_px.y, 340.0f, 1e-3f) &&
              near(m2.scale_correction, 1.35f, 1e-3f) && near(m2.theta_rad, 0.25f, 1e-3f),
          "HardLock default executes zero motion smoothing");
  }

  // Registry uniqueness & coverage
  const auto descs = all_setting_descriptors();
  check(descs.size() == 98, "Registry covers all 98 configurable properties");
  for (size_t i = 0; i < descs.size(); ++i) {
    check(!descs[i].key.empty() && !descs[i].reset_button_id.empty(), "Descriptor non-empty");
    for (size_t j = i + 1; j < descs.size(); ++j) {
      check(descs[i].key != descs[j].key, "Unique setting key");
      check(descs[i].reset_button_id != descs[j].reset_button_id, "Unique reset button id");
    }
  }

  auto make_non_default = []() {
    FilterSettings s{};
    s.maxine_root = "C:/CustomMaxine";
    s.enabled = false;
    s.lock_position = false;
    s.lock_scale = false;
    s.lock_rotation = false;
    apply_stabilization_preset(s, StabilizationPreset::BalancedLock);
    s.adaptive_min_cutoff_hz = 4.5f;
    s.adaptive_beta = 9.0f;
    s.smooth_response_ms = 450;
    s.deadzone = 0.03f;
    s.scale_reference = ScaleReference::CustomFaceSize;
    s.target_face_height = 0.45f;
    s.scale_min_correction = 0.7f;
    s.scale_max_correction = 2.2f;
    s.rotation_reference = RotationReference::CaptureCurrent;
    s.rotation_strength = 0.6f;
    s.rotation_max_degrees = 25.0f;
    s.zoom = 1.8f;
    s.target_x = 0.35f;
    s.target_y = 0.40f;
    s.mirror_horizontal = true;
    s.edge_handling = EdgeHandling::Black;
    s.output_resolution = OutputResolutionPreset::P1080;
    s.output_width = 1280;
    s.output_height = 720;
    s.fx_reshape_enabled = true;
    apply_reshaping_preset(s, ReshapingPreset::Enhanced);
    s.fx_reshape_strength = 0.65f;
    s.fx_eye_independent = true;
    s.fx_eye_left_size = 0.25f;
    s.fx_eye_right_size = -0.15f;
    s.fx_eye_vertical = 0.20f;
    s.fx_lower_face_width = -0.25f;
    s.fx_jaw_shape = 0.20f;
    s.fx_cheekbone_width = 0.15f;
    s.fx_reshape_preset = ReshapingPreset::Custom;
    s.beauty_enabled = true;
    apply_beauty_preset(s, BeautyPreset::Studio);
    s.beauty_quality = BeautyQuality::High;
    s.beauty_filter_algorithm = BeautyFilterAlgorithm::GuidedFilter;
    s.beauty_master_strength = 0.70f;
    s.beauty_skin_warmth = 0.20f;
    s.beauty_skin_saturation = -0.15f;
    s.beauty_teeth_whitening = 0.30f;
    s.beauty_preset = BeautyPreset::Custom;
    s.tracking_anchor = TrackingAnchor::NoseBridge;
    s.detection_resolution = 960;
    s.detection_interval = 3;
    s.landmark_count = 68;
    s.stabilization_geometry = StabilizationGeometry::Rigid10;
    s.temporal_optimization = true;
    s.lost_face_hold_ms = 1200;
    s.lost_face_action = LostFaceAction::HoldForever;
    s.lost_face_return_ms = 600;
    s.geometry_backend = GeometryBackend::CpuCompatibility;
    s.geometry_auto_fallback = false;
    s.facial_mask_backend = FacialMaskBackend::AnalyticalGpu;
    s.deformation_backend = DeformationBackend::GpuDisplacementMap;
    s.multi_person = true;
    s.target_selection = TargetSelection::LargestFace;
    s.max_tracked_people = 6;
    s.diagnostic_mode = DiagnosticMode::LandmarkOverlay;
    s.debug_overlay = true;
    s.performance_logging = true;
    s.diagnostic_csv_export = true;
    return s;
  };

  // Individual reset tests for ALL 96 registered properties
  for (const auto& d : descs) {
    FilterSettings s = make_non_default();
    std::vector<std::string_view> modified;
    check(reset_setting(s, d.key, &modified), std::string("reset_setting succeeds for ") + std::string(d.key));

    // Target property equals factory default
    switch (d.value_type) {
      case SettingValueType::Bool:
        check(get_setting_bool(s, d.key) == get_setting_bool(def, d.key),
              std::string("Individual reset bool ") + std::string(d.key));
        break;
      case SettingValueType::Int:
        check(get_setting_int(s, d.key) == get_setting_int(def, d.key),
              std::string("Individual reset int ") + std::string(d.key));
        break;
      case SettingValueType::FloatPct:
      case SettingValueType::FloatRaw:
        check(std::abs(get_setting_double(s, d.key) - get_setting_double(def, d.key)) < 1e-3,
              std::string("Individual reset float ") + std::string(d.key));
        break;
      case SettingValueType::String:
        check(get_setting_string(s, d.key) == get_setting_string(def, d.key),
              std::string("Individual reset string ") + std::string(d.key));
        break;
    }

    // Unrelated properties remain unchanged (unless same preset domain when resetting preset selector)
    if (!d.is_preset_selector) {
      if (d.key != "zoom") check(near(s.zoom, 1.8f, 1e-4f), "Unrelated zoom preserved");
      if (d.key != "fx_eye_size" && d.group != SettingGroup::FacialReshaping) {
        check(near(s.fx_eye_size, 0.35f, 1e-4f), "Unrelated fx_eye_size preserved");
      }
      if (d.key != "beauty_skin_smoothing") {
        check(near(s.beauty_skin_smoothing, 0.45f, 1e-4f), "Unrelated beauty_skin_smoothing preserved");
      }
      if (d.key != "landmark_count") check(s.landmark_count == 68, "Unrelated landmark_count preserved");
    }
  }

  // Preset bookkeeping: resetting 1 Studio slider -> Custom without resetting other Studio sliders
  {
    FilterSettings s = def;
    s.beauty_enabled = true;
    apply_beauty_preset(s, BeautyPreset::Studio);
    check(s.beauty_preset == BeautyPreset::Studio, "Studio applied");
    check(reset_setting(s, "beauty_skin_smoothing"), "Reset only beauty_skin_smoothing");
    check(near(s.beauty_skin_smoothing, 0.0f, 1e-4f), "Skin smoothing reset to 0");
    check(near(s.beauty_under_eye, 0.30f, 1e-4f), "Other Studio slider beauty_under_eye preserved");
    check(s.beauty_preset == BeautyPreset::Custom, "Beauty preset became Custom");
  }

  // Preset resets restore preset + all preset-owned parameters
  {
    FilterSettings s = make_non_default();
    check(reset_setting(s, "stabilization_preset"), "Reset stabilization_preset");
    check(s.stabilization_preset == StabilizationPreset::HardLock &&
              s.smoothing_algorithm == SmoothingAlgorithm::None &&
              near(s.position_smoothing, 0.0f, 1e-6f),
          "Stabilization preset reset restores HardLock & 0% smoothing");
    check(s.landmark_count == 68, "Stabilization preset reset preserves landmark_count");

    check(reset_setting(s, "fx_reshape_preset"), "Reset fx_reshape_preset");
    check(s.fx_reshape_preset == ReshapingPreset::Neutral &&
              near(s.fx_eye_size, 0.0f, 1e-6f) &&
              near(s.fx_nose_width, 0.0f, 1e-6f),
          "Reshaping preset reset restores Neutral & 0% sliders");
    check(near(s.fx_reshape_strength, 0.65f, 1e-4f), "Reshaping preset reset preserves master strength");

    check(reset_setting(s, "beauty_preset"), "Reset beauty_preset");
    check(s.beauty_preset == BeautyPreset::Neutral &&
              near(s.beauty_skin_smoothing, 0.0f, 1e-6f) &&
              near(s.beauty_detail_preservation, 1.0f, 1e-6f),
          "Beauty preset reset restores Neutral & default texture");
    check(near(s.beauty_master_strength, 0.70f, 1e-4f), "Beauty preset reset preserves master strength");
  }

  // Group resets (all 9 groups)
  for (const auto& g : all_group_reset_descriptors()) {
    FilterSettings s = make_non_default();
    // Explicitly test disabled-group reset for FX & Beauty
    if (g.group == SettingGroup::FacialReshaping) s.fx_reshape_enabled = false;
    if (g.group == SettingGroup::Beauty) s.beauty_enabled = false;
    check(reset_group(s, g.group), "reset_group succeeds");
    for (const auto& d : descs) {
      if (d.group == g.group) {
        check(get_setting_string(s, d.key) == get_setting_string(def, d.key) &&
                  get_setting_bool(s, d.key) == get_setting_bool(def, d.key) &&
                  get_setting_int(s, d.key) == get_setting_int(def, d.key) &&
                  std::abs(get_setting_double(s, d.key) - get_setting_double(def, d.key)) < 1e-3,
              std::string("Group reset restored ") + std::string(d.key));
      } else {
        if (d.key == "zoom" && g.group != SettingGroup::Framing) {
          check(near(s.zoom, 1.8f, 1e-4f), "Group reset preserves unrelated Framing zoom");
        }
        if (d.key == "landmark_count" && g.group != SettingGroup::TrackingAndAI) {
          check(s.landmark_count == 68, "Group reset preserves unrelated Tracking landmark_count");
        }
      }
    }
  }

  // Subgroup resets (all 12 subgroups)
  for (const auto& sg : all_subgroup_reset_descriptors()) {
    FilterSettings s = make_non_default();
    check(reset_subgroup(s, sg.subgroup), "reset_subgroup succeeds");
    for (const auto& d : descs) {
      if (d.subgroup == sg.subgroup) {
        check(get_setting_string(s, d.key) == get_setting_string(def, d.key) &&
                  get_setting_bool(s, d.key) == get_setting_bool(def, d.key) &&
                  get_setting_int(s, d.key) == get_setting_int(def, d.key) &&
                  std::abs(get_setting_double(s, d.key) - get_setting_double(def, d.key)) < 1e-3,
              std::string("Subgroup reset restored ") + std::string(d.key));
      }
    }
    if (sg.subgroup == SettingSubgroup::BeautySkinTexture) {
      check(near(s.beauty_skin_brightness, 0.05f, 1e-4f) || near(s.beauty_skin_warmth, 0.20f, 1e-4f),
            "Skin Texture subgroup reset preserves Skin Tone settings");
    }
  }

  // Level 4: Complete reset
  {
    FilterSettings s = make_non_default();
    reset_all_settings(s);
    for (const auto& d : descs) {
      check(get_setting_string(s, d.key) == get_setting_string(def, d.key) &&
                get_setting_bool(s, d.key) == get_setting_bool(def, d.key) &&
                get_setting_int(s, d.key) == get_setting_int(def, d.key) &&
                std::abs(get_setting_double(s, d.key) - get_setting_double(def, d.key)) < 1e-3,
            std::string("reset_all_settings restored ") + std::string(d.key));
    }
  }

  // Backward compatibility: explicit legacy values preserved
  {
    FilterSettings legacy{};
    legacy.landmark_count = 68;
    legacy.stabilization_geometry = parse_stabilization_geometry("rigid_10");
    legacy.stabilization_preset = parse_stabilization_preset("balanced_lock");
    legacy.lock_scale = false;
    legacy.lock_rotation = false;
    legacy.geometry_backend = parse_geometry_backend("cpu");
    sanitize_settings(legacy);
    check(legacy.landmark_count == 68 &&
              legacy.stabilization_geometry == StabilizationGeometry::Rigid10 &&
              legacy.stabilization_preset == StabilizationPreset::BalancedLock &&
              legacy.lock_scale == false && legacy.lock_rotation == false &&
              legacy.geometry_backend == GeometryBackend::CpuCompatibility,
          "Legacy explicit config values preserved");
    check(reset_setting(legacy, "landmark_count") && legacy.landmark_count == 126,
          "Resetting legacy landmark_count uses new 126-pt default");
    check(reset_setting(legacy, "stabilization_geometry") &&
              legacy.stabilization_geometry == StabilizationGeometry::ExtendedRigid,
          "Resetting legacy geometry uses new ExtendedRigid default");
  }

  // Default-state & tooltip formatting helpers for compact UI icon states
  {
    FilterSettings s = def;
    for (const auto& d : descs) {
      check(is_setting_at_default(s, d.key),
            std::string("is_setting_at_default true at factory default for ") + std::string(d.key));
      check(!format_setting_default_value(d.key).empty(),
            std::string("format_setting_default_value non-empty for ") + std::string(d.key));
    }
    for (const auto& g : all_group_reset_descriptors()) {
      check(is_group_at_default(s, g.group), "is_group_at_default true at factory default");
    }
    for (const auto& sg : all_subgroup_reset_descriptors()) {
      check(is_subgroup_at_default(s, sg.subgroup), "is_subgroup_at_default true at factory default");
    }

    s.fx_eye_size = 0.25f;
    s.fx_reshape_preset = ReshapingPreset::Custom;
    check(!is_setting_at_default(s, "fx_eye_size"), "Modified fx_eye_size detected");
    check(!is_setting_at_default(s, "fx_reshape_preset"), "Preset selector detects modified parameter set");
    check(!is_subgroup_at_default(s, SettingSubgroup::FxEyes), "FxEyes subgroup detected as modified");
    check(!is_group_at_default(s, SettingGroup::FacialReshaping), "FacialReshaping group detected as modified");
    check(is_group_at_default(s, SettingGroup::Beauty), "Beauty group still at default");
  }
}

} // namespace

int main() {
  test_golden_1080p_cases();
  test_property_roundtrip_and_aspect();
  test_clamp_solver();
  test_scale_and_roll_locks();
  test_motion_modes_and_state_machine();
  test_settings_defaults_and_sanitization();
  test_landmark_anchor_and_inference_dims();
  test_regression_defaults_and_diagnostics();
  test_pose_aware_scale_and_roll_invariance();
  test_smoothing_and_settings_integration();
  test_horizontal_mirroring();
  test_responsive_lock_vs_balanced_lock();
  test_stabilization_geometry_modes_and_benchmarks();
  test_fx0_to_fx3_infrastructure_and_math();
  test_fx4_and_fx5_infrastructure_and_math();
  test_gpu_backend_settings_and_defaults();
  test_factory_defaults_and_reset_system();

  if (g_failures > 0) {
    std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
    return 1;
  }
  std::cout << "ALL TESTS PASSED.\n";
  return 0;
}
