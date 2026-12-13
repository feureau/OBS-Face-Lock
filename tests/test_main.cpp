#include "filter/settings.hpp"
#include "tracking/edge-solver.hpp"
#include "tracking/face-geometry.hpp"
#include "tracking/landmark-anchor.hpp"
#include "tracking/motion-filter.hpp"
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
  check(def.lock_position == true && def.lock_scale == false && def.lock_rotation == false,
        "Default lock flags");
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

  if (g_failures > 0) {
    std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
    return 1;
  }
  std::cout << "ALL TESTS PASSED.\n";
  return 0;
}
