#include "effects/beauty/beauty-effect.hpp"

#include "filter/settings.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace face_lock {
namespace {

bool has_any_beauty_control(const FilterSettings& s) {
  if (!s.beauty_enabled || s.beauty_master_strength <= 0.001f) return false;
  return s.beauty_skin_smoothing > 0.001f ||
         s.beauty_blemish_softening > 0.001f ||
         s.beauty_tone_evenness > 0.001f ||
         std::abs(s.beauty_skin_brightness) > 0.001f ||
         std::abs(s.beauty_skin_warmth) > 0.001f ||
         std::abs(s.beauty_skin_saturation) > 0.001f ||
         s.beauty_under_eye > 0.001f ||
         s.beauty_shine_reduction > 0.001f ||
         s.beauty_eye_brightening > 0.001f ||
         s.beauty_teeth_whitening > 0.001f;
}

} // namespace

TrackingRequirements BeautyEffect::requirements(const FilterSettings& settings) const {
  TrackingRequirements req{};
  if (has_any_beauty_control(settings)) {
    req.need_landmarks = true;
    req.need_pose = true;
  }
  return req;
}

void BeautyEffect::reset() {
  mask_tracker_.reset();
  params_ = {};
}

void BeautyEffect::update(const FaceTrackingFrame& tracking,
                          const FrameTiming& timing,
                          const FilterSettings& settings) {
  const auto t0 = std::chrono::steady_clock::now();
  params_ = {};
  if (!has_any_beauty_control(settings)) {
    return;
  }

  const BeautyMaskParams masks =
      mask_tracker_.update(tracking, timing, settings.beauty_mask_width, settings.beauty_mask_top);
  if (!masks.valid) {
    return;
  }

  const float m = std::clamp(settings.beauty_master_strength, 0.0f, 1.0f) *
                  masks.tracking_confidence * masks.pose_visibility;
  if (m <= 0.01f) {
    return;
  }

  params_.quality = settings.beauty_quality;
  params_.masks = masks;

  params_.skin_smoothing = std::clamp(settings.beauty_skin_smoothing * m, 0.0f, 1.0f);
  params_.detail_preservation = std::clamp(settings.beauty_detail_preservation, 0.0f, 1.0f);
  params_.blemish_softening = std::clamp(settings.beauty_blemish_softening * m, 0.0f, 1.0f);
  params_.tone_evenness = std::clamp(settings.beauty_tone_evenness * m, 0.0f, 1.0f);

  params_.skin_brightness = std::clamp(settings.beauty_skin_brightness * m, -1.0f, 1.0f);
  params_.skin_warmth = std::clamp(settings.beauty_skin_warmth * m, -1.0f, 1.0f);
  params_.skin_saturation = std::clamp(settings.beauty_skin_saturation * m, -1.0f, 1.0f);

  params_.under_eye = std::clamp(settings.beauty_under_eye * m, 0.0f, 1.0f);
  params_.shine_reduction = std::clamp(settings.beauty_shine_reduction * m, 0.0f, 1.0f);
  params_.eye_brightening = std::clamp(settings.beauty_eye_brightening * m, 0.0f, 1.0f);
  params_.teeth_whitening = std::clamp(settings.beauty_teeth_whitening * m, 0.0f, 1.0f);

  // Capability scheduling: only run ROI bilateral smoothing passes when texture/evenness requires them
  params_.smoothing_active = (params_.skin_smoothing > 0.005f) ||
                             (params_.blemish_softening > 0.005f) ||
                             (params_.tone_evenness > 0.005f);
  params_.color_active = (std::abs(params_.skin_brightness) > 0.005f) ||
                         (std::abs(params_.skin_warmth) > 0.005f) ||
                         (std::abs(params_.skin_saturation) > 0.005f) ||
                         (params_.shine_reduction > 0.005f);
  params_.retouch_active = (params_.under_eye > 0.005f) ||
                           (params_.eye_brightening > 0.005f) ||
                           (params_.teeth_whitening > 0.005f);
  params_.active = params_.smoothing_active || params_.color_active || params_.retouch_active;
  params_.update_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace face_lock
