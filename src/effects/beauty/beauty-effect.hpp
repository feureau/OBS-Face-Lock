#pragma once

#include "effects/masking/face-mask-geometry.hpp"
#include "tracking/tracking-frame.hpp"
#include "tracking/types.hpp"

namespace face_lock {

struct FilterSettings;

struct BeautyShaderParams {
  bool active = false;
  bool smoothing_active = false;
  bool color_active = false;
  bool retouch_active = false;

  BeautyQuality quality = BeautyQuality::Balanced;
  float skin_smoothing = 0.0f;
  float detail_preservation = 1.0f;
  float blemish_softening = 0.0f;

  float skin_brightness = 0.0f;
  float skin_warmth = 0.0f;
  float skin_saturation = 0.0f;
  float tone_evenness = 0.0f;

  float under_eye = 0.0f;
  float shine_reduction = 0.0f;
  float eye_brightening = 0.0f;
  float teeth_whitening = 0.0f;

  BeautyMaskParams masks{};
  double update_ms = 0.0;
};

class BeautyEffect {
 public:
  TrackingRequirements requirements(const FilterSettings& settings) const;
  void update(const FaceTrackingFrame& tracking,
              const FrameTiming& timing,
              const FilterSettings& settings);
  void reset();

  const BeautyShaderParams& params() const { return params_; }

 private:
  FaceMaskTracker mask_tracker_;
  BeautyShaderParams params_{};
};

} // namespace face_lock
