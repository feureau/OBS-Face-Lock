#pragma once

#include "effects/effect-interface.hpp"

namespace face_lock {

class EyeDeformationEffect final : public IFaceEffect {
 public:
  EffectDescriptor describe() const override;
  TrackingRequirements requirements(const FilterSettings& settings) const override;
  void update(const FaceTrackingFrame& tracking,
              const FrameTiming& timing,
              const FilterSettings& settings) override;
  void contribute_reshape(ReshapeShaderParams& out_params) const override;
  void reset() override;

 private:
  struct EyeState {
    bool initialized = false;
    float smooth_rx = 0.0f;
    float smooth_ry = 0.0f;
    float smooth_gx = 0.0f;
    float smooth_gy = 0.0f;
    float smooth_sx = 0.0f;
    float smooth_sy = 0.0f;
    float smooth_tilt = 0.0f;
    EyeWarpParams params{};
  };

  EyeState right_eye_{};
  EyeState left_eye_{};
};

} // namespace face_lock
