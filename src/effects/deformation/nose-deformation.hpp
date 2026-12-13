#pragma once

#include "effects/effect-interface.hpp"

namespace face_lock {

class NoseDeformationEffect final : public IFaceEffect {
 public:
  EffectDescriptor describe() const override;
  TrackingRequirements requirements(const FilterSettings& settings) const override;
  void update(const FaceTrackingFrame& tracking,
              const FrameTiming& timing,
              const FilterSettings& settings) override;
  void contribute_reshape(ReshapeShaderParams& out_params) const override;
  void reset() override;

 private:
  bool initialized_ = false;
  float smooth_rx_ = 0.0f;
  float smooth_ry_ = 0.0f;
  float smooth_gain_x_ = 0.0f;
  float smooth_gain_y_ = 0.0f;
  NoseWarpParams params_{};
};

} // namespace face_lock
