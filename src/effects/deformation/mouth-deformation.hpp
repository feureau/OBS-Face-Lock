#pragma once

#include "effects/effect-interface.hpp"

namespace face_lock {

class MouthDeformationEffect final : public IFaceEffect {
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
  float smooth_gx_ = 0.0f;
  float smooth_gy_ = 0.0f;
  MouthWarpParams params_{};
};

} // namespace face_lock
