#pragma once

#include "effects/effect-interface.hpp"

#include <array>

namespace face_lock {

class FaceWidthDeformationEffect final : public IFaceEffect {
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
  float smooth_face_w_ = 0.0f;
  std::array<float, 4> smooth_strength_{};
  std::array<ContourWarpZone, 4> zones_{};
  float smooth_chin_gx_ = 0.0f;
  float smooth_chin_sy_ = 0.0f;
  ChinWarpParams chin_{};
};

} // namespace face_lock
