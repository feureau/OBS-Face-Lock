#pragma once

#include "effects/deformation/eye-deformation.hpp"
#include "effects/deformation/face-width-deformation.hpp"
#include "effects/deformation/nose-deformation.hpp"
#include "effects/effect-interface.hpp"

namespace face_lock {

struct EffectStackDiagnostics {
  bool reshape_active = false;
  bool eyes_active = false;
  bool nose_active = false;
  bool face_width_active = false;
  double update_ms = 0.0;
};

class EffectStack {
 public:
  TrackingRequirements combined_requirements(const FilterSettings& settings,
                                             bool stabilization_needs_tracking) const;

  void update(const FaceTrackingFrame& tracking,
              const FrameTiming& timing,
              const FilterSettings& settings);

  void reset();

  const ReshapeShaderParams& reshape_params() const { return reshape_params_; }
  const EffectStackDiagnostics& diagnostics() const { return diag_; }

 private:
  EyeDeformationEffect eye_effect_;
  NoseDeformationEffect nose_effect_;
  FaceWidthDeformationEffect face_width_effect_;
  ReshapeShaderParams reshape_params_{};
  EffectStackDiagnostics diag_{};
};

// Exact CPU reference implementation matching stabilize.effect's PSStabilizeReshape inverse warp.
Vec2 apply_inverse_reshape_px(Vec2 src_px, const ReshapeShaderParams& params);

} // namespace face_lock
