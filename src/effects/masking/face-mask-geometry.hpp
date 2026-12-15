#pragma once

#include "tracking/tracking-frame.hpp"
#include "tracking/types.hpp"

#include <cstdint>

namespace face_lock {

struct FaceRoi {
  uint32_t x = 0;
  uint32_t y = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  bool valid = false;
};

struct MaskEllipse {
  Vec2 center_px{};
  Vec2 u_axis{1.0f, 0.0f};
  Vec2 v_axis{0.0f, 1.0f};
  float radius_x = 1.0f;
  float radius_y = 1.0f;
  float strength = 1.0f;
  bool active = false;
};

struct BeautyMaskParams {
  Vec2 face_center_px{};
  Vec2 u_axis{1.0f, 0.0f};
  Vec2 v_axis{0.0f, 1.0f};
  float face_rx = 1.0f;
  float face_ry = 1.0f;

  // Protected exclusions (attenuate skin mask to protect sharp features)
  MaskEllipse right_eye{};
  MaskEllipse left_eye{};
  MaskEllipse right_brow{};
  MaskEllipse left_brow{};
  MaskEllipse mouth{};
  MaskEllipse nostrils{};

  // Localized retouching regions
  MaskEllipse right_under_eye{};
  MaskEllipse left_under_eye{};
  MaskEllipse right_eye_bright{};
  MaskEllipse left_eye_bright{};
  MaskEllipse teeth_region{};

  FaceRoi roi{};
  float tracking_confidence = 0.0f;
  float pose_visibility = 1.0f;
  bool valid = false;
};

class FaceMaskTracker {
 public:
  void reset();
  BeautyMaskParams update(const FaceTrackingFrame& tracking,
                          const FrameTiming& timing,
                          float mask_width = 0.0f,
                          float mask_top = 0.0f);

 private:
  bool initialized_ = false;
  float smooth_rx_ = 0.0f;
  float smooth_ry_ = 0.0f;
  float smooth_fade_ = 0.0f;
  BeautyMaskParams last_valid_{};
};

} // namespace face_lock
