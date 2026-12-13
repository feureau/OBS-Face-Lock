#pragma once

#include "tracking/types.hpp"

#include <array>
#include <cstddef>

namespace face_lock {

// Official NVIDIA 68-point -> 126-point index correspondence
// (verified from third_party/maxine/samples/utils/FeatureVertexName.cpp).
// Anatomical convention (unmirrored image space):
//   - Subject's RIGHT side is on viewer-LEFT  (e.g. right eye 36..41 / 64..71)
//   - Subject's LEFT  side is on viewer-RIGHT (e.g. left  eye 42..47 / 81..88)
constexpr std::array<size_t, 68> kLandmark68To126 = {
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
    33, 34, 35, 36, 37,
    42, 43, 44, 45, 46,
    51, 52, 53, 54, 57, 58, 59, 60, 61,
    64, 65, 67, 68, 69, 71,
    81, 82, 84, 85, 86, 88,
    98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109,
    110, 111, 112, 113, 114, 115, 116, 117,
};

struct SemanticEye {
  Vec2 outer_corner{};
  Vec2 inner_corner{};
  Vec2 upper_outer{};
  Vec2 upper_inner{};
  Vec2 lower_inner{};
  Vec2 lower_outer{};
  Vec2 center{};
  float width_px = 0.0f;
  float confidence = 0.0f;
  bool valid = false;
};

struct SemanticNose {
  Vec2 bridge_top{};
  Vec2 bridge_mid{};
  Vec2 tip{};
  Vec2 right_wing{};
  Vec2 subnasale{};
  Vec2 left_wing{};
  Vec2 center{};
  float width_px = 0.0f;
  float length_px = 0.0f;
  float confidence = 0.0f;
  bool valid = false;
};

struct SemanticContour {
  std::array<Vec2, 17> points{};
  std::array<float, 17> confidences{};
  Vec2 right_cheek_center{};
  Vec2 left_cheek_center{};
  Vec2 right_jaw_center{};
  Vec2 left_jaw_center{};
  Vec2 right_cheekbone{};
  Vec2 left_cheekbone{};
  Vec2 right_jaw_corner{};
  Vec2 left_jaw_corner{};
  Vec2 chin{};
  float confidence = 0.0f;
  bool valid = false;
};

struct SemanticMouth {
  Vec2 right_corner{};
  Vec2 left_corner{};
  Vec2 upper_lip_top{};
  Vec2 lower_lip_bottom{};
  Vec2 upper_lip_center{};
  Vec2 lower_lip_center{};
  Vec2 center{};
  float width_px = 0.0f;
  float height_px = 0.0f;
  float openness_ratio = 0.0f;
  float confidence = 0.0f;
  bool valid = false;
};

struct SemanticBrows {
  Vec2 right_inner{};
  Vec2 right_center{};
  Vec2 right_outer{};
  Vec2 left_inner{};
  Vec2 left_center{};
  Vec2 left_outer{};
  float confidence = 0.0f;
  bool valid = false;
};

struct SemanticLandmarks {
  SemanticEye right_eye{}; // Anatomical right (viewer-left on unmirrored image)
  SemanticEye left_eye{};  // Anatomical left  (viewer-right on unmirrored image)
  SemanticNose nose{};
  SemanticContour contour{};
  SemanticMouth mouth{};
  SemanticBrows brows{};
  bool valid = false;
};

// Maps canonical 68-point index [0..67] to the active sample's landmark array (68 or 126).
inline size_t map_canonical_index(size_t idx68, size_t sample_landmark_count) {
  if (idx68 >= 68) return sample_landmark_count;
  return (sample_landmark_count == 126) ? kLandmark68To126[idx68] : idx68;
}

// Extracts semantic facial regions in source pixel coordinates for 68-pt and 126-pt models.
SemanticLandmarks extract_semantic_landmarks(const FaceSample& sample);

} // namespace face_lock
