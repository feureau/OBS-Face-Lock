#pragma once

#include "maxine/sdk-loader.hpp"
#include "tracking/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace face_lock {

class LandmarkTracker {
public:
  LandmarkTracker() = default;
  ~LandmarkTracker();

  LandmarkTracker(const LandmarkTracker&) = delete;
  LandmarkTracker& operator=(const LandmarkTracker&) = delete;

  bool ensure_initialized(const MaxineSdkLoader& loader,
                          int landmark_count,
                          bool temporal_opt,
                          std::string* error_out = nullptr,
                          bool enable_face_mesh = false);

  bool run(NvCVImage* gpu_bgr_image,
           uint32_t src_w,
           uint32_t src_h,
           FrameKey frame_key,
           int64_t timestamp_ns,
           FaceSample& out_sample,
           std::string* error_out = nullptr);

  CUstream stream() const { return stream_; }
  bool is_initialized() const { return initialized_; }
  bool is_face_mesh_active() const { return using_face_mesh_; }
  NvCV_Status last_status() const { return last_status_; }
  const std::string& last_error() const { return last_error_; }
  void release();

private:
  const MaxineSdkLoader* loader_ = nullptr;
  CUstream stream_ = nullptr;
  NvAR_FeatureHandle handle_ = nullptr;

  bool initialized_ = false;
  int configured_landmarks_ = 68;
  bool configured_temporal_ = false;
  bool configured_face_mesh_ = false;
  bool using_face_mesh_ = false;
  unsigned int actual_landmarks_ = 0;
  unsigned int actual_confidences_ = 0;

  NvCVImage* bound_input_ = nullptr;
  unsigned int bound_w_ = 0;
  unsigned int bound_h_ = 0;
  unsigned int bound_mesh_w_ = 0;
  unsigned int bound_mesh_h_ = 0;

  std::vector<NvAR_Point2f> landmarks_raw_;
  std::vector<float> confidences_raw_;
  std::vector<NvAR_Quaternion> poses_raw_;
  std::vector<NvAR_Rect> bboxes_raw_;
  NvAR_BBoxes bboxes_out_{};

  NvAR_FaceMesh face_mesh_out_{};
  NvAR_RenderingParams rendering_params_out_{};
  std::vector<NvAR_Vector3f> mesh_vertices_raw_;
  std::vector<NvAR_Vector3u16> mesh_triangles_raw_;
  std::vector<float> shape_eigenvalues_raw_;
  std::vector<float> expression_coeffs_raw_;

  NvCV_Status last_status_ = NVCV_SUCCESS;
  std::string last_error_;
};

} // namespace face_lock
