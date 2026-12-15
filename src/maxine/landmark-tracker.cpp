#include "maxine/landmark-tracker.hpp"

#include <algorithm>
#include <cmath>

namespace face_lock {

LandmarkTracker::~LandmarkTracker() {
  release();
}

void LandmarkTracker::release() {
  if (loader_ && loader_->capabilities().available) {
    const auto& api = loader_->api();
    if (handle_ && api.Destroy) {
      api.Destroy(handle_);
    }
    if (stream_ && api.CudaStreamDestroy) {
      api.CudaStreamDestroy(stream_);
    }
  }
  handle_ = nullptr;
  stream_ = nullptr;
  initialized_ = false;
  using_face_mesh_ = false;
  bound_input_ = nullptr;
  bound_w_ = 0;
  bound_h_ = 0;
  bound_mesh_w_ = 0;
  bound_mesh_h_ = 0;
  landmarks_raw_.clear();
  confidences_raw_.clear();
  poses_raw_.clear();
  bboxes_raw_.clear();
  bboxes_out_ = {};
  face_mesh_out_ = {};
  rendering_params_out_ = {};
  mesh_vertices_raw_.clear();
  mesh_triangles_raw_.clear();
  shape_eigenvalues_raw_.clear();
  expression_coeffs_raw_.clear();
  loader_ = nullptr;
}

bool LandmarkTracker::ensure_initialized(const MaxineSdkLoader& loader,
                                         int landmark_count,
                                         bool temporal_opt,
                                         std::string* error_out,
                                         bool enable_face_mesh) {
  if (!loader.capabilities().available) {
    if (error_out) *error_out = loader.capabilities().status_message;
    return false;
  }

  const int req_lm = (landmark_count == 126) ? 126 : 68;
  if (initialized_ && loader_ == &loader && configured_landmarks_ == req_lm &&
      configured_temporal_ == temporal_opt && configured_face_mesh_ == enable_face_mesh) {
    return true;
  }

  release();
  loader_ = &loader;
  const auto& api = loader.api();
  const auto& caps = loader.capabilities();

  NvCV_Status st = api.CudaStreamCreate(&stream_);
  if (st != NVCV_SUCCESS) {
    if (error_out) *error_out = "NvAR_CudaStreamCreate failed: " + loader.format_error(st);
    release();
    return false;
  }

  const unsigned int temporal_flags =
      temporal_opt ? (NVAR_TEMPORAL_FILTER_FACE_BOX | NVAR_TEMPORAL_FILTER_FACIAL_LANDMARKS |
                      NVAR_TEMPORAL_FILTER_FACE_ROTATIONAL_POSE)
                   : 0u;

  if (enable_face_mesh) {
    NvCV_Status mesh_st = api.Create(NvAR_Feature_Face3DReconstruction, &handle_);
    bool mesh_ok = (mesh_st == NVCV_SUCCESS);
    if (mesh_ok) {
      mesh_ok =
          api.SetString(handle_, NvAR_Parameter_Config(ModelDir), caps.model_dir.c_str()) == NVCV_SUCCESS &&
          api.SetCudaStream(handle_, NvAR_Parameter_Config(CUDAStream), stream_) == NVCV_SUCCESS &&
          api.SetU32(handle_, NvAR_Parameter_Config(Temporal), temporal_flags) == NVCV_SUCCESS &&
          api.SetU32(handle_, NvAR_Parameter_Config(Landmarks_Size), static_cast<unsigned int>(req_lm)) == NVCV_SUCCESS &&
          api.SetU32(handle_, NvAR_Parameter_Config(Mode), 0u) == NVCV_SUCCESS;
      if (mesh_ok) {
        mesh_st = api.Load(handle_);
        mesh_ok = (mesh_st == NVCV_SUCCESS);
      }
    }
    if (mesh_ok) {
      unsigned int num_verts = 0, num_tris = 0, out_kpts = static_cast<unsigned int>(req_lm);
      unsigned int shape_cnt = 0, expr_cnt = 0;
      mesh_ok =
          api.GetU32(handle_, NvAR_Parameter_Config(VertexCount), &num_verts) == NVCV_SUCCESS &&
          api.GetU32(handle_, NvAR_Parameter_Config(TriangleCount), &num_tris) == NVCV_SUCCESS &&
          num_verts > 0 && num_tris > 0;
      (void)api.GetU32(handle_, NvAR_Parameter_Config(Landmarks_Size), &out_kpts);
      (void)api.GetU32(handle_, NvAR_Parameter_Config(ShapeEigenValueCount), &shape_cnt);
      (void)api.GetU32(handle_, NvAR_Parameter_Config(ExpressionCount), &expr_cnt);

      if (mesh_ok) {
        actual_landmarks_ = out_kpts;
        actual_confidences_ = out_kpts;
        landmarks_raw_.assign(actual_landmarks_, {0.0f, 0.0f});
        confidences_raw_.assign(actual_confidences_, 0.0f);
        poses_raw_.assign(1, {0.0f, 0.0f, 0.0f, 1.0f});
        bboxes_raw_.assign(1, {0.0f, 0.0f, 0.0f, 0.0f});
        bboxes_out_.boxes = bboxes_raw_.data();
        bboxes_out_.max_boxes = 1u;
        bboxes_out_.num_boxes = 0;

        mesh_vertices_raw_.assign(num_verts, NvAR_Vector3f{0.0f, 0.0f, 0.0f});
        mesh_triangles_raw_.assign(num_tris, NvAR_Vector3u16{0, 0, 0});
        face_mesh_out_.vertices = mesh_vertices_raw_.data();
        face_mesh_out_.num_vertices = num_verts;
        face_mesh_out_.tvi = mesh_triangles_raw_.data();
        face_mesh_out_.num_triangles = num_tris;
        rendering_params_out_ = {};

        mesh_ok =
            api.SetObject(handle_, NvAR_Parameter_Output(Landmarks), landmarks_raw_.data(),
                          sizeof(NvAR_Point2f)) == NVCV_SUCCESS &&
            api.SetObject(handle_, NvAR_Parameter_Output(Pose), poses_raw_.data(),
                          sizeof(NvAR_Quaternion)) == NVCV_SUCCESS &&
            api.SetF32Array(handle_, NvAR_Parameter_Output(LandmarksConfidence),
                            confidences_raw_.data(), static_cast<int>(actual_confidences_)) == NVCV_SUCCESS &&
            api.SetObject(handle_, NvAR_Parameter_Output(BoundingBoxes), &bboxes_out_,
                          sizeof(NvAR_BBoxes)) == NVCV_SUCCESS &&
            api.SetObject(handle_, NvAR_Parameter_Output(FaceMesh), &face_mesh_out_,
                          sizeof(NvAR_FaceMesh)) == NVCV_SUCCESS &&
            api.SetObject(handle_, NvAR_Parameter_Output(RenderingParams), &rendering_params_out_,
                          sizeof(NvAR_RenderingParams)) == NVCV_SUCCESS;

        if (mesh_ok && shape_cnt > 0) {
          shape_eigenvalues_raw_.assign(shape_cnt, 0.0f);
          mesh_ok = api.SetF32Array(handle_, NvAR_Parameter_Output(ShapeEigenValues),
                                    shape_eigenvalues_raw_.data(), static_cast<int>(shape_cnt)) == NVCV_SUCCESS;
        }
        if (mesh_ok && expr_cnt > 0) {
          expression_coeffs_raw_.assign(expr_cnt, 0.0f);
          mesh_ok = api.SetF32Array(handle_, NvAR_Parameter_Output(ExpressionCoefficients),
                                    expression_coeffs_raw_.data(), static_cast<int>(expr_cnt)) == NVCV_SUCCESS;
        }
      }
    }

    if (mesh_ok) {
      using_face_mesh_ = true;
      configured_landmarks_ = req_lm;
      configured_temporal_ = temporal_opt;
      configured_face_mesh_ = enable_face_mesh;
      initialized_ = true;
      return true;
    }

    // Fall back cleanly to LandmarkDetection if Face3DReconstruction is unavailable
    if (handle_ && api.Destroy) {
      api.Destroy(handle_);
      handle_ = nullptr;
    }
    mesh_vertices_raw_.clear();
    mesh_triangles_raw_.clear();
    shape_eigenvalues_raw_.clear();
    expression_coeffs_raw_.clear();
    face_mesh_out_ = {};
  }

  st = api.Create(NvAR_Feature_LandmarkDetection, &handle_);
  if (st != NVCV_SUCCESS) {
    if (error_out) *error_out = "NvAR_Create(LandmarkDetection) failed: " + loader.format_error(st);
    release();
    return false;
  }

  bool ok =
      api.SetString(handle_, NvAR_Parameter_Config(ModelDir), caps.model_dir.c_str()) == NVCV_SUCCESS &&
      api.SetCudaStream(handle_, NvAR_Parameter_Config(CUDAStream), stream_) == NVCV_SUCCESS &&
      api.SetU32(handle_, NvAR_Parameter_Config(Temporal), temporal_flags) == NVCV_SUCCESS &&
      api.SetU32(handle_, NvAR_Parameter_Config(Landmarks_Size), static_cast<unsigned int>(req_lm)) == NVCV_SUCCESS &&
      api.SetU32(handle_, NvAR_Parameter_Config(LandmarksConfidence_Size), static_cast<unsigned int>(req_lm)) == NVCV_SUCCESS &&
      api.SetU32(handle_, NvAR_Parameter_Config(Mode), 0u) == NVCV_SUCCESS;

  if (!ok) {
    if (error_out) *error_out = "Failed to configure LandmarkDetection parameters";
    release();
    return false;
  }

  st = api.Load(handle_);
  if (st != NVCV_SUCCESS) {
    if (error_out) *error_out = "NvAR_Load(LandmarkDetection) failed: " + loader.format_error(st);
    release();
    return false;
  }

  actual_landmarks_ = static_cast<unsigned int>(req_lm);
  actual_confidences_ = static_cast<unsigned int>(req_lm);
  (void)api.GetU32(handle_, NvAR_Parameter_Config(Landmarks_Size), &actual_landmarks_);
  (void)api.GetU32(handle_, NvAR_Parameter_Config(LandmarksConfidence_Size), &actual_confidences_);

  landmarks_raw_.assign(actual_landmarks_, {0.0f, 0.0f});
  confidences_raw_.assign(actual_confidences_, 0.0f);
  poses_raw_.assign(1, {0.0f, 0.0f, 0.0f, 1.0f});
  const size_t bbox_cap = temporal_opt ? 1u : 25u;
  bboxes_raw_.assign(bbox_cap, {0.0f, 0.0f, 0.0f, 0.0f});
  bboxes_out_.boxes = bboxes_raw_.data();
  bboxes_out_.max_boxes = static_cast<uint8_t>(bbox_cap);
  bboxes_out_.num_boxes = 0;

  ok = api.SetObject(handle_, NvAR_Parameter_Output(Landmarks), landmarks_raw_.data(),
                     sizeof(NvAR_Point2f)) == NVCV_SUCCESS &&
       api.SetObject(handle_, NvAR_Parameter_Output(Pose), poses_raw_.data(),
                     sizeof(NvAR_Quaternion)) == NVCV_SUCCESS &&
       api.SetF32Array(handle_, NvAR_Parameter_Output(LandmarksConfidence),
                       confidences_raw_.data(), static_cast<int>(actual_confidences_)) == NVCV_SUCCESS &&
       api.SetObject(handle_, NvAR_Parameter_Output(BoundingBoxes), &bboxes_out_,
                     sizeof(NvAR_BBoxes)) == NVCV_SUCCESS;

  if (!ok) {
    if (error_out) *error_out = "Failed to bind LandmarkDetection output buffers";
    release();
    return false;
  }

  using_face_mesh_ = false;
  configured_landmarks_ = req_lm;
  configured_temporal_ = temporal_opt;
  configured_face_mesh_ = enable_face_mesh;
  initialized_ = true;
  return true;
}

bool LandmarkTracker::run(NvCVImage* gpu_bgr_image,
                          uint32_t src_w,
                          uint32_t src_h,
                          FrameKey frame_key,
                          int64_t timestamp_ns,
                          FaceSample& out_sample,
                          std::string* error_out) {
  // Reset scalar fields in-place so vector capacities are reused across frames
  out_sample.id = 0;
  out_sample.frame = frame_key;
  out_sample.timestamp_ns = timestamp_ns;
  out_sample.box_px = {};
  out_sample.landmarks_px.clear();
  out_sample.confidence.clear();
  out_sample.pose.reset();
  out_sample.face_mesh.valid = false;
  out_sample.quality = 0.0f;
  out_sample.detected_faces = 0;
  out_sample.inference_width = 0;
  out_sample.inference_height = 0;
  out_sample.nvar_status = 0;
  out_sample.valid = false;

  if (!initialized_ || !loader_ || !gpu_bgr_image || gpu_bgr_image->width == 0 ||
      gpu_bgr_image->height == 0 || src_w == 0 || src_h == 0) {
    if (error_out) *error_out = "LandmarkTracker not initialized or invalid input";
    return false;
  }

  const auto& api = loader_->api();
  if (bound_input_ != gpu_bgr_image || bound_w_ != gpu_bgr_image->width ||
      bound_h_ != gpu_bgr_image->height) {
    const NvCV_Status st =
        api.SetObject(handle_, NvAR_Parameter_Input(Image), gpu_bgr_image, sizeof(NvCVImage));
    if (st != NVCV_SUCCESS) {
      if (error_out) {
        *error_out = "NvAR_SetObject(Input Image) failed: " + loader_->format_error(st);
      }
      return false;
    }
    bound_input_ = gpu_bgr_image;
    bound_w_ = gpu_bgr_image->width;
    bound_h_ = gpu_bgr_image->height;
  }

  if (using_face_mesh_ &&
      (bound_mesh_w_ != gpu_bgr_image->width || bound_mesh_h_ != gpu_bgr_image->height)) {
    if (api.SetU32(handle_, NvAR_Parameter_Input(Width), gpu_bgr_image->width) != NVCV_SUCCESS ||
        api.SetU32(handle_, NvAR_Parameter_Input(Height), gpu_bgr_image->height) != NVCV_SUCCESS) {
      if (error_out) {
        *error_out = "NvAR_SetU32(Width/Height) failed";
      }
      return false;
    }
    bound_mesh_w_ = gpu_bgr_image->width;
    bound_mesh_h_ = gpu_bgr_image->height;
  }

  bboxes_out_.num_boxes = 0;
  const NvCV_Status st = api.Run(handle_);
  last_status_ = st;
  out_sample.nvar_status = static_cast<int>(st);
  out_sample.inference_width = gpu_bgr_image->width;
  out_sample.inference_height = gpu_bgr_image->height;
  if (st != NVCV_SUCCESS) {
    last_error_ = "NvAR_Run(LandmarkDetection) failed [" + std::to_string(static_cast<int>(st)) +
                  "]: " + loader_->format_error(st);
    if (error_out) {
      *error_out = last_error_;
    }
    return false;
  }
  last_error_.clear();

  const float sx = static_cast<float>(src_w) / static_cast<float>(gpu_bgr_image->width);
  const float sy = static_cast<float>(src_h) / static_cast<float>(gpu_bgr_image->height);

  double conf_sum = 0.0;
  for (float c : confidences_raw_) {
    if (std::isfinite(c)) {
      conf_sum += static_cast<double>(c);
    }
  }
  const float avg_conf = confidences_raw_.empty()
                             ? 0.0f
                             : static_cast<float>(conf_sum / static_cast<double>(confidences_raw_.size()));

  out_sample.quality = avg_conf;
  out_sample.detected_faces = bboxes_out_.num_boxes;
  out_sample.confidence.assign(confidences_raw_.begin(), confidences_raw_.end());
  out_sample.landmarks_px.resize(landmarks_raw_.size());
  for (size_t i = 0; i < landmarks_raw_.size(); ++i) {
    out_sample.landmarks_px[i] = {landmarks_raw_[i].x * sx, landmarks_raw_[i].y * sy};
  }

  if (bboxes_out_.num_boxes > 0) {
    const NvAR_Rect& b = bboxes_raw_[0];
    out_sample.box_px = {b.x * sx, b.y * sy, b.width * sx, b.height * sy};
  }
  out_sample.pose = Quaternion{poses_raw_[0].x, poses_raw_[0].y, poses_raw_[0].z, poses_raw_[0].w};
  out_sample.valid = (avg_conf >= 0.15f);

  if (using_face_mesh_ && out_sample.valid && face_mesh_out_.num_vertices > 0 &&
      face_mesh_out_.num_triangles > 0 && !mesh_vertices_raw_.empty() &&
      !mesh_triangles_raw_.empty()) {
    const float fl = rendering_params_out_.frustum.left;
    const float fr = rendering_params_out_.frustum.right;
    const float fb = rendering_params_out_.frustum.bottom;
    const float ft = rendering_params_out_.frustum.top;
    const bool frustum_ok = std::isfinite(fl) && std::isfinite(fr) && std::isfinite(fb) &&
                            std::isfinite(ft) && (fr > fl) && (ft > fb);
    if (frustum_ok) {
      out_sample.face_mesh.vertices.resize(face_mesh_out_.num_vertices);
      for (size_t i = 0; i < face_mesh_out_.num_vertices; ++i) {
        const auto& v = mesh_vertices_raw_[i];
        out_sample.face_mesh.vertices[i] = {v.vec[0], v.vec[1], v.vec[2]};
      }
      if (out_sample.face_mesh.triangles.size() != face_mesh_out_.num_triangles) {
        out_sample.face_mesh.triangles.resize(face_mesh_out_.num_triangles);
        for (size_t i = 0; i < face_mesh_out_.num_triangles; ++i) {
          const auto& t = mesh_triangles_raw_[i];
          out_sample.face_mesh.triangles[i] = {t.vec[0], t.vec[1], t.vec[2]};
        }
      }
      auto& rp = out_sample.face_mesh.rendering_params;
      rp.frustum_left = fl;
      rp.frustum_right = fr;
      rp.frustum_bottom = fb;
      rp.frustum_top = ft;
      rp.rotation = {rendering_params_out_.rotation.x, rendering_params_out_.rotation.y,
                     rendering_params_out_.rotation.z, rendering_params_out_.rotation.w};
      rp.translation = {rendering_params_out_.translation.vec[0],
                        rendering_params_out_.translation.vec[1],
                        rendering_params_out_.translation.vec[2]};
      rp.valid = true;
      out_sample.face_mesh.valid = true;
    }
  }
  return true;
}

} // namespace face_lock
