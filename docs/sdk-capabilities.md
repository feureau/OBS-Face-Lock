# NVIDIA AR SDK v0.8.7 Capability Matrix

Verified against:
- **Headers:** `third_party/maxine/nvar/include/nvAR.h`, `nvAR_defs.h`, `nvCVImage.h`, `nvTransferD3D11.h`
- **Installed Runtime:** `C:\Program Files\NVIDIA Corporation\NVIDIA AR SDK` (`0.8.7.0`)
- **Test GPU:** NVIDIA GeForce RTX 4070 SUPER (SM 8.9)

| Feature | Header / API Availability | Runtime Models Found (`C:\Program Files\NVIDIA Corporation\NVIDIA AR SDK\models`) | Supported Outputs | Landmark Reuse | Status in OBS Face Lock |
|---|---|---|---|---|---|
| **68-pt Facial Landmarks + Pose** | `NvAR_Feature_LandmarkDetection` (`Landmarks_Size=68`) | `faceland_fp16_rcn_mode0_89.engine.trtpkg`, `mode1_89.engine.trtpkg` | 68× `NvAR_Point2f`, 68× confidence, `NvAR_Quaternion` Pose, `NvAR_BBoxes` | Baseline | **Implemented & Tested** (Default) |
| **126-pt Facial Landmarks + Pose** | `NvAR_Feature_LandmarkDetection` (`Landmarks_Size=126`) | `faceland_126_maxbatch1_mode0_89.engine.trtpkg`, `mode1_89.engine.trtpkg` | 126× `NvAR_Point2f`, 126× confidence, `NvAR_Quaternion` Pose, `NvAR_BBoxes` | Shares tracker | **Implemented & Tested** |
| **Face Detection** | `NvAR_Feature_FaceBoxDetection` | `face_detection_89.engine.trtpkg` | `NvAR_BBoxes` | Used internally by LandmarkDetection | Internal |
| **Facial Expression Estimation** | `NvAR_Feature_FaceExpressions` | `face_expressions_fp16_mlp_89.engine.trtpkg` | Expression coefficients | Reuses landmarks | **Planned (FX7 / FX10)** — not yet initialized |
| **3D Face Mesh Fitting** | `NvAR_Feature_Face3DReconstruction` | `face_model2.nvf`, `face_model3.nvf` | 3D mesh vertices/triangles, pose | Reuses landmarks | **Planned (FX9)** — not yet initialized |
| **Eye Gaze Redirection** | `NvAR_Feature_GazeRedirection` | `gazeredir_encoder_fp16_89.engine.trtpkg`, `gazeredir_decoder_fp16_89.engine.trtpkg` | Redirected gaze / gaze vector | Independent | Future investigation |
| **Body Pose Estimation** | `NvAR_Feature_BodyDetection` | `bodypose_3d_fp16_*_89.engine.trtpkg`, `peoplenet_fp16_89.engine.trtpkg` | 3D body keypoints | Separate | Out of scope for FX0–FX3 |
