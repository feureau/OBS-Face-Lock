#pragma once

#include "tracking/types.hpp"

#include <d3d11.h>
#include <cstdint>
#include <string>

namespace face_lock {

class FaceMeshMaskRenderer {
public:
  FaceMeshMaskRenderer() = default;
  ~FaceMeshMaskRenderer();

  FaceMeshMaskRenderer(const FaceMeshMaskRenderer&) = delete;
  FaceMeshMaskRenderer& operator=(const FaceMeshMaskRenderer&) = delete;

  bool ensure_initialized(ID3D11Device* device, std::string* error_out = nullptr);

  // Rasterizes the 3D Maxine FaceMesh into target_tex (dim x dim) in [0..1] ROI space.
  // Preserves all modified D3D11 device context state.
  bool render(ID3D11DeviceContext* ctx,
              ID3D11Texture2D* target_tex,
              uint32_t dim,
              const FaceMesh3D& mesh,
              uint32_t src_w,
              uint32_t src_h,
              ID3D11Texture2D* gpu_params_tex,
              bool use_gpu_params,
              float roi_x,
              float roi_y,
              float roi_w,
              float roi_h,
              float mask_width = 0.0f,
              float mask_top = 0.0f,
              std::string* error_out = nullptr);

  // Rasterizes the 3D Maxine FaceMesh into target_tex (target_w x target_h) as a wireframe.
  // Preserves all modified D3D11 device context state.
  bool render_wireframe(ID3D11DeviceContext* ctx,
                        ID3D11Texture2D* target_tex,
                        uint32_t target_w,
                        uint32_t target_h,
                        const FaceMesh3D& mesh,
                        uint32_t src_w,
                        uint32_t src_h,
                        float mask_width = 0.0f,
                        float mask_top = 0.0f,
                        std::string* error_out = nullptr);

  void release();

private:
  bool render_impl(ID3D11DeviceContext* ctx,
                   ID3D11Texture2D* target_tex,
                   uint32_t target_w,
                   uint32_t target_h,
                   const FaceMesh3D& mesh,
                   uint32_t src_w,
                   uint32_t src_h,
                   ID3D11Texture2D* gpu_params_tex,
                   bool use_gpu_params,
                   float roi_x,
                   float roi_y,
                   float roi_w,
                   float roi_h,
                   float mask_width,
                   float mask_top,
                   bool wireframe,
                   std::string* error_out);

  ID3D11Device* device_ = nullptr;
  ID3D11VertexShader* vs_ = nullptr;
  ID3D11PixelShader* ps_ = nullptr;
  ID3D11PixelShader* ps_wireframe_ = nullptr;
  ID3D11InputLayout* input_layout_ = nullptr;
  ID3D11Buffer* cb_ = nullptr;
  ID3D11SamplerState* point_clamp_ = nullptr;
  ID3D11RasterizerState* rs_state_ = nullptr;
  ID3D11RasterizerState* rs_wireframe_state_ = nullptr;
  ID3D11DepthStencilState* dss_state_ = nullptr;
  ID3D11BlendState* blend_state_ = nullptr;

  ID3D11Buffer* vb_ = nullptr;
  uint32_t vb_capacity_verts_ = 0;
  ID3D11Buffer* ib_ = nullptr;
  uint32_t ib_capacity_indices_ = 0;
  uint32_t uploaded_index_count_ = 0;

  ID3D11Texture2D* depth_tex_ = nullptr;
  ID3D11DepthStencilView* dsv_ = nullptr;
  uint32_t depth_w_ = 0;
  uint32_t depth_h_ = 0;

  ID3D11Texture2D* cached_target_tex_ = nullptr;
  ID3D11RenderTargetView* cached_rtv_ = nullptr;

  ID3D11Texture2D* cached_gpu_params_tex_ = nullptr;
  ID3D11ShaderResourceView* cached_gpu_params_srv_ = nullptr;

  bool initialized_ = false;
  bool failed_ = false;
  std::string last_error_;
};

} // namespace face_lock
