#include "gpu/face-mesh-mask-renderer.hpp"

#include <d3dcompiler.h>
#include <algorithm>
#include <cstring>

namespace face_lock {
namespace {

template <typename T>
void safe_release(T*& p) {
  if (p) {
    p->Release();
    p = nullptr;
  }
}

struct alignas(16) MeshRenderCB {
  float rot_q[4];          // (x, y, z, w)
  float trans_frustum0[4]; // (tx, ty, frustum_left, frustum_right)
  float frustum1_src[4];   // (frustum_bottom, frustum_top, src_w, src_h)
  float roi_px[4];         // (roi_x, roi_y, roi_w, roi_h)
  float flags[4];          // (use_gpu_params, 0, 0, 0)
};

constexpr const char* kMeshMaskHlsl = R"(
cbuffer MeshCB : register(b0) {
  float4 rot_q;
  float4 trans_frustum0;
  float4 frustum1_src;
  float4 roi_px;
  float4 flags;
};

Texture2D<float4> gpu_params : register(t0);
SamplerState point_clamp : register(s0);

struct VSIn {
  float3 pos : POSITION;
};

struct VSOut {
  float4 pos    : SV_Position;
  float3 view_p : TEXCOORD0;
};

float3 RotateByQuat(float3 p, float4 q)
{
  float n2 = dot(q, q);
  if (n2 < 1e-8) return p;
  q *= rsqrt(n2);
  float x = q.x, y = q.y, z = q.z, w = q.w;
  float xx = x * x, yy = y * y, zz = z * z;
  float xy = x * y, xz = x * z, yz = y * z;
  float wx = w * x, wy = w * y, wz = w * z;

  float3 c0 = float3(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz),       2.0 * (xz - wy));
  float3 c1 = float3(2.0 * (xy - wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx));
  float3 c2 = float3(2.0 * (xz + wy),       2.0 * (yz - wx),       1.0 - 2.0 * (xx + yy));
  return c0 * p.x + c1 * p.y + c2 * p.z;
}

VSOut VSMain(VSIn v_in)
{
  VSOut o;
  float3 lp = v_in.pos;
  lp.x *= (1.0 + flags.y);
  if (lp.y > 0.0) lp.y *= (1.0 + flags.z);
  float3 vp = RotateByQuat(lp, rot_q);
  vp.x += trans_frustum0.x;
  vp.y += trans_frustum0.y;

  float f_left = trans_frustum0.z;
  float f_right = trans_frustum0.w;
  float f_bottom = frustum1_src.x;
  float f_top = frustum1_src.y;
  float src_w = max(frustum1_src.z, 1.0);
  float src_h = max(frustum1_src.w, 1.0);

  float u_img = (vp.x - f_left) / max(f_right - f_left, 1e-5);
  float v_img = 1.0 - (vp.y - f_bottom) / max(f_top - f_bottom, 1e-5);
  float2 src_px = float2(u_img * src_w, v_img * src_h);

  float4 roi = (flags.x > 0.5)
      ? gpu_params.SampleLevel(point_clamp, float2((28.0 + 0.5) / 64.0, 0.5), 0)
      : roi_px;

  float2 roi_uv = (src_px - roi.xy) / max(roi.zw, float2(1.0, 1.0));
  float ndc_x = roi_uv.x * 2.0 - 1.0;
  float ndc_y = 1.0 - roi_uv.y * 2.0;
  float ndc_z = clamp(0.5 - (vp.z / max(f_right - f_left, 1.0)) * 0.25, 0.01, 0.99);

  o.pos = float4(ndc_x, ndc_y, ndc_z, 1.0);
  o.view_p = vp;
  return o;
}

float4 PSMain(VSOut p_in) : SV_Target
{
  float3 dpdx = ddx(p_in.view_p);
  float3 dpdy = ddy(p_in.view_p);
  float3 n = cross(dpdx, dpdy);
  float nl = length(n);
  float nz = (nl > 1e-6) ? abs(n.z / nl) : 1.0;
  float m = saturate(smoothstep(0.02, 0.14, nz));
  return float4(m, 0.0, 0.0, 1.0);
}

float4 PSWireframe(VSOut p_in) : SV_Target
{
  float3 n = cross(ddx(p_in.view_p), ddy(p_in.view_p));
  float nl = length(n);
  float nz = (nl > 1e-6) ? abs(n.z / nl) : 1.0;
  float shade = lerp(0.35, 1.0, saturate(nz));
  return float4(0.10 * shade, 0.95 * shade, 0.78 * shade, 0.85);
}
)";

} // namespace

FaceMeshMaskRenderer::~FaceMeshMaskRenderer() {
  release();
}

void FaceMeshMaskRenderer::release() {
  safe_release(cached_gpu_params_srv_);
  cached_gpu_params_tex_ = nullptr;
  safe_release(cached_rtv_);
  cached_target_tex_ = nullptr;
  safe_release(dsv_);
  safe_release(depth_tex_);
  depth_w_ = 0;
  depth_h_ = 0;
  safe_release(ib_);
  ib_capacity_indices_ = 0;
  uploaded_index_count_ = 0;
  safe_release(vb_);
  vb_capacity_verts_ = 0;
  safe_release(blend_state_);
  safe_release(dss_state_);
  safe_release(rs_wireframe_state_);
  safe_release(rs_state_);
  safe_release(point_clamp_);
  safe_release(cb_);
  safe_release(input_layout_);
  safe_release(ps_wireframe_);
  safe_release(ps_);
  safe_release(vs_);
  device_ = nullptr;
  initialized_ = false;
  failed_ = false;
}

bool FaceMeshMaskRenderer::ensure_initialized(ID3D11Device* device, std::string* error_out) {
  if (initialized_ && device_ == device) {
    return true;
  }
  if (failed_ && device_ == device) {
    if (error_out) *error_out = last_error_;
    return false;
  }
  release();
  if (!device) {
    last_error_ = "face_mesh_renderer_device_null";
    failed_ = true;
    if (error_out) *error_out = last_error_;
    return false;
  }
  device_ = device;

  ID3DBlob* vs_blob = nullptr;
  ID3DBlob* ps_blob = nullptr;
  ID3DBlob* ps_wf_blob = nullptr;
  ID3DBlob* err_blob = nullptr;
  HRESULT hr = D3DCompile(kMeshMaskHlsl, std::strlen(kMeshMaskHlsl), "face_mesh_mask.hlsl",
                          nullptr, nullptr, "VSMain", "vs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
                          &vs_blob, &err_blob);
  if (FAILED(hr) || !vs_blob) {
    last_error_ = "FaceMeshMaskRenderer VS compile failed";
    if (err_blob && err_blob->GetBufferPointer()) {
      last_error_ += ": ";
      last_error_.append(static_cast<const char*>(err_blob->GetBufferPointer()),
                          err_blob->GetBufferSize());
    }
    safe_release(err_blob);
    safe_release(vs_blob);
    failed_ = true;
    if (error_out) *error_out = last_error_;
    return false;
  }
  safe_release(err_blob);

  hr = D3DCompile(kMeshMaskHlsl, std::strlen(kMeshMaskHlsl), "face_mesh_mask.hlsl",
                  nullptr, nullptr, "PSMain", "ps_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
                  &ps_blob, &err_blob);
  if (FAILED(hr) || !ps_blob) {
    last_error_ = "FaceMeshMaskRenderer PS compile failed";
    if (err_blob && err_blob->GetBufferPointer()) {
      last_error_ += ": ";
      last_error_.append(static_cast<const char*>(err_blob->GetBufferPointer()),
                          err_blob->GetBufferSize());
    }
    safe_release(err_blob);
    safe_release(ps_blob);
    safe_release(vs_blob);
    failed_ = true;
    if (error_out) *error_out = last_error_;
    return false;
  }
  safe_release(err_blob);

  hr = D3DCompile(kMeshMaskHlsl, std::strlen(kMeshMaskHlsl), "face_mesh_mask.hlsl",
                  nullptr, nullptr, "PSWireframe", "ps_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
                  &ps_wf_blob, &err_blob);
  if (FAILED(hr) || !ps_wf_blob) {
    last_error_ = "FaceMeshMaskRenderer PSWireframe compile failed";
    if (err_blob && err_blob->GetBufferPointer()) {
      last_error_ += ": ";
      last_error_.append(static_cast<const char*>(err_blob->GetBufferPointer()),
                          err_blob->GetBufferSize());
    }
    safe_release(err_blob);
    safe_release(ps_wf_blob);
    safe_release(ps_blob);
    safe_release(vs_blob);
    failed_ = true;
    if (error_out) *error_out = last_error_;
    return false;
  }
  safe_release(err_blob);

  hr = device_->CreateVertexShader(vs_blob->GetBufferPointer(), vs_blob->GetBufferSize(), nullptr, &vs_);
  if (SUCCEEDED(hr)) {
    hr = device_->CreatePixelShader(ps_blob->GetBufferPointer(), ps_blob->GetBufferSize(), nullptr, &ps_);
  }
  if (SUCCEEDED(hr)) {
    hr = device_->CreatePixelShader(ps_wf_blob->GetBufferPointer(), ps_wf_blob->GetBufferSize(), nullptr, &ps_wireframe_);
  }
  if (SUCCEEDED(hr)) {
    const D3D11_INPUT_ELEMENT_DESC layout_desc[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    hr = device_->CreateInputLayout(layout_desc, 1, vs_blob->GetBufferPointer(),
                                    vs_blob->GetBufferSize(), &input_layout_);
  }
  safe_release(vs_blob);
  safe_release(ps_blob);
  safe_release(ps_wf_blob);
  if (FAILED(hr) || !vs_ || !ps_ || !ps_wireframe_ || !input_layout_) {
    last_error_ = "FaceMeshMaskRenderer shader/layout creation failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_BUFFER_DESC cbd{};
  cbd.ByteWidth = sizeof(MeshRenderCB);
  cbd.Usage = D3D11_USAGE_DYNAMIC;
  cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
  cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
  hr = device_->CreateBuffer(&cbd, nullptr, &cb_);
  if (FAILED(hr) || !cb_) {
    last_error_ = "FaceMeshMaskRenderer CreateBuffer(CB) failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_SAMPLER_DESC sd{};
  sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
  sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
  hr = device_->CreateSamplerState(&sd, &point_clamp_);
  if (FAILED(hr) || !point_clamp_) {
    last_error_ = "FaceMeshMaskRenderer CreateSamplerState failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_RASTERIZER_DESC rsd{};
  rsd.FillMode = D3D11_FILL_SOLID;
  rsd.CullMode = D3D11_CULL_BACK;
  rsd.FrontCounterClockwise = TRUE;
  rsd.DepthClipEnable = TRUE;
  hr = device_->CreateRasterizerState(&rsd, &rs_state_);
  if (SUCCEEDED(hr)) {
    rsd.FillMode = D3D11_FILL_WIREFRAME;
    hr = device_->CreateRasterizerState(&rsd, &rs_wireframe_state_);
  }
  if (FAILED(hr) || !rs_state_ || !rs_wireframe_state_) {
    last_error_ = "FaceMeshMaskRenderer CreateRasterizerState failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_DEPTH_STENCIL_DESC dsd{};
  dsd.DepthEnable = TRUE;
  dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
  dsd.DepthFunc = D3D11_COMPARISON_LESS;
  hr = device_->CreateDepthStencilState(&dsd, &dss_state_);
  if (FAILED(hr) || !dss_state_) {
    last_error_ = "FaceMeshMaskRenderer CreateDepthStencilState failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  D3D11_BLEND_DESC bsd{};
  bsd.RenderTarget[0].BlendEnable = FALSE;
  bsd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
  hr = device_->CreateBlendState(&bsd, &blend_state_);
  if (FAILED(hr) || !blend_state_) {
    last_error_ = "FaceMeshMaskRenderer CreateBlendState failed";
    failed_ = true;
    release();
    if (error_out) *error_out = last_error_;
    return false;
  }

  initialized_ = true;
  return true;
}

bool FaceMeshMaskRenderer::render(ID3D11DeviceContext* ctx,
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
                                  float mask_width,
                                  float mask_top,
                                  std::string* error_out) {
  return render_impl(ctx, target_tex, dim, dim, mesh, src_w, src_h, gpu_params_tex,
                     use_gpu_params, roi_x, roi_y, roi_w, roi_h, mask_width, mask_top,
                     false, error_out);
}

bool FaceMeshMaskRenderer::render_wireframe(ID3D11DeviceContext* ctx,
                                            ID3D11Texture2D* target_tex,
                                            uint32_t target_w,
                                            uint32_t target_h,
                                            const FaceMesh3D& mesh,
                                            uint32_t src_w,
                                            uint32_t src_h,
                                            float mask_width,
                                            float mask_top,
                                            std::string* error_out) {
  return render_impl(ctx, target_tex, target_w, target_h, mesh, src_w, src_h, nullptr,
                     false, 0.0f, 0.0f, static_cast<float>(src_w), static_cast<float>(src_h),
                     mask_width, mask_top, true, error_out);
}

bool FaceMeshMaskRenderer::render_impl(ID3D11DeviceContext* ctx,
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
                                       std::string* error_out) {
  if (!initialized_ || !ctx || !target_tex || target_w == 0 || target_h == 0 || !mesh.valid ||
      !mesh.rendering_params.valid || mesh.vertices.empty() || mesh.triangles.empty() ||
      src_w == 0 || src_h == 0) {
    if (error_out) *error_out = "FaceMeshMaskRenderer invalid arguments";
    return false;
  }

  // Ensure depth buffer matches target_w x target_h
  if (depth_w_ != target_w || depth_h_ != target_h || !depth_tex_ || !dsv_) {
    safe_release(dsv_);
    safe_release(depth_tex_);
    depth_w_ = 0;
    depth_h_ = 0;
    D3D11_TEXTURE2D_DESC dd{};
    dd.Width = target_w;
    dd.Height = target_h;
    dd.MipLevels = 1;
    dd.ArraySize = 1;
    dd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    dd.SampleDesc.Count = 1;
    dd.Usage = D3D11_USAGE_DEFAULT;
    dd.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    if (FAILED(device_->CreateTexture2D(&dd, nullptr, &depth_tex_)) || !depth_tex_ ||
        FAILED(device_->CreateDepthStencilView(depth_tex_, nullptr, &dsv_)) || !dsv_) {
      safe_release(dsv_);
      safe_release(depth_tex_);
      if (error_out) *error_out = "FaceMeshMaskRenderer depth buffer creation failed";
      return false;
    }
    depth_w_ = target_w;
    depth_h_ = target_h;
  }

  // Cache RTV for target_tex (explicit concrete format for OBS _TYPELESS textures)
  if (cached_target_tex_ != target_tex || !cached_rtv_) {
    safe_release(cached_rtv_);
    cached_target_tex_ = nullptr;
    D3D11_TEXTURE2D_DESC td{};
    target_tex->GetDesc(&td);
    D3D11_RENDER_TARGET_VIEW_DESC rtvd{};
    const D3D11_RENDER_TARGET_VIEW_DESC* p_rtvd = nullptr;
    if (td.Format == DXGI_FORMAT_R8G8B8A8_TYPELESS) {
      rtvd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
      rtvd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
      p_rtvd = &rtvd;
    } else if (td.Format == DXGI_FORMAT_B8G8R8A8_TYPELESS) {
      rtvd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
      rtvd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
      p_rtvd = &rtvd;
    }
    if (FAILED(device_->CreateRenderTargetView(target_tex, p_rtvd, &cached_rtv_)) || !cached_rtv_) {
      if (error_out) *error_out = "FaceMeshMaskRenderer CreateRenderTargetView failed";
      return false;
    }
    cached_target_tex_ = target_tex;
  }

  // Cache SRV for gpu_params_tex if requested
  if (use_gpu_params && gpu_params_tex) {
    if (cached_gpu_params_tex_ != gpu_params_tex || !cached_gpu_params_srv_) {
      safe_release(cached_gpu_params_srv_);
      cached_gpu_params_tex_ = nullptr;
      D3D11_TEXTURE2D_DESC gd{};
      gpu_params_tex->GetDesc(&gd);
      D3D11_SHADER_RESOURCE_VIEW_DESC srvd{};
      const D3D11_SHADER_RESOURCE_VIEW_DESC* p_srvd = nullptr;
      if (gd.Format == DXGI_FORMAT_R32G32B32A32_TYPELESS) {
        srvd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        srvd.Texture2D.MipLevels = 1;
        p_srvd = &srvd;
      }
      if (FAILED(device_->CreateShaderResourceView(gpu_params_tex, p_srvd, &cached_gpu_params_srv_)) ||
          !cached_gpu_params_srv_) {
        if (error_out) *error_out = "FaceMeshMaskRenderer CreateShaderResourceView failed";
        return false;
      }
      cached_gpu_params_tex_ = gpu_params_tex;
    }
  }

  const uint32_t num_verts = static_cast<uint32_t>(mesh.vertices.size());
  const uint32_t num_indices = static_cast<uint32_t>(mesh.triangles.size() * 3u);

  if (num_verts > vb_capacity_verts_ || !vb_) {
    safe_release(vb_);
    vb_capacity_verts_ = std::max(num_verts, 2048u);
    D3D11_BUFFER_DESC vbd{};
    vbd.ByteWidth = vb_capacity_verts_ * sizeof(Vec3);
    vbd.Usage = D3D11_USAGE_DYNAMIC;
    vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    vbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(device_->CreateBuffer(&vbd, nullptr, &vb_)) || !vb_) {
      vb_capacity_verts_ = 0;
      if (error_out) *error_out = "FaceMeshMaskRenderer CreateBuffer(VB) failed";
      return false;
    }
  }

  if (num_indices > ib_capacity_indices_ || !ib_ || uploaded_index_count_ != num_indices) {
    if (num_indices > ib_capacity_indices_ || !ib_) {
      safe_release(ib_);
      ib_capacity_indices_ = std::max(num_indices, 8192u);
      D3D11_BUFFER_DESC ibd{};
      ibd.ByteWidth = ib_capacity_indices_ * sizeof(uint16_t);
      ibd.Usage = D3D11_USAGE_DEFAULT;
      ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
      if (FAILED(device_->CreateBuffer(&ibd, nullptr, &ib_)) || !ib_) {
        ib_capacity_indices_ = 0;
        uploaded_index_count_ = 0;
        if (error_out) *error_out = "FaceMeshMaskRenderer CreateBuffer(IB) failed";
        return false;
      }
    }
    D3D11_BOX box{0, 0, 0, num_indices * static_cast<UINT>(sizeof(uint16_t)), 1, 1};
    ctx->UpdateSubresource(ib_, 0, &box, mesh.triangles.data(), 0, 0);
    uploaded_index_count_ = num_indices;
  }

  // Upload vertices
  {
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx->Map(vb_, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
      if (error_out) *error_out = "FaceMeshMaskRenderer Map(VB) failed";
      return false;
    }
    std::memcpy(m.pData, mesh.vertices.data(), num_verts * sizeof(Vec3));
    ctx->Unmap(vb_, 0);
  }

  // Upload constant buffer
  {
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx->Map(cb_, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
      if (error_out) *error_out = "FaceMeshMaskRenderer Map(CB) failed";
      return false;
    }
    const auto& rp = mesh.rendering_params;
    MeshRenderCB cb{};
    cb.rot_q[0] = rp.rotation.x;
    cb.rot_q[1] = rp.rotation.y;
    cb.rot_q[2] = rp.rotation.z;
    cb.rot_q[3] = rp.rotation.w;
    cb.trans_frustum0[0] = rp.translation.x;
    cb.trans_frustum0[1] = rp.translation.y;
    cb.trans_frustum0[2] = rp.frustum_left;
    cb.trans_frustum0[3] = rp.frustum_right;
    cb.frustum1_src[0] = rp.frustum_bottom;
    cb.frustum1_src[1] = rp.frustum_top;
    cb.frustum1_src[2] = static_cast<float>(src_w);
    cb.frustum1_src[3] = static_cast<float>(src_h);
    cb.roi_px[0] = roi_x;
    cb.roi_px[1] = roi_y;
    cb.roi_px[2] = std::max(roi_w, 1.0f);
    cb.roi_px[3] = std::max(roi_h, 1.0f);
    cb.flags[0] = (use_gpu_params && cached_gpu_params_srv_) ? 1.0f : 0.0f;
    cb.flags[1] = mask_width;
    cb.flags[2] = mask_top;
    std::memcpy(m.pData, &cb, sizeof(cb));
    ctx->Unmap(cb_, 0);
  }

  // Save all D3D11 state modified by this pass
  ID3D11RenderTargetView* prev_rtvs[D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT] = {};
  ID3D11DepthStencilView* prev_dsv = nullptr;
  ctx->OMGetRenderTargets(D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT, prev_rtvs, &prev_dsv);

  UINT prev_num_vps = D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE;
  D3D11_VIEWPORT prev_vps[D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE] = {};
  ctx->RSGetViewports(&prev_num_vps, prev_vps);

  ID3D11RasterizerState* prev_rs = nullptr;
  ctx->RSGetState(&prev_rs);
  ID3D11DepthStencilState* prev_dss = nullptr;
  UINT prev_stencil_ref = 0;
  ctx->OMGetDepthStencilState(&prev_dss, &prev_stencil_ref);
  ID3D11BlendState* prev_bs = nullptr;
  FLOAT prev_bf[4] = {};
  UINT prev_sample_mask = 0;
  ctx->OMGetBlendState(&prev_bs, prev_bf, &prev_sample_mask);

  D3D11_PRIMITIVE_TOPOLOGY prev_topo = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
  ctx->IAGetPrimitiveTopology(&prev_topo);
  ID3D11InputLayout* prev_il = nullptr;
  ctx->IAGetInputLayout(&prev_il);
  ID3D11Buffer* prev_vb = nullptr;
  UINT prev_vb_stride = 0, prev_vb_offset = 0;
  ctx->IAGetVertexBuffers(0, 1, &prev_vb, &prev_vb_stride, &prev_vb_offset);
  ID3D11Buffer* prev_ib = nullptr;
  DXGI_FORMAT prev_ib_fmt = DXGI_FORMAT_UNKNOWN;
  UINT prev_ib_offset = 0;
  ctx->IAGetIndexBuffer(&prev_ib, &prev_ib_fmt, &prev_ib_offset);

  ID3D11VertexShader* prev_vs = nullptr;
  ctx->VSGetShader(&prev_vs, nullptr, nullptr);
  ID3D11PixelShader* prev_ps = nullptr;
  ctx->PSGetShader(&prev_ps, nullptr, nullptr);
  ID3D11Buffer* prev_vs_cb = nullptr;
  ctx->VSGetConstantBuffers(0, 1, &prev_vs_cb);
  ID3D11ShaderResourceView* prev_vs_srv = nullptr;
  ctx->VSGetShaderResources(0, 1, &prev_vs_srv);
  ID3D11SamplerState* prev_vs_samp = nullptr;
  ctx->VSGetSamplers(0, 1, &prev_vs_samp);

  // Bind and draw 3D face mesh
  const float clear_rgba[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  ctx->ClearRenderTargetView(cached_rtv_, clear_rgba);
  ctx->ClearDepthStencilView(dsv_, D3D11_CLEAR_DEPTH, 1.0f, 0);

  D3D11_VIEWPORT vp{0.0f, 0.0f, static_cast<float>(target_w), static_cast<float>(target_h), 0.0f, 1.0f};
  ctx->RSSetViewports(1, &vp);
  ctx->RSSetState(wireframe ? rs_wireframe_state_ : rs_state_);
  ctx->OMSetRenderTargets(1, &cached_rtv_, dsv_);
  ctx->OMSetDepthStencilState(dss_state_, 0);
  const float bf_zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  ctx->OMSetBlendState(blend_state_, bf_zero, 0xFFFFFFFFu);

  const UINT stride = sizeof(Vec3);
  const UINT offset = 0;
  ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  ctx->IASetInputLayout(input_layout_);
  ctx->IASetVertexBuffers(0, 1, &vb_, &stride, &offset);
  ctx->IASetIndexBuffer(ib_, DXGI_FORMAT_R16_UINT, 0);

  ctx->VSSetShader(vs_, nullptr, 0);
  ctx->PSSetShader(wireframe ? ps_wireframe_ : ps_, nullptr, 0);
  ctx->VSSetConstantBuffers(0, 1, &cb_);
  ID3D11ShaderResourceView* vs_srv = (use_gpu_params && cached_gpu_params_srv_) ? cached_gpu_params_srv_ : nullptr;
  ctx->VSSetShaderResources(0, 1, &vs_srv);
  ctx->VSSetSamplers(0, 1, &point_clamp_);

  ctx->DrawIndexed(num_indices, 0, 0);

  // Restore all D3D11 state
  ctx->VSSetShaderResources(0, 1, &prev_vs_srv);
  ctx->VSSetSamplers(0, 1, &prev_vs_samp);
  ctx->VSSetConstantBuffers(0, 1, &prev_vs_cb);
  ctx->VSSetShader(prev_vs, nullptr, 0);
  ctx->PSSetShader(prev_ps, nullptr, 0);

  ctx->IASetIndexBuffer(prev_ib, prev_ib_fmt, prev_ib_offset);
  ctx->IASetVertexBuffers(0, 1, &prev_vb, &prev_vb_stride, &prev_vb_offset);
  ctx->IASetInputLayout(prev_il);
  ctx->IASetPrimitiveTopology(prev_topo);

  ctx->OMSetBlendState(prev_bs, prev_bf, prev_sample_mask);
  ctx->OMSetDepthStencilState(prev_dss, prev_stencil_ref);
  ctx->OMSetRenderTargets(D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT, prev_rtvs, prev_dsv);
  ctx->RSSetState(prev_rs);
  ctx->RSSetViewports(prev_num_vps, prev_vps);

  for (auto*& r : prev_rtvs) safe_release(r);
  safe_release(prev_dsv);
  safe_release(prev_rs);
  safe_release(prev_dss);
  safe_release(prev_bs);
  safe_release(prev_il);
  safe_release(prev_vb);
  safe_release(prev_ib);
  safe_release(prev_vs);
  safe_release(prev_ps);
  safe_release(prev_vs_cb);
  safe_release(prev_vs_srv);
  safe_release(prev_vs_samp);

  return true;
}

} // namespace face_lock
