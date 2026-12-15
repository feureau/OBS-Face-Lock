// Native D3D11 Compute Shader for OBS Face Lock (GPU4.1 - GPU4.4)
// Single fused dispatch [numthreads(68, 1, 1)]:
//   Stage 1 (parallel 68 threads): Semantic landmark mapping + pose-aware IRLS Huber 3D geometry fit
//   Stage 2 (thread 0): Persistent GPU temporal state, Scale/Roll/Position controllers,
//                       stabilization affine + clamp solver, FX1-FX4 warps, FX5 beauty masks -> g_param_tex[64x1]

cbuffer FrameConfig : register(b0)
{
    uint src_w;
    uint src_h;
    uint out_w;
    uint out_h;

    uint raw_landmark_count;
    uint geometry_mode;
    uint tracking_anchor;
    uint reset_flags; // bit0: full_reset, bit1: recalibrate, bit2: pose_valid, bit3: sample_valid

    uint lock_position;
    uint lock_scale;
    uint lock_rotation;
    uint mirror_horizontal;

    uint tracking_mode;
    uint smoothing_algorithm;
    uint adaptive_smoothing;
    uint responsive_motion_boost;

    uint scale_reference;
    uint rotation_reference;
    uint edge_handling;
    uint lost_face_action;

    uint fx_reshape_enabled;
    uint fx_eye_independent;
    uint beauty_enabled;
    uint use_disp_map_hint;

    uint generation;
    int lost_face_hold_ms;
    int lost_face_return_ms;
    float dt_sec;

    float target_x;
    float target_y;
    float zoom;
    float min_avg_conf;

    float position_smoothing;
    float scale_smoothing;
    float rotation_smoothing;
    float motion_responsiveness;

    float derivative_cutoff_hz;
    float adaptive_min_cutoff_hz;
    float adaptive_beta;
    float smooth_response_ms;

    float deadzone;
    float target_face_height;
    float scale_min_correction;
    float scale_max_correction;

    float rotation_strength;
    float rotation_max_degrees;
    float sample_quality;
    float forced_200px_diag;

    float pose_qx;
    float pose_qy;
    float pose_qz;
    float pose_qw;

    float box_x;
    float box_y;
    float box_w;
    float box_h;

    float fx_reshape_strength;
    float fx_eye_size;
    float fx_eye_left_size;
    float fx_eye_right_size;

    float fx_eye_spacing;
    float fx_eye_vertical;
    float fx_eye_width;
    float fx_eye_height;

    float fx_eye_tilt;
    float fx_nose_size;
    float fx_nose_width;
    float fx_nose_length;

    float fx_face_width;
    float fx_cheek_width;
    float fx_lower_face_width;
    float fx_jaw_width;

    float fx_jaw_shape;
    float fx_chin_length;
    float fx_chin_width;
    float fx_lip_size;

    float fx_lip_thickness;
    float fx_mouth_width;
    float fx_cheekbone_width;
    float beauty_master_strength;

    float beauty_skin_smoothing;
    float beauty_detail_preservation;
    float beauty_blemish_softening;
    float beauty_tone_evenness;

    float beauty_skin_brightness;
    float beauty_skin_warmth;
    float beauty_skin_saturation;
    float beauty_shine_reduction;

    float beauty_under_eye;
    float beauty_eye_brightening;
    float beauty_teeth_whitening;
    float beauty_mask_width;

    float beauty_mask_top;
    float pad0;
    float pad1;
    float pad2;
};

StructuredBuffer<float4> g_landmarks : register(t0);
RWTexture2D<float4> g_param_tex : register(u0);
RWStructuredBuffer<float4> g_state : register(u1);

static const float kPi = 3.14159265358979323846;
static const float kTwoPi = 6.28318530717958647692;
static const float kMaxEffectiveCutoffHz = 60.0;

static const uint kMappedIndex126[68] = {
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
    33, 34, 35, 36, 37,
    42, 43, 44, 45, 46,
    51, 52, 53, 54, 57, 58, 59, 60, 61,
    64, 65, 67, 68, 69, 71,
    81, 82, 84, 85, 86, 88,
    98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109,
    110, 111, 112, 113, 114, 115, 116, 117
};

static const float3 kCanonicalFace3D[68] = {
    float3(-0.76, -0.02, -0.64), float3(-0.74, -0.22, -0.60), float3(-0.71, -0.42, -0.54),
    float3(-0.65, -0.62, -0.46), float3(-0.55, -0.82, -0.35), float3(-0.42, -0.99, -0.24),
    float3(-0.27, -1.12, -0.14), float3(-0.13, -1.21, -0.06), float3( 0.00, -1.25, -0.03),
    float3( 0.13, -1.21, -0.06), float3( 0.27, -1.12, -0.14), float3( 0.42, -0.99, -0.24),
    float3( 0.55, -0.82, -0.35), float3( 0.65, -0.62, -0.46), float3( 0.71, -0.42, -0.54),
    float3( 0.74, -0.22, -0.60), float3( 0.76, -0.02, -0.64),
    float3(-0.58,  0.14, -0.16), float3(-0.47,  0.20, -0.10), float3(-0.35,  0.22, -0.06),
    float3(-0.22,  0.20, -0.04), float3(-0.11,  0.16, -0.04),
    float3( 0.11,  0.16, -0.04), float3( 0.22,  0.20, -0.04), float3( 0.35,  0.22, -0.06),
    float3( 0.47,  0.20, -0.10), float3( 0.58,  0.14, -0.16),
    float3( 0.00,  0.00, -0.05), float3( 0.00, -0.13,  0.04), float3( 0.00, -0.26,  0.14),
    float3( 0.00, -0.37,  0.25), float3(-0.14, -0.42,  0.05), float3(-0.07, -0.44,  0.09),
    float3( 0.00, -0.45,  0.11), float3( 0.07, -0.44,  0.09), float3( 0.14, -0.42,  0.05),
    float3(-0.50,  0.00, -0.18), float3(-0.40,  0.05, -0.13), float3(-0.29,  0.05, -0.12),
    float3(-0.20,  0.00, -0.12), float3(-0.29, -0.04, -0.13), float3(-0.40, -0.04, -0.14),
    float3( 0.20,  0.00, -0.12), float3( 0.29,  0.05, -0.12), float3( 0.40,  0.05, -0.13),
    float3( 0.50,  0.00, -0.18), float3( 0.40, -0.04, -0.14), float3( 0.29, -0.04, -0.13),
    float3(-0.27, -0.71, -0.02), float3(-0.16, -0.66,  0.05), float3(-0.06, -0.64,  0.08),
    float3( 0.00, -0.65,  0.09), float3( 0.06, -0.64,  0.08), float3( 0.16, -0.66,  0.05),
    float3( 0.27, -0.71, -0.02), float3( 0.17, -0.79,  0.02), float3( 0.07, -0.82,  0.05),
    float3( 0.00, -0.83,  0.06), float3(-0.07, -0.82,  0.05), float3(-0.17, -0.79,  0.02),
    float3(-0.22, -0.71,  0.00), float3(-0.08, -0.69,  0.07), float3( 0.00, -0.69,  0.08),
    float3( 0.08, -0.69,  0.07), float3( 0.22, -0.71,  0.00), float3( 0.08, -0.75,  0.05),
    float3( 0.00, -0.75,  0.06), float3(-0.08, -0.75,  0.05)
};

groupshared float4 gs_lm[68];    // (x, y, conf, valid)
groupshared float2 gs_proj[68];
groupshared float gs_base_w[68];
groupshared float gs_w[68];
groupshared float gs_pre_w[68];
groupshared uint gs_region[68];
groupshared uint gs_reg_counts[7];
groupshared float4 gs_fit_step;  // (scale, tx, ty, huber_delta)
groupshared float gs_norm_res;
groupshared uint gs_fit_ok;

bool IsFiniteVal(float x) { return !isnan(x) && !isinf(x); }
bool IsFinite2(float2 v) { return IsFiniteVal(v.x) && IsFiniteVal(v.y); }

float WrapAnglePi(float rad)
{
    if (!IsFiniteVal(rad)) return 0.0;
    float w = fmod(rad + kPi, kTwoPi);
    if (w < 0.0) w += kTwoPi;
    return w - kPi;
}

uint RegionOf68(uint i)
{
    if (i >= 27 && i <= 30) return 0; // NoseBridge
    if (i >= 31 && i <= 35) return 1; // NoseBase
    if (i == 36 || i == 39 || i == 42 || i == 45) return 2; // EyeCorners
    if ((i >= 37 && i <= 41) || (i >= 43 && i <= 47)) return 3; // Eyelids
    if (i >= 17 && i <= 26) return 4; // Eyebrows
    if (i >= 48 && i <= 67) return 5; // Mouth
    return 6; // JawContour
}

float AnatomicalWeight68(uint i)
{
    uint r = RegionOf68(i);
    if (r == 0 || r == 2) return 1.00;
    if (r == 1) return (i == 33) ? 0.80 : 0.75;
    if (r == 3) return (i == 40 || i == 41 || i == 46 || i == 47) ? 0.55 : 0.18;
    if (r == 4) return 0.16;
    if (r == 5) return 0.10;
    return (i <= 2 || i >= 14) ? 0.24 : 0.08;
}

bool IsRigid10(uint i)
{
    return (i == 36 || i == 39 || i == 42 || i == 45 ||
            i == 27 || i == 28 || i == 29 || i == 30 || i == 31 || i == 35);
}

bool IsExtendedRigid17(uint i)
{
    return IsRigid10(i) || i == 32 || i == 33 || i == 34 ||
           i == 40 || i == 41 || i == 46 || i == 47;
}

float ComputePoseVisibility(float ref_x, float yaw_rad, float abs_yaw_deg, float abs_pitch_deg, uint reg)
{
    float vis = 1.0;
    if (abs_yaw_deg > 25.0) {
        bool occluded_side = (yaw_rad > 0.0 && ref_x > 0.05) || (yaw_rad < 0.0 && ref_x < -0.05);
        if (occluded_side) {
            float t = clamp((abs_yaw_deg - 25.0) / 35.0, 0.0, 1.0);
            vis *= (1.0 - 0.85 * t);
        }
    }
    if (reg == 6) {
        float yaw_atten = 1.0 - 0.70 * clamp((abs_yaw_deg - 15.0) / 35.0, 0.0, 1.0);
        float pitch_atten = 1.0 - 0.60 * clamp((abs_pitch_deg - 10.0) / 30.0, 0.0, 1.0);
        vis *= min(yaw_atten, pitch_atten);
    }
    return vis;
}

float LowpassAlpha(float cutoff_hz, float dt)
{
    if (cutoff_hz <= 0.0 || dt <= 0.0 || !IsFiniteVal(cutoff_hz) || !IsFiniteVal(dt)) return 1.0;
    float tau = 1.0 / (kTwoPi * cutoff_hz);
    return clamp(dt / (dt + tau), 1e-5, 1.0);
}

float LpfAlphaSimple(float cutoff_hz, float dt)
{
    if (cutoff_hz <= 0.0 || dt <= 0.0) return 1.0;
    float tau = 1.0 / (kTwoPi * cutoff_hz);
    return clamp(dt / (dt + tau), 0.0, 1.0);
}

float PosSmoothingToMinCutoff(float pct)
{
    float p = clamp(pct, 0.0, 1.0);
    return (p <= 0.0) ? 0.0 : (6.0 * pow(0.10 / 6.0, p));
}

float ScaleSmoothingToMinCutoff(float pct)
{
    float p = clamp(pct, 0.0, 1.0);
    return (p <= 0.0) ? 0.0 : (5.0 * pow(0.08 / 5.0, p));
}

float RotSmoothingToMinCutoff(float pct)
{
    float p = clamp(pct, 0.0, 1.0);
    return (p <= 0.0) ? 0.0 : (5.0 * pow(0.08 / 5.0, p));
}

float FilterLP1D(float x, float dt, float fc, inout float x_prev, inout float inited)
{
    if (fc <= 0.0 || !IsFiniteVal(fc) || inited < 0.5 || dt <= 0.0 || !IsFiniteVal(dt)) {
        inited = 1.0;
        x_prev = x;
        return x;
    }
    float cdt = clamp(dt, 1e-4, 0.25);
    float a = LowpassAlpha(fc, cdt);
    float xh = a * x + (1.0 - a) * x_prev;
    x_prev = xh;
    return xh;
}

float FilterOneEuro1D(float x, float dt, float min_fc, float beta, float d_fc,
                      inout float raw_prev, inout float x_prev, inout float dx_prev, inout float inited)
{
    if (min_fc <= 0.0 || !IsFiniteVal(min_fc) || inited < 0.5 || dt <= 0.0 || !IsFiniteVal(dt)) {
        inited = 1.0;
        raw_prev = x;
        x_prev = x;
        dx_prev = 0.0;
        return x;
    }
    float cdt = clamp(dt, 1e-4, 0.25);
    float dx = (x - raw_prev) / cdt;
    float ad = LowpassAlpha(max(d_fc, 0.05), cdt);
    float dxh = ad * dx + (1.0 - ad) * dx_prev;
    float fc = min(max(min_fc, 0.05) + max(beta, 0.0) * abs(dxh), kMaxEffectiveCutoffHz);
    float a = LowpassAlpha(fc, cdt);
    float xh = a * x + (1.0 - a) * x_prev;
    raw_prev = x;
    x_prev = xh;
    dx_prev = dxh;
    return xh;
}

float2 FilterOneEuro2D(float2 v, float dt, float min_fc, float beta, float d_fc,
                       inout float2 raw_prev, inout float2 x_prev, inout float2 dx_prev, inout float inited)
{
    if (min_fc <= 0.0 || !IsFiniteVal(min_fc) || inited < 0.5 || dt <= 0.0 || !IsFiniteVal(dt)) {
        inited = 1.0;
        raw_prev = v;
        x_prev = v;
        dx_prev = float2(0.0, 0.0);
        return v;
    }
    float cdt = clamp(dt, 1e-4, 0.25);
    float2 dv = (v - raw_prev) / cdt;
    float ad = LowpassAlpha(max(d_fc, 0.05), cdt);
    float2 dvh = ad * dv + (1.0 - ad) * dx_prev;
    float spd = length(dvh);
    float fc = min(max(min_fc, 0.05) + max(beta, 0.0) * spd, kMaxEffectiveCutoffHz);
    float a = LowpassAlpha(fc, cdt);
    float2 xh = a * v + (1.0 - a) * x_prev;
    raw_prev = v;
    x_prev = xh;
    dx_prev = dvh;
    return xh;
}

float2 ApplyDeadzone2D(float2 target, float2 current, float dz_px)
{
    if (dz_px <= 0.0) return target;
    float2 d = target - current;
    float dist = length(d);
    if (dist <= dz_px || dist < 1e-6) return current;
    return current + d * ((dist - dz_px) / dist);
}

float4 MakeLinear(float sc, float theta, bool mirror)
{
    float c = cos(theta);
    float s = sin(theta);
    float sx = mirror ? -sc : sc;
    return float4(sx * c, -sx * s, sc * s, sc * c);
}

float4 InvertMat2(float4 m)
{
    float det = m.x * m.w - m.y * m.z;
    if (!IsFiniteVal(det) || abs(det) < 1e-12) return float4(1.0, 0.0, 0.0, 1.0);
    float id = 1.0 / det;
    return float4(m.w * id, -m.y * id, -m.z * id, m.x * id);
}

float2 MulMat2(float4 m, float2 v)
{
    return float2(m.x * v.x + m.y * v.y, m.z * v.x + m.w * v.y);
}

float4 ComputeClampBounds(float W, float H, float Ow, float Oh, float4 B)
{
    float2 c0 = MulMat2(B, float2(0.0, 0.0));
    float2 c1 = MulMat2(B, float2(Ow,  0.0));
    float2 c2 = MulMat2(B, float2(0.0, Oh));
    float2 c3 = MulMat2(B, float2(Ow,  Oh));
    float min_px = min(min(c0.x, c1.x), min(c2.x, c3.x));
    float max_px = max(max(c0.x, c1.x), max(c2.x, c3.x));
    float min_py = min(min(c0.y, c1.y), min(c2.y, c3.y));
    float max_py = max(max(c0.y, c1.y), max(c2.y, c3.y));
    return float4(-min_px, W - max_px, -min_py, H - max_py);
}

bool BoundsFeasible(float4 b)
{
    return (b.x <= b.y + 1e-4) && (b.z <= b.w + 1e-4);
}

[numthreads(68, 1, 1)]
void CSMain(uint3 GTid : SV_GroupThreadID)
{
    uint tid = GTid.x;

    // -------------------------------------------------------------------------
    // GPU4.1: Semantic Landmark Mapping (68 threads in parallel)
    // -------------------------------------------------------------------------
    if (tid == 0) {
        for (uint r = 0; r < 7; ++r) gs_reg_counts[r] = 0;
        gs_fit_ok = 0;
        gs_norm_res = 1.0;
        gs_fit_step = float4(0.0, 0.0, 0.0, 1.5);
    }

    bool has_68 = (raw_landmark_count == 68);
    bool has_126 = (raw_landmark_count == 126);
    uint src_idx = has_126 ? kMappedIndex126[tid] : tid;
    float4 lm_val = float4(0.0, 0.0, 0.0, 0.0);
    if ((has_68 || has_126) && src_idx < raw_landmark_count) {
        float4 raw = g_landmarks[src_idx];
        if (IsFinite2(raw.xy)) {
            float c = IsFiniteVal(raw.z) ? clamp(raw.z, 0.0, 1.0) : 1.0;
            lm_val = float4(raw.x, raw.y, c, 1.0);
        }
    }
    gs_lm[tid] = lm_val;
    gs_region[tid] = RegionOf68(tid);
    gs_base_w[tid] = 0.0;
    gs_w[tid] = 0.0;
    gs_pre_w[tid] = 0.0;
    gs_proj[tid] = float2(0.0, 0.0);

    GroupMemoryBarrierWithGroupSync();

    // -------------------------------------------------------------------------
    // GPU4.2: Pose Quaternion & Parallel Canonical 3D Geometry / IRLS Huber Fit
    // -------------------------------------------------------------------------
    bool pose_ok = ((reset_flags & 4u) != 0u) &&
                   IsFiniteVal(pose_qx) && IsFiniteVal(pose_qy) &&
                   IsFiniteVal(pose_qz) && IsFiniteVal(pose_qw);
    float norm_sq = pose_qx * pose_qx + pose_qy * pose_qy + pose_qz * pose_qz + pose_qw * pose_qw;
    pose_ok = pose_ok && (norm_sq >= 1e-6);

    float3 r0 = float3(1.0, 0.0, 0.0);
    float3 r1 = float3(0.0, 1.0, 0.0);
    float3 r2 = float3(0.0, 0.0, 1.0);
    float yaw_rad = 0.0, pitch_rad = 0.0, roll_rad = 0.0;

    if (pose_ok) {
        float inv_n = rsqrt(norm_sq);
        float x = pose_qx * inv_n, y = pose_qy * inv_n, z = pose_qz * inv_n, w = pose_qw * inv_n;
        float xx = x * x, yy = y * y, zz = z * z;
        float xy = x * y, zw = z * w, yz = y * z, xw = x * w, xz = x * z, yw = y * w;
        r0 = float3(1.0 - 2.0 * (yy + zz), 2.0 * (xy + zw), 2.0 * (xz - yw));
        r1 = float3(2.0 * (xy - zw), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + xw));
        r2 = float3(2.0 * (xz + yw), 2.0 * (yz - xw), 1.0 - 2.0 * (xx + yy));
        yaw_rad = atan2(r2.x, r2.z);
        pitch_rad = asin(clamp(-r2.y, -1.0, 1.0));
        roll_rad = atan2(-r0.y, r0.x);
        pose_ok = IsFiniteVal(yaw_rad) && IsFiniteVal(pitch_rad) && IsFiniteVal(roll_rad);
        if (!pose_ok) {
            r0 = float3(1.0, 0.0, 0.0); r1 = float3(0.0, 1.0, 0.0); r2 = float3(0.0, 0.0, 1.0);
            yaw_rad = 0.0; pitch_rad = 0.0; roll_rad = 0.0;
        }
    }

    float abs_yaw_deg = abs(yaw_rad) * (180.0 / kPi);
    float abs_pitch_deg = abs(pitch_rad) * (180.0 / kPi);

    float3 p3 = kCanonicalFace3D[tid];
    float prx = r0.x * p3.x + r1.x * p3.y + r2.x * p3.z;
    float pry = r0.y * p3.x + r1.y * p3.y + r2.y * p3.z;
    gs_proj[tid] = float2(prx, -pry);

    bool in_sub = true;
    if (geometry_mode == 0u) in_sub = IsRigid10(tid);
    else if (geometry_mode == 1u) in_sub = IsExtendedRigid17(tid);

    if (in_sub && lm_val.w > 0.5) {
        float c = lm_val.z;
        if (geometry_mode == 0u) {
            float vis_w = 1.0;
            if (abs_yaw_deg > 30.0) {
                bool occ = (yaw_rad > 0.0 && p3.x > 0.05) || (yaw_rad < 0.0 && p3.x < -0.05);
                if (occ) vis_w = 1.0 - 0.8 * clamp((abs_yaw_deg - 30.0) / 35.0, 0.0, 1.0);
            }
            float bw = (c >= 0.05) ? (c * vis_w) : 0.0;
            gs_base_w[tid] = bw;
            gs_w[tid] = bw;
        } else if (c >= 0.05) {
            uint reg = gs_region[tid];
            float anat_w = 1.0, vis_w = 1.0, expr_w = 1.0;
            if (geometry_mode == 1u) {
                anat_w = AnatomicalWeight68(tid);
                vis_w = ComputePoseVisibility(p3.x, yaw_rad, abs_yaw_deg, abs_pitch_deg, reg);
            } else if (geometry_mode == 2u) {
                anat_w = AnatomicalWeight68(tid);
                vis_w = ComputePoseVisibility(p3.x, yaw_rad, abs_yaw_deg, abs_pitch_deg, reg);
                float rew = length(gs_lm[39].xy - gs_lm[36].xy);
                float lew = length(gs_lm[45].xy - gs_lm[42].xy);
                float ewa = max(0.5 * (rew + lew), 2.0);
                float ro = length(gs_lm[41].xy - gs_lm[37].xy) / ewa;
                float lo = length(gs_lm[47].xy - gs_lm[43].xy) / ewa;
                float ear = 0.5 * (ro + lo);
                float brow_lid_w = 1.0 - 0.80 * clamp((0.24 - ear) / 0.12, 0.0, 1.0);
                float mw = length(gs_lm[54].xy - gs_lm[48].xy);
                float mh = length(gs_lm[66].xy - gs_lm[62].xy);
                float mar = mh / max(mw, 2.0);
                float mouth_w = 1.0 - 0.85 * clamp((mar - 0.12) / 0.20, 0.0, 1.0);
                if (reg == 5) expr_w = mouth_w;
                else if (reg == 6 && tid >= 4 && tid <= 12) expr_w = 0.5 + 0.5 * mouth_w;
                else if (reg == 3 || reg == 4) expr_w = brow_lid_w;
            } else {
                vis_w = ComputePoseVisibility(p3.x, yaw_rad, abs_yaw_deg, abs_pitch_deg, 1);
            }
            float w_raw = anat_w * c * vis_w * expr_w;
            if (w_raw > 0.005) {
                gs_pre_w[tid] = w_raw;
                InterlockedAdd(gs_reg_counts[reg], 1);
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    static const float kRegionBudget[7] = { 0.28, 0.18, 0.28, 0.11, 0.06, 0.04, 0.05 };
    if (geometry_mode != 0u && gs_pre_w[tid] > 0.0) {
        if (geometry_mode == 2u) {
            uint reg = gs_region[tid];
            float bw = gs_pre_w[tid] * (kRegionBudget[reg] / float(max(gs_reg_counts[reg], 1u)));
            gs_base_w[tid] = bw;
            gs_w[tid] = bw;
        } else {
            gs_base_w[tid] = gs_pre_w[tid];
            gs_w[tid] = gs_pre_w[tid];
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint irls_iters = (geometry_mode == 0u) ? 3u : 4u;
    float huber_frac = (geometry_mode == 0u) ? 0.06 : 0.05;
    float huber_min = (geometry_mode == 0u) ? 2.0 : 1.5;

    for (uint iter = 0; iter < irls_iters; ++iter) {
        if (tid == 0) {
            uint rel_cnt = 0;
            float w_sum = 0.0;
            float2 obs_m = float2(0.0, 0.0);
            float2 proj_m = float2(0.0, 0.0);
            float thresh = (geometry_mode == 0u) ? 0.1 : 0.001;
            for (uint i = 0; i < 68; ++i) {
                if (gs_base_w[i] > thresh) ++rel_cnt;
                float wi = gs_w[i];
                if (wi <= 0.0) continue;
                w_sum += wi;
                obs_m += wi * gs_lm[i].xy;
                proj_m += wi * gs_proj[i];
            }
            if (rel_cnt >= 6 && w_sum > 1e-6) {
                obs_m /= w_sum;
                proj_m /= w_sum;
                float num = 0.0, den = 0.0;
                for (uint j = 0; j < 68; ++j) {
                    float wj = gs_w[j];
                    if (wj <= 0.0) continue;
                    float2 o = gs_lm[j].xy - obs_m;
                    float2 q = gs_proj[j] - proj_m;
                    num += wj * dot(o, q);
                    den += wj * dot(q, q);
                }
                if (den > 1e-5 && num > 1e-3) {
                    float sc = num / den;
                    float2 tf = obs_m - sc * proj_m;
                    float hd = max(huber_frac * sc, huber_min);
                    gs_fit_step = float4(sc, tf.x, tf.y, hd);
                    gs_fit_ok = 1;
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (gs_fit_ok != 0 && gs_base_w[tid] > 0.0) {
            float sc = gs_fit_step.x;
            float2 tf = gs_fit_step.yz;
            float hd = gs_fit_step.w;
            float err = length(gs_lm[tid].xy - (sc * gs_proj[tid] + tf));
            float huber = (err <= hd) ? 1.0 : (hd / err);
            gs_w[tid] = gs_base_w[tid] * huber;
        } else {
            gs_w[tid] = 0.0;
        }

        GroupMemoryBarrierWithGroupSync();

        if (tid == 0 && gs_fit_ok != 0) {
            float res_sq = 0.0, res_w = 0.0;
            float sc = gs_fit_step.x;
            float2 tf = gs_fit_step.yz;
            for (uint i = 0; i < 68; ++i) {
                float bw = gs_base_w[i];
                if (bw <= 0.0) continue;
                float2 e = gs_lm[i].xy - (sc * gs_proj[i] + tf);
                res_sq += bw * dot(e, e);
                res_w += bw;
            }
            gs_norm_res = (res_w > 1e-6) ? (sqrt(res_sq / res_w) / max(sc, 1.0)) : 1.0;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid != 0) return;

    // -------------------------------------------------------------------------
    // Thread 0: Final Geometry, Persistent Temporal State, Controllers, Effects
    // -------------------------------------------------------------------------
    bool sample_valid = ((reset_flags & 8u) != 0u) && (has_68 || has_126);
    float overall_conf = sample_quality;
    if (sample_valid) {
        float csum = 0.0;
        for (uint i = 0; i < 68; ++i) csum += gs_lm[i].z;
        overall_conf = csum / 68.0;
        if (overall_conf < min_avg_conf) sample_valid = false;
    }

    float2 anchor_px = float2(0.0, 0.0);
    float size_px = 0.0;
    float geom_roll_rad = 0.0;
    float pos_conf = 0.0;
    bool geom_valid = false, pos_valid = false, scale_valid = false, rot_valid = false;

    if (sample_valid) {
        bool valid_box = IsFiniteVal(box_x) && IsFiniteVal(box_y) &&
                         IsFiniteVal(box_w) && IsFiniteVal(box_h) && box_w > 1.0 && box_h > 1.0;
        if (tracking_anchor == 3u) {
            if (valid_box) {
                anchor_px = float2(box_x + 0.5 * box_w, box_y + 0.5 * box_h);
                size_px = box_h;
                geom_roll_rad = pose_ok ? roll_rad : 0.0;
                pos_conf = overall_conf;
                pos_valid = true; scale_valid = true; rot_valid = pose_ok; geom_valid = true;
            }
        } else {
            uint eye_idx[4] = { 36, 39, 42, 45 };
            uint nose_idx[4] = { 27, 28, 29, 30 };
            float ewsum = 0.0, nwsum = 0.0;
            float2 esum = float2(0.0, 0.0), nsum = float2(0.0, 0.0);
            bool eye_ok = true, nose_ok = true;
            for (uint k = 0; k < 4; ++k) {
                float4 el = gs_lm[eye_idx[k]];
                float4 nl = gs_lm[nose_idx[k]];
                if (el.w < 0.5) eye_ok = false;
                if (nl.w < 0.5) nose_ok = false;
                float ec = clamp(el.z, 0.05, 1.0);
                float nc = clamp(nl.z, 0.05, 1.0);
                esum += el.xy * ec; ewsum += ec;
                nsum += nl.xy * nc; nwsum += nc;
            }
            if (eye_ok && nose_ok && ewsum > 1e-6 && nwsum > 1e-6) {
                float2 eye_mid = esum / ewsum;
                float2 nose_bridge = nsum / nwsum;
                float eye_conf = ewsum * 0.25;
                float nose_conf = nwsum * 0.25;
                pos_conf = 0.6 * eye_conf + 0.4 * nose_conf;
                if (tracking_anchor == 1u) anchor_px = nose_bridge;
                else if (tracking_anchor == 2u) anchor_px = eye_mid;
                else anchor_px = 0.6 * eye_mid + 0.4 * nose_bridge;
                pos_valid = IsFinite2(anchor_px);

                float fitted_sc = gs_fit_step.x;
                float2 t_fit = gs_fit_step.yz;
                if (geometry_mode != 0u && gs_fit_ok != 0 && IsFiniteVal(fitted_sc) && fitted_sc > 2.0) {
                    float3 ca = float3(0.0, -0.076, -0.052);
                    if (tracking_anchor == 1u) ca = float3(0.0, -0.19, 0.095);
                    else if (tracking_anchor == 2u) ca = float3(0.0, 0.0, -0.15);
                    float pax = r0.x * ca.x + r1.x * ca.y + r2.x * ca.z;
                    float pay = r0.y * ca.x + r1.y * ca.y + r2.y * ca.z;
                    float2 fa = float2(fitted_sc * pax + t_fit.x, fitted_sc * (-pay) + t_fit.y);
                    if (IsFinite2(fa)) anchor_px = fa;
                }

                uint rel_cnt = 0;
                float thresh = (geometry_mode == 0u) ? 0.1 : 0.001;
                for (uint i = 0; i < 68; ++i) if (gs_base_w[i] > thresh) ++rel_cnt;
                uint min_rel = (geometry_mode == 1u) ? 8u : 6u;
                float outer_dist = length(gs_lm[45].xy - gs_lm[36].xy);

                if (gs_fit_ok != 0 && IsFiniteVal(fitted_sc) && fitted_sc > 2.0) {
                    size_px = fitted_sc * 2.1;
                    scale_valid = (abs_yaw_deg <= 65.0) && (abs_pitch_deg <= 45.0) &&
                                  (gs_norm_res <= 0.25) && (rel_cnt >= min_rel);
                } else if (outer_dist > 2.0) {
                    size_px = outer_dist * 2.1;
                    scale_valid = (abs_yaw_deg <= 30.0) && (abs_pitch_deg <= 30.0);
                } else if (valid_box) {
                    size_px = box_h;
                    scale_valid = false;
                }

                if (pose_ok) {
                    geom_roll_rad = roll_rad;
                    rot_valid = IsFiniteVal(geom_roll_rad) && (abs_yaw_deg <= 75.0);
                } else {
                    float2 rec = 0.5 * (gs_lm[36].xy + gs_lm[39].xy);
                    float2 lec = 0.5 * (gs_lm[42].xy + gs_lm[45].xy);
                    float2 ed = lec - rec;
                    float edl = length(ed);
                    geom_roll_rad = (edl > 1.0) ? atan2(ed.y, ed.x) : 0.0;
                    rot_valid = (edl > 4.0) && (abs_yaw_deg <= 50.0);
                }
                geom_valid = pos_valid && IsFiniteVal(size_px) && IsFiniteVal(geom_roll_rad);
            }
        }
    }

    // -------------------------------------------------------------------------
    // GPU4.3: Persistent GPU Temporal State & Controllers (g_state[0..24])
    // -------------------------------------------------------------------------
    bool full_reset = ((reset_flags & 1u) != 0u) || (g_state[0].x < 0.5) || (uint(g_state[0].y) != generation);
    bool recalibrate = ((reset_flags & 2u) != 0u);
    if (full_reset) {
        for (uint s = 0; s < 25; ++s) g_state[s] = float4(0.0, 0.0, 0.0, 0.0);
        g_state[0] = float4(1.0, float(generation), 1.0, 0.0); // state = Acquiring (1)
        g_state[1] = float4(0.0, 0.0, 1.0, 0.0);
        g_state[2] = float4(0.0, 0.0, 1.0, 0.0);
        g_state[6] = float4(0.0, 0.0, 1.0, 0.0);
    }
    if (recalibrate) {
        g_state[2].y = 0.0; // scale_ref_valid = 0
        g_state[3].y = 0.0; // roll_ref_valid = 0
    }

    float W = float(max(src_w, 1u));
    float H = float(max(src_h, 1u));
    float Ow = float(max(out_w, 1u));
    float Oh = float(max(out_h, 1u));
    float b_scale = (src_w == out_w && src_h == out_h) ? 1.0 : min(Ow / W, Oh / H);

    // ScaleLockController
    float meas_scale_corr = 1.0;
    bool has_scale_meas = false;
    bool scale_sat = false;
    if (lock_scale == 0u) {
        g_state[2].w = 0.0; g_state[4].w = 0.0; g_state[2].z = 1.0;
        meas_scale_corr = 1.0; has_scale_meas = true;
    } else {
        if (g_state[2].w < 0.5) {
            g_state[2] = float4(0.0, 0.0, 1.0, 1.0);
            g_state[4].w = 0.0;
        }
        if (geom_valid && scale_valid && IsFiniteVal(size_px) && size_px > 1e-3 && b_scale > 1e-6 && out_h > 0u) {
            float raw_c = 1.0;
            if (scale_reference == 0u) {
                if (g_state[2].y < 0.5) { g_state[2].x = size_px; g_state[2].y = 1.0; }
                raw_c = g_state[2].x / size_px;
            } else {
                raw_c = (target_face_height * Oh) / (b_scale * size_px);
            }
            if (IsFiniteVal(raw_c) && raw_c > 0.0) {
                float cl = clamp(raw_c, scale_min_correction, scale_max_correction);
                scale_sat = (cl != raw_c);
                g_state[2].z = cl; g_state[4].w = 1.0;
                meas_scale_corr = cl; has_scale_meas = true;
            } else if (g_state[4].w > 0.5) {
                meas_scale_corr = g_state[2].z;
            }
        } else if (g_state[4].w > 0.5) {
            meas_scale_corr = g_state[2].z;
        }
    }

    // RollLockController
    float meas_theta = 0.0;
    bool has_rot_meas = false;
    bool roll_sat = false;
    if (lock_rotation == 0u) {
        g_state[3].w = 0.0; g_state[5].x = 0.0; g_state[3].z = 0.0;
        meas_theta = 0.0; has_rot_meas = true;
    } else {
        if (g_state[3].w < 0.5) {
            g_state[3] = float4(0.0, 0.0, 0.0, 1.0);
            g_state[5].x = 0.0;
        }
        if (geom_valid && rot_valid && IsFiniteVal(geom_roll_rad)) {
            float ref_roll = 0.0;
            if (rotation_reference == 1u) {
                if (g_state[3].y < 0.5) { g_state[3].x = WrapAnglePi(geom_roll_rad); g_state[3].y = 1.0; }
                ref_roll = g_state[3].x;
            }
            float diff = WrapAnglePi(ref_roll - geom_roll_rad);
            float raw_t = diff * rotation_strength;
            float max_rad = rotation_max_degrees * (kPi / 180.0);
            float cl = clamp(raw_t, -max_rad, max_rad);
            roll_sat = (cl != raw_t);
            g_state[3].z = cl; g_state[5].x = 1.0;
            meas_theta = cl; has_rot_meas = true;
        } else if (g_state[5].x > 0.5) {
            meas_theta = g_state[3].z;
        }
    }

    // MotionController
    float dt_eff = dt_sec;
    if (dt_eff > 0.5) {
        g_state[8].z = 0.0; g_state[9].z = 0.0;
        g_state[11].w = 0.0; g_state[12].y = 0.0;
        g_state[13].w = 0.0; g_state[12].w = 0.0;
        if (g_state[0].w > 0.5) {
            g_state[10].xy = g_state[1].xy;
            g_state[10].zw = float2(0.0, 0.0);
            g_state[8].w = 1.0;
        }
        dt_eff = 0.0;
    }

    float diag_len = length(float2(W, H));
    float2 baseline_center = float2(0.5 * W, 0.5 * H);
    float2 out_anchor = baseline_center;
    float out_scale = 1.0;
    float out_theta = 0.0;
    bool out_has_face = false;

    bool has_pos = geom_valid && pos_valid && IsFinite2(anchor_px);
    if (has_pos) {
        int st_i = int(g_state[0].z);
        bool first_lock = (g_state[0].w < 0.5) || (st_i == 1) || (st_i == 4);
        if (first_lock) {
            g_state[8].z = 0.0; g_state[9].z = 0.0;
            g_state[10].xy = anchor_px; g_state[10].zw = float2(0.0, 0.0); g_state[8].w = 1.0;
            g_state[11].w = 0.0; g_state[12].y = 0.0;
            g_state[13].w = 0.0; g_state[12].w = 0.0;
            g_state[4].y = 0.0; g_state[4].z = 0.0;
        }

        uint algo = smoothing_algorithm;
        if (algo == 0u && tracking_mode == 1u) algo = 2u;

        // 1. Position
        out_anchor = anchor_px;
        if (algo == 3u) {
            float inited = g_state[9].z;
            out_anchor.x = FilterLP1D(anchor_px.x, dt_eff, 0.1, g_state[9].x, inited);
            float inited_y = g_state[9].z;
            out_anchor.y = FilterLP1D(anchor_px.y, dt_eff, 0.1, g_state[9].y, inited_y);
            g_state[9].z = inited;
        } else if (tracking_mode == 2u && algo == 0u) {
            float dz_px = deadzone * max(W, H);
            float2 dz_t = first_lock ? anchor_px : ApplyDeadzone2D(anchor_px, g_state[1].xy, dz_px);
            if (g_state[8].w < 0.5 || dt_eff <= 0.0) {
                g_state[10].xy = dz_t; g_state[10].zw = float2(0.0, 0.0); g_state[8].w = 1.0;
                out_anchor = dz_t;
            } else {
                float cdt = clamp(dt_eff, 1e-4, 0.25);
                float resp = max(smooth_response_ms * 0.001, 1e-3);
                float omega = 4.0 / resp;
                float et = exp(-omega * cdt);
                float2 e = g_state[10].xy - dz_t;
                float2 j = g_state[10].zw + omega * e;
                g_state[10].xy = dz_t + (e + j * cdt) * et;
                g_state[10].zw = (g_state[10].zw - omega * j * cdt) * et;
                out_anchor = g_state[10].xy;
            }
        } else if (algo == 1u || (algo == 2u && adaptive_smoothing == 0u)) {
            float fc = PosSmoothingToMinCutoff(position_smoothing);
            float inited = g_state[9].z;
            out_anchor.x = FilterLP1D(anchor_px.x, dt_eff, fc, g_state[9].x, inited);
            float inited_y = g_state[9].z;
            out_anchor.y = FilterLP1D(anchor_px.y, dt_eff, fc, g_state[9].y, inited_y);
            g_state[9].z = inited;
        } else if (algo == 2u) {
            float min_fc = PosSmoothingToMinCutoff(position_smoothing);
            float r = clamp(motion_responsiveness, 0.0, 1.0);
            float beta = 1.5 * r * r;
            if (position_smoothing <= 0.0 && tracking_mode == 1u) {
                min_fc = adaptive_min_cutoff_hz;
                beta = adaptive_beta;
            }
            if (min_fc > 0.0) {
                if (responsive_motion_boost != 0u) {
                    if (pos_conf >= 0.30) beta = 45.0 * r * r;
                    if (!first_lock && dt_eff > 0.0) {
                        float tb = 0.0;
                        if (pos_conf >= 0.30) {
                            float err_px = length(anchor_px - g_state[1].xy);
                            float spd_n = err_px / (diag_len * max(dt_eff, 1e-4));
                            tb = max(clamp((err_px - 4.0) / 20.0, 0.0, 1.0),
                                     clamp((spd_n - 0.045) / 0.20, 0.0, 1.0));
                        }
                        float tau_b = (tb > g_state[4].z) ? 0.020 : 0.180;
                        float ab = clamp(dt_eff / (dt_eff + tau_b), 0.0, 1.0);
                        g_state[4].z += ab * (tb - g_state[4].z);
                        min_fc = min(min_fc + g_state[4].z * 35.0, kMaxEffectiveCutoffHz);
                    }
                }
                float dz_px = deadzone * max(W, H);
                float2 dz_t = first_lock ? anchor_px : ApplyDeadzone2D(anchor_px, g_state[1].xy, dz_px);
                float2 rp = g_state[7].xy, xp = g_state[7].zw, dxp = g_state[8].xy;
                float inited = g_state[8].z;
                float2 norm_out = FilterOneEuro2D(dz_t / diag_len, dt_eff, min_fc, beta, derivative_cutoff_hz,
                                                  rp, xp, dxp, inited);
                g_state[7].xy = rp; g_state[7].zw = xp; g_state[8].xy = dxp; g_state[8].z = inited;
                out_anchor = norm_out * diag_len;
            }
        }

        // 2. Scale
        out_scale = g_state[1].z;
        if (!has_scale_meas || !IsFiniteVal(meas_scale_corr) || meas_scale_corr <= 0.0) {
            if (g_state[0].w < 0.5) out_scale = 1.0;
        } else {
            float lr = log(meas_scale_corr);
            float lf = lr;
            if (algo == 3u) {
                lf = FilterLP1D(lr, dt_eff, 0.1, g_state[12].x, g_state[12].y);
            } else if (algo == 1u || (algo == 2u && adaptive_smoothing == 0u)) {
                float fc = ScaleSmoothingToMinCutoff(scale_smoothing);
                lf = FilterLP1D(lr, dt_eff, fc, g_state[12].x, g_state[12].y);
            } else if (algo == 2u) {
                float fc = ScaleSmoothingToMinCutoff(scale_smoothing);
                if (fc > 0.0) {
                    float r = clamp(motion_responsiveness, 0.0, 1.0);
                    lf = FilterOneEuro1D(lr, dt_eff, fc, 0.5 * r * r, derivative_cutoff_hz,
                                         g_state[11].x, g_state[11].y, g_state[11].z, g_state[11].w);
                }
            }
            out_scale = exp(lf);
        }

        // 3. Roll
        out_theta = g_state[1].w;
        if (!has_rot_meas || !IsFiniteVal(meas_theta)) {
            if (g_state[0].w < 0.5) out_theta = 0.0;
        } else {
            if (g_state[4].y < 0.5) {
                g_state[4].x = meas_theta; g_state[4].y = 1.0;
            } else {
                g_state[4].x += WrapAnglePi(meas_theta - g_state[4].x);
            }
            float ft = g_state[4].x;
            if (algo == 3u) {
                ft = FilterLP1D(g_state[4].x, dt_eff, 0.1, g_state[12].z, g_state[12].w);
            } else if (algo == 1u || (algo == 2u && adaptive_smoothing == 0u)) {
                float fc = RotSmoothingToMinCutoff(rotation_smoothing);
                ft = FilterLP1D(g_state[4].x, dt_eff, fc, g_state[12].z, g_state[12].w);
            } else if (algo == 2u) {
                float fc = RotSmoothingToMinCutoff(rotation_smoothing);
                if (fc > 0.0) {
                    float r = clamp(motion_responsiveness, 0.0, 1.0);
                    ft = FilterOneEuro1D(g_state[4].x, dt_eff, fc, 0.5 * r * r, derivative_cutoff_hz,
                                         g_state[13].x, g_state[13].y, g_state[13].z, g_state[13].w);
                }
            }
            out_theta = WrapAnglePi(ft);
        }

        g_state[1] = float4(out_anchor.x, out_anchor.y, out_scale, out_theta);
        g_state[0].w = 1.0; // has_held_pose
        g_state[0].z = 2.0; // Tracking
        out_has_face = true;
    } else {
        if (g_state[0].w < 0.5) {
            g_state[0].z = 1.0; // Acquiring
        } else {
            int st_i = int(g_state[0].z);
            if (st_i == 2) {
                g_state[0].z = 3.0; // Holding
                g_state[5].y = 0.0;
            } else {
                g_state[5].y += max(dt_eff, 0.0);
            }
            float hold_sec = float(lost_face_hold_ms) * 0.001;
            if (int(g_state[0].z) == 3) {
                if (lost_face_action == 1u || g_state[5].y < hold_sec) {
                    out_anchor = g_state[1].xy;
                    out_scale = g_state[1].z;
                    out_theta = g_state[1].w;
                    out_has_face = true;
                } else {
                    g_state[0].z = 4.0; // Returning
                    g_state[5].z = 0.0;
                    g_state[6] = g_state[1];
                }
            }
            if (int(g_state[0].z) == 4) {
                g_state[5].z += max(dt_eff, 0.0);
                float ret_sec = float(lost_face_return_ms) * 0.001;
                if (ret_sec <= 0.0 || g_state[5].z >= ret_sec) {
                    g_state[0].z = 1.0;
                    g_state[0].w = 0.0;
                    g_state[8].z = 0.0; g_state[9].z = 0.0;
                    g_state[10].xy = baseline_center; g_state[10].zw = float2(0.0, 0.0); g_state[8].w = 1.0;
                    g_state[11].w = 0.0; g_state[12].y = 0.0;
                    g_state[13].w = 0.0; g_state[12].w = 0.0;
                    g_state[4].y = 0.0;
                } else {
                    float u = g_state[5].z / ret_sec;
                    float t = u * u * (3.0 - 2.0 * u);
                    out_anchor = lerp(g_state[6].xy, baseline_center, t);
                    out_scale = lerp(g_state[6].z, 1.0, t);
                    out_theta = g_state[6].w * (1.0 - t);
                    g_state[1] = float4(out_anchor.x, out_anchor.y, out_scale, out_theta);
                    out_has_face = true;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // GPU4.4a: Stabilization Affine + Clamp Solver -> texels [0..1]
    // -------------------------------------------------------------------------
    float4 inv_mat = float4(1.0, 0.0, 0.0, 1.0);
    float2 inv_off = float2(0.0, 0.0);
    float clamp_inf = 0.0;

    if (forced_200px_diag > 0.5) {
        float2 tgt = float2(0.5 * Ow + 200.0, 0.5 * Oh);
        float4 M = MakeLinear(b_scale * max(zoom, 0.01), 0.0, mirror_horizontal != 0u);
        float2 D = tgt - MulMat2(M, baseline_center);
        inv_mat = InvertMat2(M);
        inv_off = -MulMat2(inv_mat, D);
    } else {
        float z_eff = (IsFiniteVal(zoom) && zoom > 0.0) ? zoom : 1.0;
        bool any_lock = (lock_position != 0u) || (lock_scale != 0u) || (lock_rotation != 0u);
        bool use_face = out_has_face && any_lock && IsFinite2(out_anchor);
        float2 eff_anc = baseline_center;
        float2 tgt = float2(0.5 * Ow, 0.5 * Oh);
        float c_eff = 1.0;
        float th_eff = 0.0;
        if (use_face) {
            eff_anc = out_anchor;
            c_eff = (lock_scale != 0u && IsFiniteVal(out_scale) && out_scale > 0.0) ? out_scale : 1.0;
            th_eff = (lock_rotation != 0u && IsFiniteVal(out_theta)) ? out_theta : 0.0;
            if (lock_position != 0u) {
                tgt = float2(target_x * Ow, target_y * Oh);
            } else {
                float dx = b_scale * z_eff * (eff_anc.x - baseline_center.x);
                tgt = float2(0.5 * Ow + ((mirror_horizontal != 0u) ? -dx : dx),
                             0.5 * Oh + b_scale * z_eff * (eff_anc.y - baseline_center.y));
            }
        }
        float used_th = th_eff;
        float used_c = c_eff;
        float4 M_sol = MakeLinear(b_scale * z_eff * used_c, used_th, mirror_horizontal != 0u);
        float2 D_sol = tgt - MulMat2(M_sol, eff_anc);

        if (edge_handling == 2u) {
            float4 B0 = InvertMat2(M_sol);
            if (!BoundsFeasible(ComputeClampBounds(W, H, Ow, Oh, B0))) {
                if (abs(used_th) > 1e-5) {
                    float4 B_z = InvertMat2(MakeLinear(b_scale * z_eff * used_c, 0.0, mirror_horizontal != 0u));
                    if (BoundsFeasible(ComputeClampBounds(W, H, Ow, Oh, B_z))) {
                        float lo = 0.0, hi = 1.0;
                        for (uint i = 0; i < 16; ++i) {
                            float mid = 0.5 * (lo + hi);
                            float4 Bt = InvertMat2(MakeLinear(b_scale * z_eff * used_c, th_eff * mid, mirror_horizontal != 0u));
                            if (BoundsFeasible(ComputeClampBounds(W, H, Ow, Oh, Bt))) lo = mid; else hi = mid;
                        }
                        used_th = th_eff * lo;
                    } else {
                        used_th = 0.0;
                    }
                }
                float4 B1 = InvertMat2(MakeLinear(b_scale * z_eff * used_c, used_th, mirror_horizontal != 0u));
                if (!BoundsFeasible(ComputeClampBounds(W, H, Ow, Oh, B1)) && abs(used_c - 1.0) > 1e-5) {
                    float4 B_1 = InvertMat2(MakeLinear(b_scale * z_eff, used_th, mirror_horizontal != 0u));
                    if (BoundsFeasible(ComputeClampBounds(W, H, Ow, Oh, B_1))) {
                        float lo = 0.0, hi = 1.0;
                        for (uint i = 0; i < 16; ++i) {
                            float mid = 0.5 * (lo + hi);
                            float ct = 1.0 + (c_eff - 1.0) * mid;
                            float4 Bt = InvertMat2(MakeLinear(b_scale * z_eff * ct, used_th, mirror_horizontal != 0u));
                            if (BoundsFeasible(ComputeClampBounds(W, H, Ow, Oh, Bt))) lo = mid; else hi = mid;
                        }
                        used_c = 1.0 + (c_eff - 1.0) * lo;
                    } else {
                        used_c = 1.0;
                    }
                }
                M_sol = MakeLinear(b_scale * z_eff * used_c, used_th, mirror_horizontal != 0u);
                D_sol = tgt - MulMat2(M_sol, eff_anc);
            }
            float4 Bf = InvertMat2(M_sol);
            float4 bnd = ComputeClampBounds(W, H, Ow, Oh, Bf);
            float2 k = -MulMat2(Bf, D_sol);
            if (bnd.x <= bnd.y + 1e-4) k.x = clamp(k.x, min(bnd.x, bnd.y), max(bnd.x, bnd.y));
            else { clamp_inf = 1.0; k.x = 0.5 * (bnd.x + bnd.y); }
            if (bnd.z <= bnd.w + 1e-4) k.y = clamp(k.y, min(bnd.z, bnd.w), max(bnd.z, bnd.w));
            else { clamp_inf = 1.0; k.y = 0.5 * (bnd.z + bnd.w); }
            D_sol = -MulMat2(M_sol, k);
        }
        inv_mat = InvertMat2(M_sol);
        inv_off = -MulMat2(inv_mat, D_sol);
    }

    g_param_tex[uint2(0, 0)] = inv_mat;
    g_param_tex[uint2(1, 0)] = float4(inv_off.x, inv_off.y, 1.0, clamp_inf);

    // -------------------------------------------------------------------------
    // GPU4.4b: FX1-FX4 Facial Deformation Parameters -> texels [2..26] & [48]
    // -------------------------------------------------------------------------
    bool reye_ok = false, leye_ok = false, nose_ok2 = false, cont_ok = false, mouth_ok2 = false, brows_ok = false;
    float2 reye_c = float2(0.0, 0.0), reye_u = float2(1.0, 0.0), leye_c = float2(0.0, 0.0), leye_u = float2(1.0, 0.0);
    float reye_w = 0.0, reye_conf = 0.0, leye_w = 0.0, leye_conf = 0.0;
    float2 nose_btop = float2(0.0, 0.0), nose_sub = float2(0.0, 0.0), nose_c = float2(0.0, 0.0), nose_rw = float2(0.0, 0.0), nose_lw = float2(0.0, 0.0);
    float nose_w = 0.0, nose_l = 0.0, nose_conf = 0.0;
    float2 mouth_c = float2(0.0, 0.0), mouth_u = float2(1.0, 0.0);
    float mouth_w = 0.0, mouth_h = 0.0, mouth_open = 0.0, mouth_conf = 0.0;
    float cont_conf = 0.0, brows_conf = 0.0, rbrow_w = 0.0, lbrow_w = 0.0;

    if (sample_valid) {
        if (gs_lm[36].w > 0.5 && gs_lm[37].w > 0.5 && gs_lm[38].w > 0.5 &&
            gs_lm[39].w > 0.5 && gs_lm[40].w > 0.5 && gs_lm[41].w > 0.5) {
            reye_w = length(gs_lm[39].xy - gs_lm[36].xy);
            float2 cm = 0.5 * (gs_lm[36].xy + gs_lm[39].xy);
            float2 lm = 0.25 * (gs_lm[37].xy + gs_lm[38].xy + gs_lm[40].xy + gs_lm[41].xy);
            reye_c = 0.80 * cm + 0.20 * lm;
            reye_conf = (gs_lm[36].z + gs_lm[37].z + gs_lm[38].z + gs_lm[39].z + gs_lm[40].z + gs_lm[41].z) / 6.0;
            float2 eu = gs_lm[39].xy - gs_lm[36].xy;
            float el = length(eu);
            if (el > 1.0) {
                eu /= el; if (eu.x < 0.0) eu = -eu;
                reye_u = eu;
                reye_ok = (reye_w > 2.0) && (reye_conf >= 0.05);
            }
        }
        if (gs_lm[45].w > 0.5 && gs_lm[44].w > 0.5 && gs_lm[43].w > 0.5 &&
            gs_lm[42].w > 0.5 && gs_lm[47].w > 0.5 && gs_lm[46].w > 0.5) {
            leye_w = length(gs_lm[42].xy - gs_lm[45].xy);
            float2 cm = 0.5 * (gs_lm[45].xy + gs_lm[42].xy);
            float2 lm = 0.25 * (gs_lm[44].xy + gs_lm[43].xy + gs_lm[47].xy + gs_lm[46].xy);
            leye_c = 0.80 * cm + 0.20 * lm;
            leye_conf = (gs_lm[45].z + gs_lm[44].z + gs_lm[43].z + gs_lm[42].z + gs_lm[47].z + gs_lm[46].z) / 6.0;
            float2 eu = gs_lm[42].xy - gs_lm[45].xy;
            float el = length(eu);
            if (el > 1.0) {
                eu /= el; if (eu.x < 0.0) eu = -eu;
                leye_u = eu;
                leye_ok = (leye_w > 2.0) && (leye_conf >= 0.05);
            }
        }
        if (gs_lm[27].w > 0.5 && gs_lm[28].w > 0.5 && gs_lm[30].w > 0.5 &&
            gs_lm[31].w > 0.5 && gs_lm[33].w > 0.5 && gs_lm[35].w > 0.5) {
            nose_btop = gs_lm[27].xy; nose_sub = gs_lm[33].xy;
            nose_rw = gs_lm[31].xy; nose_lw = gs_lm[35].xy;
            nose_w = length(nose_lw - nose_rw);
            nose_l = length(nose_sub - nose_btop);
            nose_c = 0.55 * gs_lm[30].xy + 0.45 * nose_sub;
            nose_conf = (gs_lm[27].z + gs_lm[28].z + gs_lm[30].z + gs_lm[31].z + gs_lm[33].z + gs_lm[35].z) / 6.0;
            nose_ok2 = (nose_w > 2.0) && (nose_l > 2.0) && (nose_conf >= 0.05);
        }
        cont_ok = true;
        float csum_c = 0.0;
        for (uint ci = 0; ci < 17; ++ci) {
            if (gs_lm[ci].w < 0.5) cont_ok = false;
            csum_c += gs_lm[ci].z;
        }
        cont_conf = csum_c / 17.0;
        cont_ok = cont_ok && (cont_conf >= 0.05);

        if (gs_lm[48].w > 0.5 && gs_lm[54].w > 0.5 && gs_lm[51].w > 0.5 &&
            gs_lm[57].w > 0.5 && gs_lm[62].w > 0.5 && gs_lm[66].w > 0.5) {
            mouth_w = length(gs_lm[54].xy - gs_lm[48].xy);
            float mh_in = length(gs_lm[66].xy - gs_lm[62].xy);
            float mh_out = length(gs_lm[57].xy - gs_lm[51].xy);
            mouth_h = max(mh_out, 2.0);
            mouth_c = 0.25 * (gs_lm[48].xy + gs_lm[54].xy + gs_lm[51].xy + gs_lm[57].xy);
            mouth_open = mh_in / max(mouth_w, 2.0);
            mouth_conf = (gs_lm[48].z + gs_lm[54].z + gs_lm[51].z + gs_lm[57].z + gs_lm[62].z + gs_lm[66].z) / 6.0;
            mouth_ok2 = (mouth_w > 2.0) && (mouth_conf >= 0.05);
            float2 mu = gs_lm[54].xy - gs_lm[48].xy;
            float ml = length(mu);
            if (ml > 2.0) {
                mu /= ml; if (mu.x < 0.0) mu = -mu;
                mouth_u = mu;
            } else {
                mouth_ok2 = false;
            }
        }
        if (gs_lm[17].w > 0.5 && gs_lm[19].w > 0.5 && gs_lm[21].w > 0.5 &&
            gs_lm[22].w > 0.5 && gs_lm[24].w > 0.5 && gs_lm[26].w > 0.5) {
            brows_conf = (gs_lm[17].z + gs_lm[19].z + gs_lm[21].z + gs_lm[22].z + gs_lm[24].z + gs_lm[26].z) / 6.0;
            rbrow_w = length(gs_lm[21].xy - gs_lm[17].xy);
            lbrow_w = length(gs_lm[26].xy - gs_lm[22].xy);
            brows_ok = (brows_conf >= 0.05);
        }
    }

    float yaw_deg_fx = yaw_rad * (180.0 / kPi);
    float abs_yaw_fx = abs(yaw_deg_fx);
    float dt_fx = (dt_eff > 0.0) ? dt_eff : 0.0;
    float fade_a = LpfAlphaSimple(6.0, dt_fx);

    // Eyes (FX1 + FX4.3)
    bool eye_en = (fx_reshape_enabled != 0u) && (fx_reshape_strength > 0.001) &&
                  ((fx_eye_independent != 0u ? (abs(fx_eye_left_size) > 0.001 || abs(fx_eye_right_size) > 0.001)
                                             : (abs(fx_eye_size) > 0.001)) ||
                   abs(fx_eye_spacing) > 0.001 || abs(fx_eye_vertical) > 0.001 ||
                   abs(fx_eye_width) > 0.001 || abs(fx_eye_height) > 0.001 || abs(fx_eye_tilt) > 0.001);
    bool re_act = false, le_act = false;
    float4 re_cr = float4(0, 0, 1, 1), re_ax = float4(1, 0, 0, 0), re_st = float4(0, 0, 0, 0);
    float4 le_cr = float4(0, 0, 1, 1), le_ax = float4(1, 0, 0, 0), le_st = float4(0, 0, 0, 0);

    if (eye_en) {
        for (uint eidx = 0; eidx < 2; ++eidx) {
            bool is_left = (eidx == 1u);
            uint s0 = is_left ? 16u : 14u;
            uint s1 = is_left ? 17u : 15u;
            bool ok_e = is_left ? leye_ok : reye_ok;
            if (!sample_valid) {
                g_state[s0].zw *= (1.0 - fade_a);
                g_state[s1].xyz *= (1.0 - fade_a);
            } else if (ok_e) {
                float ew = is_left ? leye_w : reye_w;
                float ec = is_left ? leye_conf : reye_conf;
                float2 eu = is_left ? leye_u : reye_u;
                float2 ev = float2(-eu.y, eu.x);
                float spct = (fx_eye_independent != 0u) ? (is_left ? fx_eye_left_size : fx_eye_right_size) : fx_eye_size;
                float trx = max(1.20 * ew, 6.0);
                float try_v = max(0.95 * ew, 5.0);
                float pvis = 1.0;
                bool occ = (is_left && yaw_deg_fx > 25.0) || (!is_left && yaw_deg_fx < -25.0);
                if (occ) pvis = 1.0 - 0.85 * clamp((abs_yaw_fx - 25.0) / 40.0, 0.0, 1.0);
                else if (abs_yaw_fx > 45.0) pvis = 1.0 - 0.50 * clamp((abs_yaw_fx - 45.0) / 30.0, 0.0, 1.0);
                float eff = fx_reshape_strength * pvis * clamp((ec - 0.10) / 0.45, 0.0, 1.0);
                float tgx = clamp(clamp(spct + 0.70 * fx_eye_width, -1.15, 1.15) * eff * 0.42, -0.45, 0.45);
                float tgy = clamp(clamp(spct + 0.70 * fx_eye_height, -1.15, 1.15) * eff * 0.42, -0.45, 0.45);
                float su = (is_left ? -1.0 : 1.0) * clamp(fx_eye_spacing, -1.0, 1.0) * eff * (0.14 * trx);
                float sv = clamp(fx_eye_vertical, -1.0, 1.0) * eff * (0.14 * try_v);
                float tsx = eu.x * su + ev.x * sv;
                float tsy = eu.y * su + ev.y * sv;
                float ttilt = (is_left ? 1.0 : -1.0) * clamp(fx_eye_tilt, -1.0, 1.0) * eff * (8.0 * kPi / 180.0);
                if (g_state[s1].w < 0.5) {
                    g_state[s0] = float4(trx, try_v, tgx, tgy);
                    g_state[s1] = float4(tsx, tsy, ttilt, 1.0);
                } else {
                    float ar = LpfAlphaSimple(2.5, dt_fx);
                    float ag = LpfAlphaSimple(10.0, dt_fx);
                    g_state[s0].xy += ar * (float2(trx, try_v) - g_state[s0].xy);
                    g_state[s0].zw += ag * (float2(tgx, tgy) - g_state[s0].zw);
                    g_state[s1].xyz += ag * (float3(tsx, tsy, ttilt) - g_state[s1].xyz);
                }
            }
            bool act = ok_e && (abs(g_state[s0].z) > 0.002 || abs(g_state[s0].w) > 0.002 ||
                                length(g_state[s1].xy) > 0.1 || abs(g_state[s1].z) > 0.002);
            if (!is_left) {
                re_act = act;
                re_cr = float4(reye_c, g_state[s0].xy);
                re_ax = float4(reye_u, act ? g_state[s0].z : 0.0, act ? g_state[s0].w : 0.0);
                re_st = float4(g_state[s1].xy, g_state[s1].z, 0.0);
            } else {
                le_act = act;
                le_cr = float4(leye_c, g_state[s0].xy);
                le_ax = float4(leye_u, act ? g_state[s0].z : 0.0, act ? g_state[s0].w : 0.0);
                le_st = float4(g_state[s1].xy, g_state[s1].z, 0.0);
            }
        }
    }

    // Nose (FX2)
    bool nose_en = (fx_reshape_enabled != 0u) && (fx_reshape_strength > 0.001) &&
                   (abs(fx_nose_size) > 0.001 || abs(fx_nose_width) > 0.001 || abs(fx_nose_length) > 0.001);
    bool nose_act = false;
    float4 nose_cr = float4(0, 0, 1, 1), nose_ax = float4(1, 0, 0, 0), nose_v_p = float4(0, 1, 0, 0);
    if (nose_en && nose_ok2) {
        float2 nv = normalize(nose_sub - nose_btop);
        float2 nu = float2(nv.y, -nv.x);
        float trx = max(1.25 * nose_w, 8.0);
        float try_v = max(0.85 * nose_l, 8.0);
        float yax = 1.0 - 0.65 * clamp((abs_yaw_fx - 30.0) / 40.0, 0.0, 1.0);
        float yay = 1.0 - 0.45 * clamp((abs_yaw_fx - 40.0) / 35.0, 0.0, 1.0);
        float cs = clamp((nose_conf - 0.10) / 0.45, 0.0, 1.0);
        float tgx = clamp(clamp(fx_nose_size + fx_nose_width, -1.25, 1.25) * fx_reshape_strength * 0.36 * yax * cs, -0.42, 0.42);
        float tgy = clamp(clamp(fx_nose_size + fx_nose_length, -1.25, 1.25) * fx_reshape_strength * 0.36 * yay * cs, -0.42, 0.42);
        if (g_state[19].x < 0.5) {
            g_state[18] = float4(trx, try_v, tgx, tgy);
            g_state[19].x = 1.0;
        } else {
            float ar = LpfAlphaSimple(3.0, dt_fx);
            float ag = LpfAlphaSimple(10.0, dt_fx);
            g_state[18].xy += ar * (float2(trx, try_v) - g_state[18].xy);
            g_state[18].zw += ag * (float2(tgx, tgy) - g_state[18].zw);
        }
        nose_act = (abs(g_state[18].z) > 0.002 || abs(g_state[18].w) > 0.002);
        nose_cr = float4(nose_c, g_state[18].xy);
        nose_ax = float4(nu, nose_act ? g_state[18].z : 0.0, nose_act ? g_state[18].w : 0.0);
        nose_v_p = float4(nv, 0.0, 0.0);
    }

    // Mouth (FX4.2)
    bool mouth_en = (fx_reshape_enabled != 0u) && (fx_reshape_strength > 0.001) &&
                    (abs(fx_lip_size) > 0.001 || abs(fx_lip_thickness) > 0.001 || abs(fx_mouth_width) > 0.001);
    bool mouth_act = false;
    float4 mouth_cr = float4(0, 0, 1, 1), mouth_ax = float4(1, 0, 0, 0);
    if (mouth_en && mouth_ok2) {
        float trx = max(0.85 * mouth_w, 10.0);
        float try_v = max(max(1.35 * mouth_h, 0.36 * mouth_w), 8.0);
        float pvis = 1.0 - 0.65 * clamp((abs_yaw_fx - 35.0) / 35.0, 0.0, 1.0);
        float cs = clamp((mouth_conf - 0.10) / 0.45, 0.0, 1.0);
        float oatt = 1.0 - 0.50 * clamp((mouth_open - 0.18) / 0.25, 0.0, 1.0);
        float eff = fx_reshape_strength * pvis * cs;
        float tgx = clamp(clamp(0.75 * fx_lip_size + fx_mouth_width, -1.25, 1.25) * eff * 0.32, -0.36, 0.36);
        float tgy = clamp(clamp(fx_lip_size + fx_lip_thickness, -1.25, 1.25) * eff * oatt * 0.32, -0.36, 0.36);
        if (g_state[19].y < 0.5) {
            g_state[20] = float4(trx, try_v, tgx, tgy);
            g_state[19].y = 1.0;
        } else {
            float ar = LpfAlphaSimple(4.0, dt_fx);
            float ag = LpfAlphaSimple(12.0, dt_fx);
            g_state[20].xy += ar * (float2(trx, try_v) - g_state[20].xy);
            g_state[20].zw += ag * (float2(tgx, tgy) - g_state[20].zw);
        }
        mouth_act = (abs(g_state[20].z) > 0.002 || abs(g_state[20].w) > 0.002);
        mouth_cr = float4(mouth_c, g_state[20].xy);
        mouth_ax = float4(mouth_u, mouth_act ? g_state[20].z : 0.0, mouth_act ? g_state[20].w : 0.0);
    }

    // Face Width, Jaw, Cheekbone & Chin (FX3 + FX4.1 + FX4.4)
    bool cont_en = (fx_reshape_enabled != 0u) && (fx_reshape_strength > 0.001) &&
                   (abs(fx_face_width) > 0.001 || abs(fx_cheek_width) > 0.001 ||
                    abs(fx_lower_face_width) > 0.001 || abs(fx_jaw_width) > 0.001 ||
                    abs(fx_jaw_shape) > 0.001 || abs(fx_cheekbone_width) > 0.001 ||
                    abs(fx_chin_length) > 0.001 || abs(fx_chin_width) > 0.001);
    bool fw_act = false, chin_act = false;
    float4 c_cr[4]; float4 c_du[4];
    for (uint z = 0; z < 4; ++z) { c_cr[z] = float4(0, 0, 1, 1); c_du[z] = float4(0, 0, 1, 0); }
    float2 fv_axis = float2(0.0, 1.0);
    float4 chin_cr = float4(0, 0, 1, 1), chin_ax = float4(1, 0, 0, 0), chin_sv = float4(0, 0, 0, 1);

    if (cont_en && cont_ok && nose_ok2) {
        float2 va = normalize(nose_sub - nose_btop);
        float2 ua = float2(va.y, -va.x);
        if (dot(gs_lm[16].xy - gs_lm[0].xy, ua) < 0.0) ua = -ua;
        fv_axis = va;
        float raw_fw = length(gs_lm[14].xy - gs_lm[2].xy);
        if (raw_fw > 8.0) {
            float sp_att = mouth_ok2 ? (1.0 - 0.35 * clamp((mouth_open - 0.14) / 0.22, 0.0, 1.0)) : 1.0;
            float cheek_req = clamp(fx_face_width + fx_cheek_width + 0.65 * fx_cheekbone_width, -1.25, 1.25);
            float jaw_req = clamp(fx_face_width + fx_lower_face_width + 0.75 * fx_jaw_width + 0.45 * fx_jaw_shape, -1.25, 1.25);
            float2 ctrs[4] = {
                (gs_lm[1].xy + gs_lm[2].xy + gs_lm[3].xy) / 3.0,
                (gs_lm[13].xy + gs_lm[14].xy + gs_lm[15].xy) / 3.0,
                (gs_lm[4].xy + gs_lm[5].xy + gs_lm[6].xy) / 3.0,
                (gs_lm[10].xy + gs_lm[11].xy + gs_lm[12].xy) / 3.0
            };
            float reqs[4] = { cheek_req, cheek_req, jaw_req * sp_att, jaw_req * sp_att };
            float osgn[4] = { -1.0, 1.0, -1.0, 1.0 };
            if (g_state[19].z < 0.5) g_state[21].x = raw_fw;
            else g_state[21].x += LpfAlphaSimple(3.0, dt_fx) * (raw_fw - g_state[21].x);
            float sfw = g_state[21].x;
            float cs = clamp((cont_conf - 0.10) / 0.45, 0.0, 1.0);
            float astr = LpfAlphaSimple(10.0, dt_fx);

            for (uint zi = 0; zi < 4; ++zi) {
                bool is_l = (zi == 1u || zi == 3u);
                float rx = max((zi < 2u ? 0.25 : 0.23) * sfw, 10.0);
                float ry = max((zi < 2u ? 0.34 : 0.32) * sfw, 12.0);
                float pvis = 1.0;
                bool occ = (is_l && yaw_deg_fx > 20.0) || (!is_l && yaw_deg_fx < -20.0);
                if (occ) pvis = 1.0 - 0.90 * clamp((abs_yaw_fx - 20.0) / 35.0, 0.0, 1.0);
                else if (abs_yaw_fx > 45.0) pvis = 1.0 - 0.45 * clamp((abs_yaw_fx - 45.0) / 30.0, 0.0, 1.0);
                float ts = clamp(reqs[zi] * fx_reshape_strength * pvis * cs, -1.0, 1.0);
                float ss = ts;
                if (zi == 0u) { if (g_state[19].z < 0.5) g_state[21].y = ts; else g_state[21].y += astr * (ts - g_state[21].y); ss = g_state[21].y; }
                else if (zi == 1u) { if (g_state[19].z < 0.5) g_state[21].z = ts; else g_state[21].z += astr * (ts - g_state[21].z); ss = g_state[21].z; }
                else if (zi == 2u) { if (g_state[19].z < 0.5) g_state[21].w = ts; else g_state[21].w += astr * (ts - g_state[21].w); ss = g_state[21].w; }
                else { if (g_state[19].z < 0.5) g_state[22].x = ts; else g_state[22].x += astr * (ts - g_state[22].x); ss = g_state[22].x; }
                float imag = -osgn[zi] * ss * (0.15 * rx);
                bool zact = (abs(imag) > 0.1);
                c_cr[zi] = float4(ctrs[zi], rx, ry);
                c_du[zi] = float4(zact ? ua * imag : float2(0.0, 0.0), ua);
                if (zact) fw_act = true;
            }

            float ch_rx = max(0.28 * sfw, 10.0);
            float ch_ry = max(0.22 * sfw, 8.0);
            float ch_vis = 1.0 - 0.55 * clamp((abs_yaw_fx - 35.0) / 35.0, 0.0, 1.0);
            float ch_eff = fx_reshape_strength * ch_vis * cs * sp_att;
            float t_cgx = clamp(fx_chin_width, -1.0, 1.0) * ch_eff * 0.34;
            float t_csy = -clamp(fx_chin_length, -1.0, 1.0) * ch_eff * (0.14 * ch_ry);
            if (g_state[19].z < 0.5) { g_state[22].y = t_cgx; g_state[22].z = t_csy; }
            else { g_state[22].y += astr * (t_cgx - g_state[22].y); g_state[22].z += astr * (t_csy - g_state[22].z); }
            chin_act = (abs(g_state[22].y) > 0.002 || abs(g_state[22].z) > 0.1);
            chin_cr = float4(gs_lm[8].xy - va * (0.06 * sfw), ch_rx, ch_ry);
            chin_ax = float4(ua, chin_act ? g_state[22].y : 0.0, 0.0);
            chin_sv = float4(va * g_state[22].z, va);
            g_state[19].z = 1.0;
        }
    }

    g_param_tex[uint2(2, 0)] = float4((re_act || le_act) ? 1.0 : 0.0, nose_act ? 1.0 : 0.0, fw_act ? 1.0 : 0.0, mouth_act ? 1.0 : 0.0);
    g_param_tex[uint2(3, 0)] = float4(chin_act ? 1.0 : 0.0, float(use_disp_map_hint), 0.0, 0.0);
    g_param_tex[uint2(4, 0)] = re_cr;
    g_param_tex[uint2(5, 0)] = re_ax;
    g_param_tex[uint2(6, 0)] = re_st;
    g_param_tex[uint2(7, 0)] = le_cr;
    g_param_tex[uint2(8, 0)] = le_ax;
    g_param_tex[uint2(9, 0)] = le_st;
    g_param_tex[uint2(10, 0)] = nose_cr;
    g_param_tex[uint2(11, 0)] = nose_ax;
    g_param_tex[uint2(12, 0)] = nose_v_p;
    g_param_tex[uint2(13, 0)] = mouth_cr;
    g_param_tex[uint2(14, 0)] = mouth_ax;
    g_param_tex[uint2(15, 0)] = chin_cr;
    g_param_tex[uint2(16, 0)] = chin_ax;
    g_param_tex[uint2(17, 0)] = chin_sv;
    g_param_tex[uint2(18, 0)] = c_cr[0];
    g_param_tex[uint2(19, 0)] = c_du[0];
    g_param_tex[uint2(20, 0)] = c_cr[1];
    g_param_tex[uint2(21, 0)] = c_du[1];
    g_param_tex[uint2(22, 0)] = c_cr[2];
    g_param_tex[uint2(23, 0)] = c_du[2];
    g_param_tex[uint2(24, 0)] = c_cr[3];
    g_param_tex[uint2(25, 0)] = c_du[3];
    g_param_tex[uint2(26, 0)] = float4(fv_axis, 0.0, 0.0);

    // -------------------------------------------------------------------------
    // GPU4.4c: FX5 Beauty Mask & Shader Parameters -> texels [27..47] & [48]
    // -------------------------------------------------------------------------
    float4 b_flags_out = float4(0, 0, 0, 0);
    float4 b_roi_out = float4(0, 0, W, H);
    float4 b_face_cr_out = float4(0, 0, 1, 1);
    float4 b_face_uv_out = float4(1, 0, 0, 1);
    float4 b_tex_out = float4(0, 1, 0, 0);
    float4 b_col_out = float4(0, 0, 0, 0);
    float4 b_ret_out = float4(0, 0, 0, 0);
    float4 b_re_cr = float4(0, 0, 2, 2), b_re_ax = float4(1, 0, 0, 0);
    float4 b_le_cr = float4(0, 0, 2, 2), b_le_ax = float4(1, 0, 0, 0);
    float4 b_rb_cr = float4(0, 0, 2, 2), b_lb_cr = float4(0, 0, 2, 2);
    float4 b_mo_cr = float4(0, 0, 2, 2), b_no_cr = float4(0, 0, 2, 2);
    float4 b_ue_r = float4(0, 0, 2, 2), b_ue_l = float4(0, 0, 2, 2);
    float4 b_eb_r = float4(0, 0, 2, 2), b_eb_l = float4(0, 0, 2, 2);
    float4 b_th_cr = float4(0, 0, 2, 2), b_th_st = float4(0, 0, 0, 0);

    if (sample_valid && cont_ok && nose_ok2) {
        float2 b_v = normalize(nose_sub - nose_btop);
        float2 b_u = float2(b_v.y, -b_v.x);
        if (dot(gs_lm[16].xy - gs_lm[0].xy, b_u) < 0.0) b_u = -b_u;
        float fw_m = length(gs_lm[15].xy - gs_lm[1].xy);
        float lh_m = length(gs_lm[8].xy - nose_btop);
        float top_scale = 1.0 + clamp(beauty_mask_top, -0.50, 0.50);
        float width_scale = 1.0 + clamp(beauty_mask_width, -0.50, 0.50);
        float2 fh_top = nose_btop - b_v * (0.48 * top_scale * lh_m);
        float2 fc_m = 0.5 * (fh_top + gs_lm[8].xy);
        float r_rx = max(0.50 * fw_m * width_scale, 12.0);
        float r_ry = max(0.52 * (lh_m * (1.0 + 0.48 * top_scale)), 14.0);
        if (g_state[19].w < 0.5) {
            g_state[23] = float4(r_rx, r_ry, 1.0, 0.0);
            g_state[19].w = 1.0;
        } else {
            g_state[23].xy += LpfAlphaSimple(3.5, dt_fx) * (float2(r_rx, r_ry) - g_state[23].xy);
            g_state[23].z += LpfAlphaSimple(12.0, dt_fx) * (1.0 - g_state[23].z);
        }
        float s_rx = g_state[23].x, s_ry = g_state[23].y;
        float b_pvis = 1.0 - 0.35 * clamp((abs_yaw_fx - 65.0) / 25.0, 0.0, 1.0);
        float b_conf = clamp((overall_conf - 0.10) / 0.45, 0.0, 1.0) * g_state[23].z;

        b_face_cr_out = float4(fc_m, s_rx, s_ry);
        b_face_uv_out = float4(b_u, b_v);

        if (reye_ok) {
            float2 ev = float2(-reye_u.y, reye_u.x);
            b_re_cr = float4(reye_c, max(0.80 * reye_w, 2.0), max(0.52 * reye_w, 2.0));
            b_re_ax = float4(reye_u, 1.0, 0.0);
            b_ue_r = float4(reye_c + ev * (0.56 * reye_w), max(0.78 * reye_w, 2.0), max(0.34 * reye_w, 2.0));
            b_eb_r = float4(reye_c, max(0.58 * reye_w, 2.0), max(0.28 * reye_w, 2.0));
        }
        if (leye_ok) {
            float2 ev = float2(-leye_u.y, leye_u.x);
            b_le_cr = float4(leye_c, max(0.80 * leye_w, 2.0), max(0.52 * leye_w, 2.0));
            b_le_ax = float4(leye_u, 1.0, 0.0);
            b_ue_l = float4(leye_c + ev * (0.56 * leye_w), max(0.78 * leye_w, 2.0), max(0.34 * leye_w, 2.0));
            b_eb_l = float4(leye_c, max(0.58 * leye_w, 2.0), max(0.28 * leye_w, 2.0));
        }
        if (brows_ok) {
            b_rb_cr = float4(gs_lm[19].xy, max(0.62 * rbrow_w, 2.0), max(0.22 * rbrow_w, 2.0));
            b_lb_cr = float4(gs_lm[24].xy, max(0.62 * lbrow_w, 2.0), max(0.22 * lbrow_w, 2.0));
        }
        b_no_cr = float4(0.5 * (nose_rw + nose_lw), max(0.58 * nose_w, 2.0), max(0.30 * nose_w, 2.0));
        if (mouth_ok2) {
            b_mo_cr = float4(mouth_c, max(0.60 * mouth_w, 2.0), max(max(0.68 * mouth_h, 0.24 * mouth_w), 2.0));
            if (mouth_open > 0.12) {
                float2 ic = 0.5 * (gs_lm[62].xy + gs_lm[66].xy);
                float ih = length(gs_lm[66].xy - gs_lm[62].xy);
                float ow = clamp((mouth_open - 0.12) / 0.10, 0.0, 1.0);
                b_th_cr = float4(ic, max(0.42 * mouth_w, 2.0), max(0.55 * ih, 3.5));
                b_th_st = float4(ow, 0.0, 0.0, 0.0);
            }
        }

        float min_x = fh_top.x, max_x = fh_top.x;
        float min_y = fh_top.y, max_y = fh_top.y;
        float2 fh_l = fh_top - b_u * (0.5 * fw_m);
        float2 fh_r = fh_top + b_u * (0.5 * fw_m);
        min_x = min(min_x, min(fh_l.x, fh_r.x));
        max_x = max(max_x, max(fh_l.x, fh_r.x));
        min_y = min(min_y, min(fh_l.y, fh_r.y));
        max_y = max(max_y, max(fh_l.y, fh_r.y));
        for (uint li = 0; li < 68; ++li) {
            if (gs_lm[li].w > 0.5) {
                min_x = min(min_x, gs_lm[li].x);
                max_x = max(max_x, gs_lm[li].x);
                min_y = min(min_y, gs_lm[li].y);
                max_y = max(max_y, gs_lm[li].y);
            }
        }
        float span_x = max(max_x - min_x, 20.0);
        float span_y = max(max_y - min_y, 20.0);
        float pad_side = span_x * (0.35 + max(beauty_mask_width, 0.0) * 0.60);
        float pad_top = span_y * (0.30 + max(beauty_mask_top, 0.0) * 0.65);
        float pad_bot = span_y * 0.25;
        float rx0 = floor(clamp(min_x - pad_side, 0.0, max(W - 1.0, 0.0)));
        float ry0 = floor(clamp(min_y - pad_top, 0.0, max(H - 1.0, 0.0)));
        float rx1 = ceil(clamp(max_x + pad_side, rx0 + 2.0, W));
        float ry1 = ceil(clamp(max_y + pad_bot, ry0 + 2.0, H));
        b_roi_out = float4(rx0, ry0, max(2.0, rx1 - rx0), max(2.0, ry1 - ry0));

        float m_eff = clamp(beauty_master_strength, 0.0, 1.0) * b_conf * b_pvis;
        if (beauty_enabled != 0u && m_eff > 0.01) {
            float sm = clamp(beauty_skin_smoothing * m_eff, 0.0, 1.0);
            float dp = clamp(beauty_detail_preservation, 0.0, 1.0);
            float bl = clamp(beauty_blemish_softening * m_eff, 0.0, 1.0);
            float ev = clamp(beauty_tone_evenness * m_eff, 0.0, 1.0);
            float br = clamp(beauty_skin_brightness * m_eff, -1.0, 1.0);
            float wm = clamp(beauty_skin_warmth * m_eff, -1.0, 1.0);
            float st = clamp(beauty_skin_saturation * m_eff, -1.0, 1.0);
            float sh = clamp(beauty_shine_reduction * m_eff, 0.0, 1.0);
            float ue = clamp(beauty_under_eye * m_eff, 0.0, 1.0);
            float eb = clamp(beauty_eye_brightening * m_eff, 0.0, 1.0);
            float tw = clamp(beauty_teeth_whitening * m_eff, 0.0, 1.0);

            b_tex_out = float4(sm, dp, bl, ev);
            b_col_out = float4(br, wm, st, sh);
            b_ret_out = float4(ue, eb, tw, 0.0);
            b_flags_out = float4(
                (sm > 0.005 || bl > 0.005 || ev > 0.005) ? 1.0 : 0.0,
                (abs(br) > 0.005 || abs(wm) > 0.005 || abs(st) > 0.005 || sh > 0.005) ? 1.0 : 0.0,
                (ue > 0.005 || eb > 0.005 || tw > 0.005) ? 1.0 : 0.0,
                0.0);
        } else {
            b_flags_out.w = 0.0;
        }
    } else if (box_w > 1.0 && box_h > 1.0) {
        float px = box_w * 0.45, py = box_h * 0.45;
        float rx0 = max(0.0, box_x - px), ry0 = max(0.0, box_y - py);
        float rx1 = min(W, box_x + box_w + px), ry1 = min(H, box_y + box_h + py);
        b_roi_out = float4(rx0, ry0, max(1.0, rx1 - rx0), max(1.0, ry1 - ry0));
    }

    g_param_tex[uint2(27, 0)] = b_flags_out;
    g_param_tex[uint2(28, 0)] = b_roi_out;
    g_param_tex[uint2(29, 0)] = b_face_cr_out;
    g_param_tex[uint2(30, 0)] = b_face_uv_out;
    g_param_tex[uint2(31, 0)] = b_tex_out;
    g_param_tex[uint2(32, 0)] = b_col_out;
    g_param_tex[uint2(33, 0)] = b_ret_out;
    g_param_tex[uint2(34, 0)] = b_re_cr;
    g_param_tex[uint2(35, 0)] = b_re_ax;
    g_param_tex[uint2(36, 0)] = b_le_cr;
    g_param_tex[uint2(37, 0)] = b_le_ax;
    g_param_tex[uint2(38, 0)] = b_rb_cr;
    g_param_tex[uint2(39, 0)] = b_lb_cr;
    g_param_tex[uint2(40, 0)] = b_mo_cr;
    g_param_tex[uint2(41, 0)] = b_no_cr;
    g_param_tex[uint2(42, 0)] = b_ue_r;
    g_param_tex[uint2(43, 0)] = b_ue_l;
    g_param_tex[uint2(44, 0)] = b_eb_r;
    g_param_tex[uint2(45, 0)] = b_eb_l;
    g_param_tex[uint2(46, 0)] = b_th_cr;
    g_param_tex[uint2(47, 0)] = b_th_st;
    g_param_tex[uint2(48, 0)] = b_roi_out;

    // Telemetry slots [49..51] (never read back during ordinary rendering)
    g_param_tex[uint2(49, 0)] = float4(anchor_px.x, anchor_px.y, out_anchor.x, out_anchor.y);
    g_param_tex[uint2(50, 0)] = float4(size_px, out_scale, geom_roll_rad, out_theta);
    g_param_tex[uint2(51, 0)] = float4(yaw_rad, pitch_rad, gs_norm_res, g_state[0].z);
}
