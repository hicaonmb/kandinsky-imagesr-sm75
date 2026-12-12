#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cudnn.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_map>

namespace {

inline void check_cudnn(cudnnStatus_t s, const char* msg) {
    if (s != CUDNN_STATUS_SUCCESS) {
        TORCH_CHECK(false, "cuDNN error (", msg, "): ", cudnnGetErrorString(s));
    }
}

struct PlanKey {
    int n, c_in, h, w, c_out, kh, kw, sh, sw, ph, pw;
    bool operator==(const PlanKey& o) const {
        return n == o.n && c_in == o.c_in && h == o.h && w == o.w && c_out == o.c_out &&
               kh == o.kh && kw == o.kw && sh == o.sh && sw == o.sw && ph == o.ph && pw == o.pw;
    }
};

struct PlanKeyHash {
    size_t operator()(const PlanKey& k) const {
        size_t h = 0;
        auto mix = [&](int v) { h ^= std::hash<int>{}(v) + 0x9e3779b9 + (h << 6) + (h >> 2); };
        mix(k.n); mix(k.c_in); mix(k.h); mix(k.w); mix(k.c_out);
        mix(k.kh); mix(k.kw); mix(k.sh); mix(k.sw); mix(k.ph); mix(k.pw);
        return h;
    }
};

struct Plan {
    cudnnTensorDescriptor_t x_desc = nullptr;
    cudnnFilterDescriptor_t w_desc = nullptr;
    cudnnConvolutionDescriptor_t conv_desc = nullptr;
    cudnnTensorDescriptor_t y_desc = nullptr;
    cudnnConvolutionFwdAlgo_t algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
    size_t ws_size = 0;
    int out_h = 0, out_w = 0;
};

static std::mutex g_mu;
struct DeviceCtx {
    cudnnHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_cap = 0;
    std::unordered_map<PlanKey, Plan, PlanKeyHash> plans;
};

static std::unordered_map<int, DeviceCtx> g_ctx;

DeviceCtx& get_ctx(int dev, cudaStream_t stream) {
    auto& ctx = g_ctx[dev];
    if (!ctx.handle) check_cudnn(cudnnCreate(&ctx.handle), "cudnnCreate");
    check_cudnn(cudnnSetStream(ctx.handle, stream), "cudnnSetStream");
    return ctx;
}

void* ensure_workspace(DeviceCtx& ctx, size_t bytes) {
    if (bytes == 0) return nullptr;
    if (bytes > ctx.workspace_cap) {
        if (ctx.workspace) cudaFree(ctx.workspace);
        cudaError_t err = cudaMalloc(&ctx.workspace, bytes);
        TORCH_CHECK(err == cudaSuccess, "cudaMalloc workspace failed: ", cudaGetErrorString(err));
        ctx.workspace_cap = bytes;
    }
    return ctx.workspace;
}

Plan& get_plan(DeviceCtx& ctx, const PlanKey& k) {
    auto it = ctx.plans.find(k);
    if (it != ctx.plans.end()) return it->second;

    Plan p;
    check_cudnn(cudnnCreateTensorDescriptor(&p.x_desc), "x_desc");
    check_cudnn(cudnnCreateFilterDescriptor(&p.w_desc), "w_desc");
    check_cudnn(cudnnCreateConvolutionDescriptor(&p.conv_desc), "conv_desc");
    check_cudnn(cudnnCreateTensorDescriptor(&p.y_desc), "y_desc");

    check_cudnn(cudnnSetTensor4dDescriptor(p.x_desc, CUDNN_TENSOR_NCHW_VECT_C, CUDNN_DATA_INT8x32,
                                           k.n, k.c_in, k.h, k.w), "set x");
    check_cudnn(cudnnSetFilter4dDescriptor(p.w_desc, CUDNN_DATA_INT8x32, CUDNN_TENSOR_NCHW_VECT_C,
                                           k.c_out, k.c_in, k.kh, k.kw), "set w");
    check_cudnn(cudnnSetConvolution2dDescriptor(p.conv_desc, k.ph, k.pw, k.sh, k.sw, 1, 1,
                                                CUDNN_CROSS_CORRELATION, CUDNN_DATA_INT32), "set conv");
    check_cudnn(cudnnSetConvolutionMathType(p.conv_desc, CUDNN_TENSOR_OP_MATH), "set math");

    int on = 0, oc = 0;
    check_cudnn(cudnnGetConvolution2dForwardOutputDim(
        p.conv_desc, p.x_desc, p.w_desc, &on, &oc, &p.out_h, &p.out_w), "out dim");
    check_cudnn(cudnnSetTensor4dDescriptor(p.y_desc, CUDNN_TENSOR_NCHW_VECT_C, CUDNN_DATA_INT8x32,
                                           on, oc, p.out_h, p.out_w), "set y");

    p.algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
    check_cudnn(cudnnGetConvolutionForwardWorkspaceSize(
        ctx.handle, p.x_desc, p.w_desc, p.conv_desc, p.y_desc, p.algo, &p.ws_size), "ws");
    auto [ins, _] = ctx.plans.emplace(k, p);
    return ins->second;
}

// Fast coalesced shared-memory tiled transpose + quantize:
//   NCHW fp16 [N, C, H, W] -> NCHW_VECT_C int8x32 [N, C/32, H*W, 32]
// Block handles a 32-channel x 32-spatial tile.
// Reads are 100% coalesced along spatial axis; writes are 100% coalesced along channel axis.
__global__ void pack_fp16_nchw_to_int8x32_tiled(
    const __half* __restrict__ x,
    int8_t* __restrict__ y,
    float inv_scale,
    int n, int c, int64_t hw
) {
    __shared__ int8_t smem[32][33];  // +1 pad avoids bank conflicts

    int tx = threadIdx.x;  // 0..31
    int ty = threadIdx.y;  // 0..7 (each thread handles 4 rows)

    int64_t spatial_base = (int64_t)blockIdx.x * 32;
    int cv = blockIdx.y;   // 0..c/32-1
    int bi = blockIdx.z;   // 0..n-1

    int c_base = cv << 5;
    int64_t sp = spatial_base + tx;
    int64_t batch_base = (int64_t)bi * c * hw;

    // 1) Coalesced load along spatial axis, quantize in registers, store transposed in smem
    if (sp < hw) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = ty + (i << 3);  // 0..31 channel offset
            float v = __half2float(x[batch_base + (int64_t)(c_base + row) * hw + sp]) * inv_scale;
            int q = __float2int_rn(v);
            q = max(-127, min(127, q));
            smem[tx][row] = static_cast<int8_t>(q);
        }
    }
    __syncthreads();

    // 2) Coalesced write along channel axis (32 consecutive int8 bytes per spatial position)
    int c_vec = c >> 5;
    int64_t y_base = ((int64_t)bi * c_vec + cv) * hw;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = ty + (i << 3);  // 0..31 spatial offset within tile
        int64_t out_sp = spatial_base + row;
        if (out_sp < hw) {
            y[(y_base + out_sp) * 32 + tx] = smem[row][tx];
        }
    }
}

// Fast coalesced shared-memory tiled transpose + dequantize + bias:
//   NCHW_VECT_C int8x32 [N, C/32, H*W, 32] -> NCHW fp16 [N, C, H, W]
__global__ void unpack_int8x32_to_fp16_nchw_tiled(
    const int8_t* __restrict__ x,
    const __half* __restrict__ bias,
    __half* __restrict__ y,
    float out_scale,
    int n, int c, int64_t hw
) {
    __shared__ int8_t smem[32][33];

    int tx = threadIdx.x;  // 0..31
    int ty = threadIdx.y;  // 0..7

    int64_t spatial_base = (int64_t)blockIdx.x * 32;
    int cv = blockIdx.y;
    int bi = blockIdx.z;

    int c_vec = c >> 5;
    int c_base = cv << 5;
    int64_t x_base = ((int64_t)bi * c_vec + cv) * hw;

    // 1) Coalesced load along channel axis
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = ty + (i << 3);  // spatial offset within tile
        int64_t in_sp = spatial_base + row;
        if (in_sp < hw) {
            smem[tx][row] = x[(x_base + in_sp) * 32 + tx];
        }
    }
    __syncthreads();

    // 2) Coalesced write along spatial axis with dequant + optional bias
    int64_t sp = spatial_base + tx;
    int64_t batch_base = (int64_t)bi * c * hw;
    if (sp < hw) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = ty + (i << 3);  // channel offset 0..31
            int ch = c_base + row;
            float v = static_cast<float>(smem[row][tx]) * out_scale;
            if (bias) v += __half2float(bias[ch]);
            y[batch_base + (int64_t)ch * hw + sp] = __float2half_rn(v);
        }
    }
}

// Fast dynamic absmax (half2 vectorized)
__global__ void fp16_absmax_kernel(const __half* __restrict__ x, float* __restrict__ out_max, int64_t n) {
    __shared__ float sdata[256];
    float local_max = 0.0f;
    int64_t tid = threadIdx.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + tid;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const __half2* x2 = reinterpret_cast<const __half2*>(x);
    int64_t n2 = n >> 1;
    for (int64_t i = idx; i < n2; i += stride) {
        float2 f2 = __half22float2(x2[i]);
        local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }
    sdata[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    if (tid == 0 && sdata[0] > 0.0f) {
        atomicMax(reinterpret_cast<unsigned int*>(out_max), __float_as_uint(sdata[0]));
    }
}

__global__ void pack_fp16_nchw_to_int8x32_tiled_dyn(
    const __half* __restrict__ x,
    int8_t* __restrict__ y,
    const float* __restrict__ absmax,
    int n, int c, int64_t hw
) {
    __shared__ int8_t smem[32][33];
    float m = *absmax;
    float inv_scale = (m > 1e-8f) ? (127.0f / m) : 0.0f;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int64_t spatial_base = (int64_t)blockIdx.x * 32;
    int cv = blockIdx.y;
    int bi = blockIdx.z;
    int c_base = cv << 5;
    int64_t sp = spatial_base + tx;
    int64_t batch_base = (int64_t)bi * c * hw;

    if (sp < hw) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = ty + (i << 3);
            float v = __half2float(x[batch_base + (int64_t)(c_base + row) * hw + sp]) * inv_scale;
            int q = __float2int_rn(v);
            smem[tx][row] = static_cast<int8_t>(max(-127, min(127, q)));
        }
    }
    __syncthreads();

    int c_vec = c >> 5;
    int64_t y_base = ((int64_t)bi * c_vec + cv) * hw;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = ty + (i << 3);
        int64_t out_sp = spatial_base + row;
        if (out_sp < hw) {
            y[(y_base + out_sp) * 32 + tx] = smem[row][tx];
        }
    }
}

__global__ void unpack_int8x32_to_fp16_nchw_tiled_dyn(
    const int8_t* __restrict__ x,
    const __half* __restrict__ bias,
    __half* __restrict__ y,
    const float* __restrict__ x_absmax,
    float w_scale_div,
    int n, int c, int64_t hw
) {
    __shared__ int8_t smem[32][33];
    float m = *x_absmax;
    float out_scale = (m > 1e-8f) ? (m * w_scale_div) : 0.0f;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int64_t spatial_base = (int64_t)blockIdx.x * 32;
    int cv = blockIdx.y;
    int bi = blockIdx.z;
    int c_vec = c >> 5;
    int c_base = cv << 5;
    int64_t x_base = ((int64_t)bi * c_vec + cv) * hw;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = ty + (i << 3);
        int64_t in_sp = spatial_base + row;
        if (in_sp < hw) {
            smem[tx][row] = x[(x_base + in_sp) * 32 + tx];
        }
    }
    __syncthreads();

    int64_t sp = spatial_base + tx;
    int64_t batch_base = (int64_t)bi * c * hw;
    if (sp < hw) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = ty + (i << 3);
            int ch = c_base + row;
            float v = static_cast<float>(smem[row][tx]) * out_scale;
            if (bias) v += __half2float(bias[ch]);
            y[batch_base + (int64_t)ch * hw + sp] = __float2half_rn(v);
        }
    }
}

// Fast per-channel-scale unpack (supports per-channel output scaling after static/dynamic pack).
__global__ void unpack_int8x32_to_fp16_nchw_tiled_perch(
    const int8_t* __restrict__ x,
    const float* __restrict__ out_scales,  // [C_out]
    const __half* __restrict__ bias,
    __half* __restrict__ y,
    int n, int c, int64_t hw
) {
    __shared__ int8_t smem[32][33];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int64_t spatial_base = (int64_t)blockIdx.x * 32;
    int cv = blockIdx.y;
    int bi = blockIdx.z;
    int c_vec = c >> 5;
    int c_base = cv << 5;
    int64_t x_base = ((int64_t)bi * c_vec + cv) * hw;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = ty + (i << 3);
        int64_t in_sp = spatial_base + row;
        if (in_sp < hw) {
            smem[tx][row] = x[(x_base + in_sp) * 32 + tx];
        }
    }
    __syncthreads();

    int64_t sp = spatial_base + tx;
    int64_t batch_base = (int64_t)bi * c * hw;
    if (sp < hw) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = ty + (i << 3);
            int ch = c_base + row;
            float v = static_cast<float>(smem[row][tx]) * out_scales[ch];
            if (bias) v += __half2float(bias[ch]);
            y[batch_base + (int64_t)ch * hw + sp] = __float2half_rn(v);
        }
    }
}

} // namespace

// Static-scale fast path: zero absmax reduction, coalesced shared-memory pack/unpack.
torch::Tensor int8x32_conv2d_fp16_static(
    torch::Tensor x_fp16,
    torch::Tensor w_packed,
    c10::optional<torch::Tensor> bias_fp16,
    int c_out, int kh, int kw,
    int sh, int sw, int ph, int pw,
    double x_absmax_ref,
    double alpha_conv,
    double out_dequant_scale
) {
    c10::cuda::CUDAGuard guard(x_fp16.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int n = x_fp16.size(0), c_in = x_fp16.size(1), h = x_fp16.size(2), w = x_fp16.size(3);
    int64_t hw_in = (int64_t)h * w;

    auto x_q = torch::empty({x_fp16.numel()}, x_fp16.options().dtype(torch::kInt8));
    dim3 block(32, 8);
    dim3 grid_in((unsigned)((hw_in + 31) / 32), (unsigned)(c_in >> 5), (unsigned)n);
    float inv_scale = (x_absmax_ref > 1e-8) ? static_cast<float>(127.0 / x_absmax_ref) : 0.0f;
    pack_fp16_nchw_to_int8x32_tiled<<<grid_in, block, 0, stream>>>(
        reinterpret_cast<const __half*>(x_fp16.data_ptr<at::Half>()),
        x_q.data_ptr<int8_t>(), inv_scale, n, c_in, hw_in);

    PlanKey key{n, c_in, h, w, c_out, kh, kw, sh, sw, ph, pw};
    std::lock_guard<std::mutex> lk(g_mu);
    DeviceCtx& ctx = get_ctx(x_fp16.device().index(), stream);
    Plan& p = get_plan(ctx, key);
    void* ws_ptr = ensure_workspace(ctx, p.ws_size);

    int64_t hw_out = (int64_t)p.out_h * p.out_w;
    auto y_q = torch::empty({(int64_t)n * c_out * hw_out}, x_fp16.options().dtype(torch::kInt8));
    float alpha = static_cast<float>(alpha_conv), beta = 0.0f;
    check_cudnn(cudnnConvolutionForward(
        ctx.handle, &alpha, p.x_desc, x_q.data_ptr(),
        p.w_desc, w_packed.data_ptr(),
        p.conv_desc, p.algo, ws_ptr, p.ws_size,
        &beta, p.y_desc, y_q.data_ptr()), "cudnnConvolutionForward");

    auto y_fp16 = torch::empty({n, c_out, p.out_h, p.out_w}, x_fp16.options());
    const __half* bias_ptr = (bias_fp16.has_value() && bias_fp16->defined())
        ? reinterpret_cast<const __half*>(bias_fp16->data_ptr<at::Half>()) : nullptr;
    dim3 grid_out((unsigned)((hw_out + 31) / 32), (unsigned)(c_out >> 5), (unsigned)n);
    unpack_int8x32_to_fp16_nchw_tiled<<<grid_out, block, 0, stream>>>(
        y_q.data_ptr<int8_t>(), bias_ptr,
        reinterpret_cast<__half*>(y_fp16.data_ptr<at::Half>()),
        static_cast<float>(out_dequant_scale), n, c_out, hw_out);
    return y_fp16;
}

// Dynamic-absmax path with coalesced shared-memory pack/unpack.
torch::Tensor int8x32_conv2d_fp16(
    torch::Tensor x_fp16,
    torch::Tensor w_packed,
    c10::optional<torch::Tensor> bias_fp16,
    int c_out, int kh, int kw,
    int sh, int sw, int ph, int pw,
    double alpha_conv,
    double out_dequant_scale
) {
    c10::cuda::CUDAGuard guard(x_fp16.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int n = x_fp16.size(0), c_in = x_fp16.size(1), h = x_fp16.size(2), w = x_fp16.size(3);
    int64_t n_el = x_fp16.numel();
    int64_t hw_in = (int64_t)h * w;

    auto x_max = torch::zeros({1}, x_fp16.options().dtype(torch::kFloat32));
    int max_blocks = (int)std::min<int64_t>((n_el / 2 + 255) / 256, 256);
    if (max_blocks < 1) max_blocks = 1;
    fp16_absmax_kernel<<<max_blocks, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x_fp16.data_ptr<at::Half>()),
        x_max.data_ptr<float>(), n_el);

    auto x_q = torch::empty({n_el}, x_fp16.options().dtype(torch::kInt8));
    dim3 block(32, 8);
    dim3 grid_in((unsigned)((hw_in + 31) / 32), (unsigned)(c_in >> 5), (unsigned)n);
    pack_fp16_nchw_to_int8x32_tiled_dyn<<<grid_in, block, 0, stream>>>(
        reinterpret_cast<const __half*>(x_fp16.data_ptr<at::Half>()),
        x_q.data_ptr<int8_t>(), x_max.data_ptr<float>(), n, c_in, hw_in);

    PlanKey key{n, c_in, h, w, c_out, kh, kw, sh, sw, ph, pw};
    std::lock_guard<std::mutex> lk(g_mu);
    DeviceCtx& ctx = get_ctx(x_fp16.device().index(), stream);
    Plan& p = get_plan(ctx, key);
    void* ws_ptr = ensure_workspace(ctx, p.ws_size);

    int64_t hw_out = (int64_t)p.out_h * p.out_w;
    auto y_q = torch::empty({(int64_t)n * c_out * hw_out}, x_fp16.options().dtype(torch::kInt8));
    float alpha = static_cast<float>(alpha_conv), beta = 0.0f;
    check_cudnn(cudnnConvolutionForward(
        ctx.handle, &alpha, p.x_desc, x_q.data_ptr(),
        p.w_desc, w_packed.data_ptr(),
        p.conv_desc, p.algo, ws_ptr, p.ws_size,
        &beta, p.y_desc, y_q.data_ptr()), "cudnnConvolutionForward");

    auto y_fp16 = torch::empty({n, c_out, p.out_h, p.out_w}, x_fp16.options());
    const __half* bias_ptr = (bias_fp16.has_value() && bias_fp16->defined())
        ? reinterpret_cast<const __half*>(bias_fp16->data_ptr<at::Half>()) : nullptr;
    dim3 grid_out((unsigned)((hw_out + 31) / 32), (unsigned)(c_out >> 5), (unsigned)n);
    float scale_factor = static_cast<float>(out_dequant_scale) / 127.0f;
    unpack_int8x32_to_fp16_nchw_tiled_dyn<<<grid_out, block, 0, stream>>>(
        y_q.data_ptr<int8_t>(), bias_ptr,
        reinterpret_cast<__half*>(y_fp16.data_ptr<at::Half>()),
        x_max.data_ptr<float>(), scale_factor, n, c_out, hw_out);
    return y_fp16;
}

// Raw INT8x32 -> INT8x32 cuDNN IMMA Conv2d (no pack, no unpack).
torch::Tensor int8x32_conv2d_raw(
    torch::Tensor x_q,
    torch::Tensor w_packed,
    int n, int c_in, int h, int w,
    int c_out, int kh, int kw,
    int sh, int sw, int ph, int pw,
    double alpha_conv
) {
    c10::cuda::CUDAGuard guard(x_q.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    PlanKey key{n, c_in, h, w, c_out, kh, kw, sh, sw, ph, pw};
    std::lock_guard<std::mutex> lk(g_mu);
    DeviceCtx& ctx = get_ctx(x_q.device().index(), stream);
    Plan& p = get_plan(ctx, key);
    void* ws_ptr = ensure_workspace(ctx, p.ws_size);

    int64_t out_el = (int64_t)n * c_out * p.out_h * p.out_w;
    auto y_q = torch::empty({out_el}, x_q.options().dtype(torch::kInt8));
    float alpha = static_cast<float>(alpha_conv), beta = 0.0f;
    check_cudnn(cudnnConvolutionForward(
        ctx.handle, &alpha, p.x_desc, x_q.data_ptr(),
        p.w_desc, w_packed.data_ptr(),
        p.conv_desc, p.algo, ws_ptr, p.ws_size,
        &beta, p.y_desc, y_q.data_ptr()), "cudnnConvolutionForward(raw)");
    return y_q;
}

// Pack NCHW fp16 -> INT8x32 only.
torch::Tensor pack_nchw_fp16_to_int8x32(torch::Tensor x_fp16, double x_absmax_ref) {
    c10::cuda::CUDAGuard guard(x_fp16.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int n = x_fp16.size(0), c = x_fp16.size(1), h = x_fp16.size(2), w = x_fp16.size(3);
    int64_t hw = (int64_t)h * w;
    auto x_q = torch::empty({x_fp16.numel()}, x_fp16.options().dtype(torch::kInt8));
    dim3 block(32, 8);
    dim3 grid((unsigned)((hw + 31) / 32), (unsigned)(c >> 5), (unsigned)n);
    float inv_scale = (x_absmax_ref > 1e-8) ? static_cast<float>(127.0 / x_absmax_ref) : 0.0f;
    pack_fp16_nchw_to_int8x32_tiled<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(x_fp16.data_ptr<at::Half>()),
        x_q.data_ptr<int8_t>(), inv_scale, n, c, hw);
    return x_q;
}

// Optimized GroupNorm stats for INT8x32 when 32 % c_per_g == 0 (FLUX: C=128/256/512, groups=32 => c_per_g=4/8/16).
// Reads 32 consecutive int8 bytes coalesced along the channel axis.
__global__ void gn_stats_int8x32_vec_kernel(
    const int8_t* __restrict__ x_q,
    const __half* __restrict__ bias,
    float* __restrict__ group_sum,
    float* __restrict__ group_sq,
    float in_scale,
    int n, int c, int64_t hw, int num_groups
) {
    int cv = blockIdx.y;
    int bi = blockIdx.z;
    int c_vec = c >> 5;
    int c_per_g = c / num_groups;        // 4, 8, or 16
    int g_per_cv = 32 / c_per_g;         // 8, 4, or 2
    int g_base = cv * g_per_cv;
    int c_base = cv << 5;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;

    float bval = bias ? __half2float(bias[c_base + lane]) : 0.0f;
    int64_t x_base = ((int64_t)bi * c_vec + cv) * hw;

    float lsum = 0.0f, lsq = 0.0f;
    for (int64_t sp = (int64_t)blockIdx.x * n_warps + warp; sp < hw; sp += (int64_t)gridDim.x * n_warps) {
        int8_t q = x_q[(x_base + sp) * 32 + lane];
        float v = static_cast<float>(q) * in_scale + bval;
        lsum += v;
        lsq += v * v;
    }

    __shared__ float ssum[8][32], ssq[8][32];
    ssum[warp][lane] = lsum;
    ssq[warp][lane] = lsq;
    __syncthreads();
    if (warp == 0) {
        float cs = 0.0f, cq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < n_warps) { cs += ssum[w][lane]; cq += ssq[w][lane]; }
        }
        for (int off = c_per_g >> 1; off > 0; off >>= 1) {
            cs += __shfl_down_sync(0xffffffff, cs, off);
            cq += __shfl_down_sync(0xffffffff, cq, off);
        }
        if ((lane % c_per_g) == 0) {
            int g = g_base + lane / c_per_g;
            int gid = bi * num_groups + g;
            atomicAdd(&group_sum[gid], cs);
            atomicAdd(&group_sq[gid], cq);
        }
    }
}

__global__ void gn_silu_int8x32_apply_kernel(
    const int8_t* __restrict__ x_q,
    const __half* __restrict__ bias,
    const float* __restrict__ group_sum,
    const float* __restrict__ group_sq,
    const __half* __restrict__ gn_w,
    const __half* __restrict__ gn_b,
    int8_t* __restrict__ y_q,
    float in_scale, float out_inv_scale, float eps,
    int n, int c, int64_t hw, int num_groups
) {
    int c_vec = c >> 5;
    int c_per_g = c / num_groups;
    int64_t total_vec = (int64_t)n * c_vec * hw;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int64_t vidx = (int64_t)blockIdx.x * (blockDim.x >> 5) + warp;
    if (vidx >= total_vec) return;

    int64_t t = vidx / hw;
    int cv = t % c_vec;
    int bi = t / c_vec;

    int ch = (cv << 5) + lane;
    int g = ch / c_per_g;
    int gid = bi * num_groups + g;
    float inv_cnt = 1.0f / static_cast<float>((int64_t)c_per_g * hw);
    float mean = group_sum[gid] * inv_cnt;
    float var = fmaxf(group_sq[gid] * inv_cnt - mean * mean, 0.0f);
    float rstd = rsqrtf(var + eps);

    int8_t q = x_q[(vidx << 5) + lane];
    float v = static_cast<float>(q) * in_scale;
    if (bias) v += __half2float(bias[ch]);
    v = (v - mean) * rstd;
    if (gn_w) v *= __half2float(gn_w[ch]);
    if (gn_b) v += __half2float(gn_b[ch]);
    v = v / (1.0f + __expf(-v));
    int qout = __float2int_rn(v * out_inv_scale);
    y_q[(vidx << 5) + lane] = static_cast<int8_t>(max(-127, min(127, qout)));
}

torch::Tensor gn_silu_int8x32_to_int8x32(
    torch::Tensor x_q,
    c10::optional<torch::Tensor> bias_fp16,
    torch::Tensor gn_weight_fp16,
    torch::Tensor gn_bias_fp16,
    int n, int c, int h, int w, int num_groups,
    double eps, double in_scale, double out_absmax_ref
) {
    c10::cuda::CUDAGuard guard(x_q.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t hw = (int64_t)h * w;
    int c_vec = c >> 5;
    int c_per_g = c / num_groups;
    TORCH_CHECK((32 % c_per_g) == 0 && c_per_g <= 32, "Expected 32 % (C/G) == 0");

    auto gsum = torch::zeros({n * num_groups}, x_q.options().dtype(torch::kFloat32));
    auto gsq = torch::zeros({n * num_groups}, x_q.options().dtype(torch::kFloat32));
    const __half* bias_ptr = (bias_fp16.has_value() && bias_fp16->defined())
        ? reinterpret_cast<const __half*>(bias_fp16->data_ptr<at::Half>()) : nullptr;

    int stat_blocks_x = (int)std::min<int64_t>((hw + 63) / 64, 64);
    if (stat_blocks_x < 1) stat_blocks_x = 1;
    dim3 sg(stat_blocks_x, c_vec, n);
    gn_stats_int8x32_vec_kernel<<<sg, 256, 0, stream>>>(
        x_q.data_ptr<int8_t>(), bias_ptr,
        gsum.data_ptr<float>(), gsq.data_ptr<float>(),
        static_cast<float>(in_scale), n, c, hw, num_groups);

    auto y_q = torch::empty_like(x_q);
    int64_t total_vec = (int64_t)n * c_vec * hw;
    int warps_per_blk = 8;
    int apply_blocks = (int)((total_vec + warps_per_blk - 1) / warps_per_blk);
    float out_inv_scale = (out_absmax_ref > 1e-8) ? static_cast<float>(127.0 / out_absmax_ref) : 0.0f;
    gn_silu_int8x32_apply_kernel<<<apply_blocks, warps_per_blk * 32, 0, stream>>>(
        x_q.data_ptr<int8_t>(), bias_ptr,
        gsum.data_ptr<float>(), gsq.data_ptr<float>(),
        reinterpret_cast<const __half*>(gn_weight_fp16.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(gn_bias_fp16.data_ptr<at::Half>()),
        y_q.data_ptr<int8_t>(),
        static_cast<float>(in_scale), out_inv_scale, static_cast<float>(eps),
        n, c, hw, num_groups);
    return y_q;
}

// Fused residual add + unpack: out_fp16[NCHW] = res_fp16[NCHW] + (y_q[INT8x32] * y_scale + bias)
__global__ void add_unpack_int8x32_to_fp16_nchw_tiled(
    const __half* __restrict__ res_fp16,
    const int8_t* __restrict__ y_q,
    const __half* __restrict__ bias,
    __half* __restrict__ out_fp16,
    float y_scale,
    int n, int c, int64_t hw
) {
    __shared__ int8_t smem[32][33];
    int tx = threadIdx.x, ty = threadIdx.y;
    int64_t spatial_base = (int64_t)blockIdx.x * 32;
    int cv = blockIdx.y, bi = blockIdx.z;
    int c_vec = c >> 5, c_base = cv << 5;
    int64_t x_base = ((int64_t)bi * c_vec + cv) * hw;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = ty + (i << 3);
        int64_t in_sp = spatial_base + row;
        if (in_sp < hw) smem[tx][row] = y_q[(x_base + in_sp) * 32 + tx];
    }
    __syncthreads();

    int64_t sp = spatial_base + tx;
    int64_t batch_base = (int64_t)bi * c * hw;
    if (sp < hw) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = ty + (i << 3);
            int ch = c_base + row;
            int64_t off = batch_base + (int64_t)ch * hw + sp;
            float v = __half2float(res_fp16[off]) + static_cast<float>(smem[row][tx]) * y_scale;
            if (bias) v += __half2float(bias[ch]);
            out_fp16[off] = __float2half_rn(v);
        }
    }
}

// Fused dual INT8x32 residual add + unpack: out_fp16[NCHW] = (a_q*a_scale + a_bias) + (b_q*b_scale + b_bias)
__global__ void add2_unpack_int8x32_to_fp16_nchw_tiled(
    const int8_t* __restrict__ a_q,
    const __half* __restrict__ a_bias,
    float a_scale,
    const int8_t* __restrict__ b_q,
    const __half* __restrict__ b_bias,
    float b_scale,
    __half* __restrict__ out_fp16,
    int n, int c, int64_t hw
) {
    __shared__ int8_t smem_a[32][33];
    __shared__ int8_t smem_b[32][33];
    int tx = threadIdx.x, ty = threadIdx.y;
    int64_t spatial_base = (int64_t)blockIdx.x * 32;
    int cv = blockIdx.y, bi = blockIdx.z;
    int c_vec = c >> 5, c_base = cv << 5;
    int64_t x_base = ((int64_t)bi * c_vec + cv) * hw;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = ty + (i << 3);
        int64_t in_sp = spatial_base + row;
        if (in_sp < hw) {
            int64_t off = (x_base + in_sp) * 32 + tx;
            smem_a[tx][row] = a_q[off];
            smem_b[tx][row] = b_q[off];
        }
    }
    __syncthreads();

    int64_t sp = spatial_base + tx;
    int64_t batch_base = (int64_t)bi * c * hw;
    if (sp < hw) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = ty + (i << 3);
            int ch = c_base + row;
            float va = static_cast<float>(smem_a[row][tx]) * a_scale + (a_bias ? __half2float(a_bias[ch]) : 0.0f);
            float vb = static_cast<float>(smem_b[row][tx]) * b_scale + (b_bias ? __half2float(b_bias[ch]) : 0.0f);
            out_fp16[batch_base + (int64_t)ch * hw + sp] = __float2half_rn(va + vb);
        }
    }
}

torch::Tensor add_unpack_int8x32_to_fp16(
    torch::Tensor res_fp16,
    torch::Tensor y_q,
    c10::optional<torch::Tensor> bias_fp16,
    double y_scale
) {
    c10::cuda::CUDAGuard guard(res_fp16.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int n = res_fp16.size(0), c = res_fp16.size(1), h = res_fp16.size(2), w = res_fp16.size(3);
    int64_t hw = (int64_t)h * w;
    auto out = torch::empty_like(res_fp16);
    const __half* bias_ptr = (bias_fp16.has_value() && bias_fp16->defined())
        ? reinterpret_cast<const __half*>(bias_fp16->data_ptr<at::Half>()) : nullptr;
    dim3 block(32, 8);
    dim3 grid((unsigned)((hw + 31) / 32), (unsigned)(c >> 5), (unsigned)n);
    add_unpack_int8x32_to_fp16_nchw_tiled<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(res_fp16.data_ptr<at::Half>()),
        y_q.data_ptr<int8_t>(), bias_ptr,
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        static_cast<float>(y_scale), n, c, hw);
    return out;
}

torch::Tensor add2_unpack_int8x32_to_fp16(
    torch::Tensor a_q, c10::optional<torch::Tensor> a_bias, double a_scale,
    torch::Tensor b_q, c10::optional<torch::Tensor> b_bias, double b_scale,
    int n, int c, int h, int w
) {
    c10::cuda::CUDAGuard guard(a_q.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t hw = (int64_t)h * w;
    auto out = torch::empty({n, c, h, w}, a_q.options().dtype(torch::kFloat16));
    const __half* ab = (a_bias.has_value() && a_bias->defined())
        ? reinterpret_cast<const __half*>(a_bias->data_ptr<at::Half>()) : nullptr;
    const __half* bb = (b_bias.has_value() && b_bias->defined())
        ? reinterpret_cast<const __half*>(b_bias->data_ptr<at::Half>()) : nullptr;
    dim3 block(32, 8);
    dim3 grid((unsigned)((hw + 31) / 32), (unsigned)(c >> 5), (unsigned)n);
    add2_unpack_int8x32_to_fp16_nchw_tiled<<<grid, block, 0, stream>>>(
        a_q.data_ptr<int8_t>(), ab, static_cast<float>(a_scale),
        b_q.data_ptr<int8_t>(), bb, static_cast<float>(b_scale),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        n, c, hw);
    return out;
}

// Fused GroupNorm + SiLU + pack from NCHW fp16 -> NCHW_VECT_C int8x32.
// Eliminates separate FP16 GroupNorm output, SiLU intermediate, and pack pass.
__global__ void gn_stats_nchw_fp16_kernel(
    const __half* __restrict__ x,
    float* __restrict__ group_sum,
    float* __restrict__ group_sq,
    int n, int c, int64_t hw, int num_groups
) {
    int g = blockIdx.y;
    int bi = blockIdx.z;
    int c_per_g = c / num_groups;
    int c_start = g * c_per_g;
    int64_t batch_base = (int64_t)bi * c * hw;

    int tid = threadIdx.x;
    float lsum = 0.0f, lsq = 0.0f;
    for (int ch_off = 0; ch_off < c_per_g; ++ch_off) {
        const __half* row = x + batch_base + (int64_t)(c_start + ch_off) * hw;
        const __half2* row2 = reinterpret_cast<const __half2*>(row);
        int64_t hw2 = hw >> 1;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + tid; i < hw2; i += (int64_t)gridDim.x * blockDim.x) {
            float2 f2 = __half22float2(row2[i]);
            lsum += f2.x + f2.y;
            lsq += f2.x * f2.x + f2.y * f2.y;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xffffffff, lsum, off);
        lsq += __shfl_down_sync(0xffffffff, lsq, off);
    }
    __shared__ float ssum[8], ssq[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { ssum[warp] = lsum; ssq[warp] = lsq; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, tq = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) { ts += ssum[i]; tq += ssq[i]; }
        int gid = bi * num_groups + g;
        atomicAdd(&group_sum[gid], ts);
        atomicAdd(&group_sq[gid], tq);
    }
}

__global__ void gn_silu_pack_nchw_fp16_to_int8x32_tiled(
    const __half* __restrict__ x,
    const float* __restrict__ group_sum,
    const float* __restrict__ group_sq,
    const __half* __restrict__ gn_w,
    const __half* __restrict__ gn_b,
    int8_t* __restrict__ y_q,
    float out_inv_scale, float eps,
    int n, int c, int64_t hw, int num_groups
) {
    __shared__ int8_t smem[32][33];
    int tx = threadIdx.x;  // 0..31
    int ty = threadIdx.y;  // 0..7

    int64_t spatial_base = (int64_t)blockIdx.x * 32;
    int cv = blockIdx.y;
    int bi = blockIdx.z;
    int c_base = cv << 5;
    int c_per_g = c / num_groups;
    float inv_cnt = 1.0f / static_cast<float>((int64_t)c_per_g * hw);

    int64_t sp = spatial_base + tx;
    int64_t batch_base = (int64_t)bi * c * hw;
    if (sp < hw) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = ty + (i << 3);  // 0..31 channel offset
            int ch = c_base + row;
            int gid = bi * num_groups + (ch / c_per_g);
            float mean = group_sum[gid] * inv_cnt;
            float var = fmaxf(group_sq[gid] * inv_cnt - mean * mean, 0.0f);
            float rstd = rsqrtf(var + eps);
            float v = __half2float(x[batch_base + (int64_t)ch * hw + sp]);
            v = (v - mean) * rstd;
            if (gn_w) v *= __half2float(gn_w[ch]);
            if (gn_b) v += __half2float(gn_b[ch]);
            v = v / (1.0f + __expf(-v));
            int q = __float2int_rn(v * out_inv_scale);
            smem[tx][row] = static_cast<int8_t>(max(-127, min(127, q)));
        }
    }
    __syncthreads();

    int c_vec = c >> 5;
    int64_t y_base = ((int64_t)bi * c_vec + cv) * hw;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = ty + (i << 3);
        int64_t out_sp = spatial_base + row;
        if (out_sp < hw) {
            y_q[(y_base + out_sp) * 32 + tx] = smem[row][tx];
        }
    }
}

torch::Tensor gn_silu_nchw_fp16_to_int8x32(
    torch::Tensor x_fp16,
    torch::Tensor gn_weight_fp16,
    torch::Tensor gn_bias_fp16,
    int num_groups,
    double eps,
    double out_absmax_ref
) {
    c10::cuda::CUDAGuard guard(x_fp16.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int n = x_fp16.size(0), c = x_fp16.size(1), h = x_fp16.size(2), w = x_fp16.size(3);
    int64_t hw = (int64_t)h * w;

    auto gsum = torch::zeros({n * num_groups}, x_fp16.options().dtype(torch::kFloat32));
    auto gsq = torch::zeros({n * num_groups}, x_fp16.options().dtype(torch::kFloat32));
    int stat_blocks_x = (int)std::min<int64_t>(((hw >> 1) + 255) / 256, 64);
    if (stat_blocks_x < 1) stat_blocks_x = 1;
    dim3 sg(stat_blocks_x, num_groups, n);
    gn_stats_nchw_fp16_kernel<<<sg, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x_fp16.data_ptr<at::Half>()),
        gsum.data_ptr<float>(), gsq.data_ptr<float>(), n, c, hw, num_groups);

    auto y_q = torch::empty({x_fp16.numel()}, x_fp16.options().dtype(torch::kInt8));
    dim3 block(32, 8);
    dim3 grid((unsigned)((hw + 31) / 32), (unsigned)(c >> 5), (unsigned)n);
    float out_inv_scale = (out_absmax_ref > 1e-8) ? static_cast<float>(127.0 / out_absmax_ref) : 0.0f;
    gn_silu_pack_nchw_fp16_to_int8x32_tiled<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(x_fp16.data_ptr<at::Half>()),
        gsum.data_ptr<float>(), gsq.data_ptr<float>(),
        reinterpret_cast<const __half*>(gn_weight_fp16.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(gn_bias_fp16.data_ptr<at::Half>()),
        y_q.data_ptr<int8_t>(), out_inv_scale, static_cast<float>(eps), n, c, hw, num_groups);
    return y_q;
}

// FP16 TensorCore GEMM with FP32 accumulator and FP32 output: C[M, N] = scale * A[M, K] @ B[N, K]^T
torch::Tensor fp16_gemm_fp32_out(torch::Tensor a, torch::Tensor b, double scale) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "a, b must be CUDA");
    TORCH_CHECK(a.scalar_type() == torch::kFloat16 && b.scalar_type() == torch::kFloat16, "a, b must be fp16");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "a, b must be contiguous");
    int m = a.size(0), k = a.size(1), n = b.size(0);
    TORCH_CHECK(b.size(1) == k, "K mismatch");
    c10::cuda::CUDAGuard guard(a.device());
    auto c = torch::empty({m, n}, a.options().dtype(torch::kFloat32));
    auto handle = at::cuda::getCurrentCUDABlasHandle();
    float alpha = static_cast<float>(scale), beta = 0.0f;
    // Row-major C[m,n] = A[m,k] @ B[n,k]^T  <=>  Col-major C^T[n,m] = B^T[k,n]^T @ A^T[k,m]
    cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        n, m, k, &alpha,
        b.data_ptr(), CUDA_R_16F, k,
        a.data_ptr(), CUDA_R_16F, k,
        &beta,
        c.data_ptr(), CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed: ", (int)st);
    return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int8x32_conv2d_fp16", &int8x32_conv2d_fp16, "Turing INT8x32 IMMA Conv2d (dynamic absmax, tiled)");
    m.def("int8x32_conv2d_fp16_static", &int8x32_conv2d_fp16_static, "Turing INT8x32 IMMA Conv2d (static scale, tiled)");
    m.def("int8x32_conv2d_raw", &int8x32_conv2d_raw, "Raw INT8x32 -> INT8x32 cuDNN IMMA Conv2d");
    m.def("pack_nchw_fp16_to_int8x32", &pack_nchw_fp16_to_int8x32, "Pack NCHW fp16 -> INT8x32");
    m.def("gn_silu_int8x32_to_int8x32", &gn_silu_int8x32_to_int8x32, "Fused GroupNorm+SiLU on INT8x32 -> INT8x32");
    m.def("gn_silu_nchw_fp16_to_int8x32", &gn_silu_nchw_fp16_to_int8x32, "Fused GroupNorm+SiLU+pack NCHW fp16 -> INT8x32");
    m.def("add_unpack_int8x32_to_fp16", &add_unpack_int8x32_to_fp16, "Fused residual add + unpack INT8x32 -> NCHW fp16");
    m.def("add2_unpack_int8x32_to_fp16", &add2_unpack_int8x32_to_fp16, "Fused dual INT8x32 add + unpack -> NCHW fp16");
    m.def("fp16_gemm_fp32_out", &fp16_gemm_fp32_out, "FP16 TensorCore GEMM with FP32 output");
}
