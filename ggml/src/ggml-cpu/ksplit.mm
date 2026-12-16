// KSPLIT: split Q4_K mat-vec rows between the CPU and an old discrete Metal GPU
// (tested on NVIDIA GT 750M / Kepler, macOS 11). CPU and GPU run at the same time.
// Enable with GGML_KSPLIT=1. Tuning: GGML_KSPLIT_FRAC (GPU share of rows, default 0.4), GGML_KSPLIT_MIN_MB (default 8),
// GGML_KSPLIT_VRAM_MB (GPU memory budget, default 1500), GGML_KSPLIT_MIN_ROWS (default 2048).

#import <Metal/Metal.h>

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "traits.h"
#include "ksplit.h"

#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <map>
#include <utility>
#include <thread>
#include <atomic>

static const char * ks_kernel_src = R"MSL(
#include <metal_stdlib>
using namespace metal;
#define NR 4
static inline float esum(float v) { for (ushort m = 16; m > 0; m >>= 1) v += simd_shuffle_xor(v, m); return v; }
static inline float mf(uint bits) { return as_type<float>(0x4B000000u | bits) - 8388608.0f; }
kernel void ks_filler(device uint * o [[buffer(0)]], constant uint & n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    uint a = gid; for (uint i = 0; i < n; i++) a = a*1664525u + 1013904223u; if (a == 7u) o[0] = a;
}
kernel void ks_mv_q4k(device const uint4 * QS [[buffer(0)]], device const uint2 * SM [[buffer(1)]], device const float * x [[buffer(2)]], device float * y [[buffer(3)]],
                      constant uint & K [[buffer(4)]], constant uint & M [[buffer(5)]],
                      uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint nb = K / 256;
    const uint row0 = (tg * nsg + sg) * NR;
    const ushort il = ln & 7, ib0 = ln >> 3, j = il >> 1, h = il & 1;
    const float4 sl = float4(1.0f, 1.0f/256, 1.0f, 1.0f/256), sh = float4(1.0f/16, 1.0f/4096, 1.0f/16, 1.0f/4096);
    float acc[NR];
    for (short r = 0; r < NR; r++) acc[r] = 0.f;
    for (uint ib = ib0; ib < nb; ib += 4) {
        device const float4 * xl = (device const float4 *)(x + ib*256 + 64*j + 16*h);
        float4 xl0 = xl[0], xl1 = xl[1], xl2 = xl[2], xl3 = xl[3];
        float4 xh0 = xl[8], xh1 = xl[9], xh2 = xl[10], xh3 = xl[11];
        const float sxl = dot(xl0+xl1+xl2+xl3, float4(1)), sxh = dot(xh0+xh1+xh2+xh3, float4(1));
        xl0 *= sl; xl1 *= sl; xl2 *= sl; xl3 *= sl; xh0 *= sh; xh1 *= sh; xh2 *= sh; xh3 *= sh;
        for (short r = 0; r < NR; r++) {
            const uint row = row0 + r; if (row >= M) break;
            const uint4 q  = QS[(row*nb + ib)*8 + il];
            const uint2 pk = SM[(row*nb + ib)*4 + j];
            const float2 a = float2(as_type<half2>(pk.x)), b = float2(as_type<half2>(pk.y));
            #define LO(QW, XV) (mf((QW) & 0xFu)*XV.x + mf((QW) & 0xF00u)*XV.y + mf(((QW)>>16) & 0xFu)*XV.z + mf(((QW)>>16) & 0xF00u)*XV.w)
            #define HI(QW, XV) (mf((QW) & 0xF0u)*XV.x + mf((QW) & 0xF000u)*XV.y + mf(((QW)>>16) & 0xF0u)*XV.z + mf(((QW)>>16) & 0xF000u)*XV.w)
            const float dl = LO(q.x, xl0) + LO(q.y, xl1) + LO(q.z, xl2) + LO(q.w, xl3);
            const float dh = HI(q.x, xh0) + HI(q.y, xh1) + HI(q.z, xh2) + HI(q.w, xh3);
            acc[r] += a.x*dl + b.x*dh - (a.y*sxl + b.y*sxh);
        }
    }
    for (short r = 0; r < NR; r++) { float v = esum(acc[r]); if (ln == 0 && row0 + r < M) y[row0 + r] = v; }
}
)MSL";

static const int KS_NR  = 4;
static const int KS_NSG = 2;

struct ks_context {
    bool ok = false;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso = nil;
    id<MTLBuffer> x_shared = nil, x_priv = nil, y_shared = nil;
    size_t max_x = 0, max_y = 0;
    size_t budget = 0, used = 0;
    float frac = 0.6f;
    int64_t min_rows = 2048;
    size_t min_bytes = 0;
    id<MTLCommandBuffer> pending = nil;
    // keep-busy filler: the driver lowers GPU clocks when the GPU is not 100% busy
    id<MTLCommandQueue> fill_queue = nil;
    id<MTLComputePipelineState> fill_pso = nil;
    id<MTLBuffer> fill_out = nil;
    uint32_t fill_n = 0;
    std::atomic<int64_t> last_use_us{0};
    // profiling (GGML_KSPLIT_PROF=1)
    bool prof = false;
    int64_t n_calls = 0;
    double t_gpu = 0, t_lat = 0, t_wait = 0, t_cpu0 = 0, t_launch = 0;
    double t_commit = 0;
    double bytes = 0;
    std::map<std::pair<int64_t,int64_t>, std::pair<int64_t,double>> by_shape; // (rows,K) -> (calls, gpu s)
};
static double ks_now() { return (double) ggml_time_us() * 1e-6; }

static ks_context & ks_ctx() {
    static ks_context ctx;
    static bool init = false;
    if (init) {
        return ctx;
    }
    init = true;
    @autoreleasepool {
        for (id<MTLDevice> d in MTLCopyAllDevices()) {
            if (!d.lowPower && !d.hasUnifiedMemory) {
                ctx.dev = [d retain];
            }
        }
        if (!ctx.dev) {
            GGML_LOG_WARN("%s: no discrete Metal GPU found, KSPLIT disabled\n", __func__);
            return ctx;
        }
        NSError * err = nil;
        id<MTLLibrary> lib = [ctx.dev newLibraryWithSource:[NSString stringWithUTF8String:ks_kernel_src] options:[MTLCompileOptions new] error:&err];
        if (!lib) {
            GGML_LOG_ERROR("%s: kernel compile failed: %s\n", __func__, err.localizedDescription.UTF8String);
            return ctx;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"ks_mv_q4k"];
        ctx.pso = [ctx.dev newComputePipelineStateWithFunction:fn error:&err];
        if (!ctx.pso) {
            GGML_LOG_ERROR("%s: pipeline failed: %s\n", __func__, err.localizedDescription.UTF8String);
            return ctx;
        }
        ctx.queue = [ctx.dev newCommandQueue];
        ctx.max_x = 64*1024*sizeof(float);
        ctx.max_y = 512*1024*sizeof(float);
        ctx.x_shared = [ctx.dev newBufferWithLength:ctx.max_x options:MTLResourceStorageModeShared];
        ctx.x_priv   = [ctx.dev newBufferWithLength:ctx.max_x options:MTLResourceStorageModePrivate];
        ctx.y_shared = [ctx.dev newBufferWithLength:ctx.max_y options:MTLResourceStorageModeShared];
        const char * s;
        ctx.budget   = (size_t) ((s = getenv("GGML_KSPLIT_VRAM_MB")) ? atoi(s) : 1500) << 20;
        ctx.frac     = (s = getenv("GGML_KSPLIT_FRAC")) ? (float) atof(s) : 0.4f;
        ctx.min_rows = (s = getenv("GGML_KSPLIT_MIN_ROWS")) ? atoll(s) : 2048;
        ctx.min_bytes = (size_t) ((s = getenv("GGML_KSPLIT_MIN_MB")) ? atof(s) * 1048576.0 : 8.0 * 1048576.0);
        ctx.prof = getenv("GGML_KSPLIT_PROF") != nullptr;
        ctx.fill_n = (s = getenv("GGML_KSPLIT_FILLER")) ? (uint32_t) atoi(s) : 200;
        if (ctx.fill_n > 0) {
            ctx.fill_pso   = [ctx.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ks_filler"] error:&err];
            ctx.fill_queue = [ctx.dev newCommandQueue];
            ctx.fill_out   = [ctx.dev newBufferWithLength:16 options:MTLResourceStorageModePrivate];
            std::thread([]{
                ks_context & c = ks_ctx();
                const char * fq = getenv("GGML_KSPLIT_FILLER_QUEUE");
                const long depth = fq ? atol(fq) : 3;
                const char * fg = getenv("GGML_KSPLIT_FILLER_GROUPS");
                const NSUInteger fill_groups = fg ? (NSUInteger) atol(fg) : 8;
                dispatch_semaphore_t sem = dispatch_semaphore_create(depth);
                for (;;) {
                    if (ggml_time_us() - c.last_use_us.load(std::memory_order_relaxed) > 2000000) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        continue;
                    }
                    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [c.fill_queue commandBufferWithUnretainedReferences];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:c.fill_pso];
                        [enc setBuffer:c.fill_out offset:0 atIndex:0];
                        [enc setBytes:&c.fill_n length:4 atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake(fill_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc endEncoding];
                        [cb addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(sem); }];
                        [cb commit];
                    }
                }
            }).detach();
        }
        if (getenv("GGML_KSPLIT_SELFTEST")) {
            const uint32_t M = 6144, K = 2560, nb = K/256;
            id<MTLBuffer> q = [ctx.dev newBufferWithLength:(size_t)M*nb*128 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> m = [ctx.dev newBufferWithLength:(size_t)M*nb*32  options:MTLResourceStorageModePrivate];
            double sum = 0; const int N = 400;
            for (int it = 0; it < N; it++) {
                id<MTLCommandBuffer> cb = [ctx.queue commandBufferWithUnretainedReferences];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:ctx.x_shared sourceOffset:0 toBuffer:ctx.x_priv destinationOffset:0 size:K*4];
                [bl endEncoding];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.pso];
                [enc setBuffer:q offset:0 atIndex:0]; [enc setBuffer:m offset:0 atIndex:1];
                [enc setBuffer:ctx.x_priv offset:0 atIndex:2]; [enc setBuffer:ctx.y_shared offset:0 atIndex:3];
                [enc setBytes:&K length:4 atIndex:4]; [enc setBytes:&M length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(M/8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (it >= 100) sum += cb.GPUEndTime - cb.GPUStartTime;
            }
            fprintf(stderr, "ksplit selftest: 6144x2560 gpu exec %.3f ms (%.1f GB/s repacked)\n", 1e3*sum/(N-100), (double)M*nb*160/(sum/(N-100))/1e9);
        }
        ctx.ok = true;
        GGML_LOG_INFO("%s: using %s, budget %zu MiB, GPU row share %.2f\n", __func__, ctx.dev.name.UTF8String, ctx.budget >> 20, ctx.frac);
    }
    return ctx;
}

static void ks_scale_min(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

namespace ggml::cpu::ksplit {

class tensor_traits : public ggml::cpu::tensor_traits {
  public:
    id<MTLBuffer> qs = nil, sm = nil;
    int64_t row0 = 0;     // first row computed on the GPU
    int64_t nrows_gpu = 0;

    bool usable(const struct ggml_tensor * op) const {
        if (op->op != GGML_OP_MUL_MAT || nrows_gpu == 0) {
            return false;
        }
        const ggml_tensor * src1 = op->src[1];
        return src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) &&
               src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1;
    }

    bool work_size(int /*n_threads*/, const struct ggml_tensor * op, size_t & size) override {
        if (!usable(op)) {
            return false;
        }
        size = ggml_row_size(GGML_TYPE_Q8_K, op->src[1]->ne[0]);
        return true;
    }

    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        if (!usable(op)) {
            return false;
        }
        ks_context & ctx = ks_ctx();
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        const int ith = params->ith;
        const int nth = params->nth;
        const int64_t K = src0->ne[0];
        const auto * tt = ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);

        double t0 = 0;
        if (ith == 0) {
            ctx.last_use_us.store(ggml_time_us(), std::memory_order_relaxed);
            t0 = ks_now();
            @autoreleasepool {
                memcpy(ctx.x_shared.contents, src1->data, K*sizeof(float));
                id<MTLCommandBuffer> cb = [ctx.queue commandBufferWithUnretainedReferences];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:ctx.x_shared sourceOffset:0 toBuffer:ctx.x_priv destinationOffset:0 size:K*sizeof(float)];
                [blit endEncoding];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                const uint32_t uK = (uint32_t) K, uM = (uint32_t) nrows_gpu;
                [enc setComputePipelineState:ctx.pso];
                [enc setBuffer:qs offset:0 atIndex:0];
                [enc setBuffer:sm offset:0 atIndex:1];
                [enc setBuffer:ctx.x_priv offset:0 atIndex:2];
                [enc setBuffer:ctx.y_shared offset:0 atIndex:3];
                [enc setBytes:&uK length:4 atIndex:4];
                [enc setBytes:&uM length:4 atIndex:5];
                const int ngr = (int) ((nrows_gpu + KS_NR*KS_NSG - 1) / (KS_NR*KS_NSG));
                [enc dispatchThreadgroups:MTLSizeMake(ngr, 1, 1) threadsPerThreadgroup:MTLSizeMake(32*KS_NSG, 1, 1)];
                [enc endEncoding];
                [cb commit];
                ctx.t_commit = ks_now();
                ctx.pending = [cb retain];
            }
            if (ctx.prof) { ctx.t_launch += ks_now() - t0; }
            ggml_get_type_traits_cpu(tt->vec_dot_type)->from_float((const float *) src1->data, params->wdata, K);
        }
        ggml_barrier(params->threadpool);

        // CPU rows [0, row0)
        const int64_t per = (row0 + nth - 1) / nth;
        const int64_t r_begin = ith * per;
        const int64_t r_end = std::min(row0, r_begin + per);
        float * dst = (float *) op->data;
        for (int64_t r = r_begin; r < r_end; r++) {
            tt->vec_dot((int) K, dst + r, 0, (const char *) src0->data + r*src0->nb[1], 0, params->wdata, 0, 1);
        }

        if (ith == 0) {
            const double tw = ks_now();
            if (ctx.prof) { ctx.t_cpu0 += tw - t0; }
            [ctx.pending waitUntilCompleted];
            if (ctx.prof) {
                const double te = ks_now();
                ctx.t_wait += te - tw;
                ctx.t_lat  += te - ctx.t_commit;
                ctx.t_gpu  += ctx.pending.GPUEndTime - ctx.pending.GPUStartTime;
                ctx.bytes  += (double) nrows_gpu * (src0->ne[0]/QK_K) * 160;
                auto & e = ctx.by_shape[{nrows_gpu, src0->ne[0]}]; e.first++; e.second += ctx.pending.GPUEndTime - ctx.pending.GPUStartTime;
                if (++ctx.n_calls % 500 == 0) {
                    fprintf(stderr, "ksplit prof: %lld calls | per call ms: launch %.3f, cpu(thread0) %.3f, wait %.3f, gpu exec %.3f, commit->done %.3f | gpu %.1f GB/s | vram used %zu MiB\n",
                        (long long) ctx.n_calls, 1e3*ctx.t_launch/ctx.n_calls, 1e3*ctx.t_cpu0/ctx.n_calls, 1e3*ctx.t_wait/ctx.n_calls, 1e3*ctx.t_gpu/ctx.n_calls, 1e3*ctx.t_lat/ctx.n_calls, ctx.bytes/ctx.t_gpu/1e9, ctx.used >> 20);
                    if (ctx.n_calls % 10000 == 0) for (auto & kv : ctx.by_shape) {
                        const double us = 1e6*kv.second.second/kv.second.first;
                        fprintf(stderr, "  rows %7lld K %6lld : %6lld calls, %8.1f us/call, %5.1f GB/s\n", (long long) kv.first.first, (long long) kv.first.second, (long long) kv.second.first, us, kv.first.first*(kv.first.second/QK_K)*160.0/(us*1e-6)/1e9);
                    }
                }
            }
            [ctx.pending release];
            ctx.pending = nil;
            memcpy(dst + row0, ctx.y_shared.contents, nrows_gpu*sizeof(float));
        }
        return true;
    }

    // upload rows [row0, M) to the GPU in the repacked layout
    void upload(const ggml_tensor * t, const void * data) {
        ks_context & ctx = ks_ctx();
        if (!ctx.ok) {
            return;
        }
        const int64_t M = t->ne[1], K = t->ne[0], nb = K/QK_K;
        if (M < ctx.min_rows || ggml_nbytes(t) < ctx.min_bytes || K > (int64_t) (ctx.max_x/sizeof(float))) {
            return;
        }
        int64_t ng = (int64_t) (M * ctx.frac);
        ng -= ng % (KS_NR*KS_NSG);
        if (ng > (int64_t) (ctx.max_y/sizeof(float))) {
            ng = (int64_t) (ctx.max_y/sizeof(float));
        }
        const size_t per_row = (size_t) nb*(128 + 32);
        if (ctx.used + ng*per_row > ctx.budget) {
            ng = (int64_t) ((ctx.budget - ctx.used)/per_row);
            ng -= ng % (KS_NR*KS_NSG);
        }
        if (ng <= 0) {
            return;
        }
        const int64_t r0 = M - ng;
        @autoreleasepool {
            id<MTLBuffer> tq = [ctx.dev newBufferWithLength:ng*nb*128 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ts = [ctx.dev newBufferWithLength:ng*nb*32  options:MTLResourceStorageModeShared];
            uint8_t  * pq = (uint8_t  *) tq.contents;
            uint16_t * ps = (uint16_t *) ts.contents;
            const block_q4_K * blocks = (const block_q4_K *) data;
            for (int64_t r = 0; r < ng; r++) {
                for (int64_t b = 0; b < nb; b++) {
                    const block_q4_K & B = blocks[(r0 + r)*nb + b];
                    const size_t i = (size_t) (r*nb + b);
                    memcpy(pq + i*128, B.qs, 128);
                    const ggml_fp16_t * hdr = (const ggml_fp16_t *) &B;
                    const float d = GGML_FP16_TO_FP32(hdr[0]), dm = GGML_FP16_TO_FP32(hdr[1]);
                    for (int s = 0; s < 8; s++) {
                        int sc, mn;
                        ks_scale_min(s, B.scales, sc, mn);
                        ps[(i*8 + s)*2 + 0] = GGML_FP32_TO_FP16(d*sc);
                        ps[(i*8 + s)*2 + 1] = GGML_FP32_TO_FP16(dm*mn);
                    }
                }
            }
            qs = [ctx.dev newBufferWithLength:tq.length options:MTLResourceStorageModePrivate];
            sm = [ctx.dev newBufferWithLength:ts.length options:MTLResourceStorageModePrivate];
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:tq sourceOffset:0 toBuffer:qs destinationOffset:0 size:tq.length];
            [blit copyFromBuffer:ts sourceOffset:0 toBuffer:sm destinationOffset:0 size:ts.length];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            [tq release];
            [ts release];
        }
        ctx.used += ng*per_row;
        row0 = r0;
        nrows_gpu = ng;
    }
};

static bool ks_eligible(const ggml_tensor * t) {
    return t->type == GGML_TYPE_Q4_K && ggml_n_dims(t) == 2 && t->ne[0] % QK_K == 0;
}

class extra_buffer_type : ggml::cpu::extra_buffer_type {
    bool supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) override {
        const ggml_tensor * w = op->src[0];
        if (!w || !w->buffer || w->buffer->buft != ggml_backend_cpu_ksplit_buffer_type() || !ks_eligible(w)) {
            return false;
        }
        if (op->op == GGML_OP_GET_ROWS) {
            return true;
        }
        if (op->op == GGML_OP_MUL_MAT) {
            if (op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) {
                return false;
            }
            return op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        }
        return false;
    }

    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        if (op->op == GGML_OP_MUL_MAT && op->src[0]->buffer && op->src[0]->buffer->buft == ggml_backend_cpu_ksplit_buffer_type()) {
            return (ggml::cpu::tensor_traits *) op->src[0]->extra;
        }
        return nullptr;
    }
};

}  // namespace ggml::cpu::ksplit

static enum ggml_status ks_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    tensor->extra = ggml::cpu::ksplit::ks_eligible(tensor) ? (void *) new ggml::cpu::ksplit::tensor_traits() : nullptr;
    GGML_UNUSED(buffer);
    return GGML_STATUS_SUCCESS;
}

static void ks_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    memcpy((char *) tensor->data + offset, data, size);
    if (tensor->extra && offset == 0 && size == ggml_nbytes(tensor)) {
        ((ggml::cpu::ksplit::tensor_traits *) tensor->extra)->upload(tensor, data);
    }
    GGML_UNUSED(buffer);
}

static const char * ks_buft_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_KSPLIT";
    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ks_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    if (buffer == nullptr) {
        return nullptr;
    }
    buffer->buft              = buft;
    buffer->iface.init_tensor = ks_buffer_init_tensor;
    buffer->iface.set_tensor  = ks_buffer_set_tensor;
    buffer->iface.cpy_tensor  = nullptr;
    return buffer;
}

static size_t ks_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;
    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_ksplit_buffer_type(void) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface    = */ {
                           /* .get_name         = */ ks_buft_get_name,
                           /* .alloc_buffer     = */ ks_buft_alloc_buffer,
                           /* .alloc_buffer_n   = */ nullptr,
                           /* .get_alignment    = */ ks_buft_get_alignment,
                           /* .get_max_size     = */ nullptr,
                           /* .get_alloc_size   = */ nullptr,
                           /* .get_alloc_size_n = */ nullptr,
                           /* .is_host          = */ nullptr,
                           },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ new ggml::cpu::ksplit::extra_buffer_type(),
    };
    return &buft;
}

bool ggml_backend_cpu_ksplit_enabled(void) {
    static const bool enabled = getenv("GGML_KSPLIT") != nullptr && ks_ctx().ok;
    return enabled;
}
