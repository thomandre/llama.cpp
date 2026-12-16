// Upper-bound test: Q4_K weights repacked for Kepler.
//   qs stream: per row, nb*128 bytes (block qs back to back)
//   sm array : per row, nb*8 half2 = (d*scale, dmin*min) per 32-weight sub-block
#import <Metal/Metal.h>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mach/mach_time.h>
#include <thread>
#include <atomic>
struct block_q4_K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
static float h2f(uint16_t h){ __fp16 x; memcpy(&x,&h,2); return (float)x; }
static uint16_t f2h(float f){ __fp16 x=(__fp16)f; uint16_t h; memcpy(&h,&x,2); return h; }
static void scmin(int j, const uint8_t *q, int &d, int &m){ if(j<4){d=q[j]&63;m=q[j+4]&63;} else {d=(q[j+4]&0xF)|((q[j-4]>>6)<<4); m=(q[j+4]>>4)|((q[j]>>6)<<4);} }

static NSString *SRC = @R"MSL(
#include <metal_stdlib>
using namespace metal;
static inline float esum(float v) { for (ushort m = 16; m > 0; m >>= 1) v += simd_shuffle_xor(v, m); return v; }
static inline float mf(uint bits) { return as_type<float>(0x4B000000u | bits) - 8388608.0f; }
kernel void mv(device const uint4 * QS [[buffer(0)]], device const uint2 * SM [[buffer(1)]], device const float * x [[buffer(2)]], device float * y [[buffer(3)]],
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
            const float2 a = float2(as_type<half2>(pk.x)), b = float2(as_type<half2>(pk.y)); // (d*s1, dmin*m1), (d*s2, dmin*m2)
            #define LO(QW, XV) (mf((QW) & 0xFu)*XV.x + mf((QW) & 0xF00u)*XV.y + mf(((QW)>>16) & 0xFu)*XV.z + mf(((QW)>>16) & 0xF00u)*XV.w)
            #define HI(QW, XV) (mf((QW) & 0xF0u)*XV.x + mf((QW) & 0xF000u)*XV.y + mf(((QW)>>16) & 0xF0u)*XV.z + mf(((QW)>>16) & 0xF000u)*XV.w)
            const float dl = LO(q.x, xl0) + LO(q.y, xl1) + LO(q.z, xl2) + LO(q.w, xl3);
            const float dh = HI(q.x, xh0) + HI(q.y, xh1) + HI(q.z, xh2) + HI(q.w, xh3);
            acc[r] += a.x*dl + b.x*dh - (a.y*sxl + b.y*sxh);
        }
    }
    for (short r = 0; r < NR; r++) { float v = esum(acc[r]); if (ln == 0 && row0 + r < M) y[row0 + r] = v; }
}
kernel void filler(device uint *o [[buffer(0)]], constant uint &n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    uint a = gid; for (uint i = 0; i < n; i++) a = a*1664525u + 1013904223u; if (a == 7u) o[0] = a;
}
kernel void warm(device const uint4 *x [[buffer(0)]], device uint *o [[buffer(1)]], uint gid [[thread_position_in_grid]], uint gs [[threads_per_grid]]) {
    uint4 a = 0; for (uint i = gid; i < (16u<<20); i += gs) a ^= x[i]; if (a.x == 7u) o[0] = a.y;
}
)MSL";

int main(){ @autoreleasepool {
    id<MTLDevice> dev=nil; for (id<MTLDevice> z in MTLCopyAllDevices()) if(!z.lowPower) dev=z;
    id<MTLCommandQueue> q=[dev newCommandQueue];
    NSError *e=nil;
    { // warm-up the GPU clocks
        id<MTLLibrary> wl=[dev newLibraryWithSource:SRC options:[MTLCompileOptions new] error:&e];
        if (!wl) { MTLCompileOptions *o=[MTLCompileOptions new]; o.preprocessorMacros=@{@"NR":@4}; wl=[dev newLibraryWithSource:SRC options:o error:&e]; }
        id<MTLComputePipelineState> wp=[dev newComputePipelineStateWithFunction:[wl newFunctionWithName:@"warm"] error:&e];
        id<MTLBuffer> wb=[dev newBufferWithLength:256u<<20 options:MTLResourceStorageModePrivate], wo=[dev newBufferWithLength:16 options:0];
        for (int r=0;r<150;r++){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder]; [en setComputePipelineState:wp]; [en setBuffer:wb offset:0 atIndex:0]; [en setBuffer:wo offset:0 atIndex:1];
            [en dispatchThreadgroups:MTLSizeMake(1024,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; [en endEncoding]; [cb commit]; if(r==149)[cb waitUntilCompleted]; }
        (void)0;
    }
    std::atomic<bool> stop{false};
    std::thread filler_thr;
    if (getenv("FILLER")) {
        MTLCompileOptions *o=[MTLCompileOptions new]; o.preprocessorMacros=@{@"NR":@4};
        id<MTLLibrary> fl=[dev newLibraryWithSource:SRC options:o error:&e];
        id<MTLComputePipelineState> fp=[[dev newComputePipelineStateWithFunction:[fl newFunctionWithName:@"filler"] error:&e] retain];
        id<MTLCommandQueue> fq=[[dev newCommandQueue] retain]; id<MTLBuffer> fo=[[dev newBufferWithLength:16 options:MTLResourceStorageModePrivate] retain];
        uint fn = (uint) atoi(getenv("FILLER"));
        filler_thr = std::thread([=, &stop]{ double tot=0; long n=0; while(!stop){ @autoreleasepool { id<MTLCommandBuffer> cb=[fq commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder]; [en setComputePipelineState:fp]; [en setBuffer:fo offset:0 atIndex:0]; [en setBytes:&fn length:4 atIndex:1];
            [en dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted]; tot += cb.GPUEndTime-cb.GPUStartTime; n++; } }
            printf("filler: %ld kernels, avg %.1f us\n", n, 1e6*tot/n); });
    }
    int shapes[][2] = {{6144,2560}};
    for (auto &shp : shapes) {
        int M=shp[0], K=shp[1], nb=K/256;
        std::vector<block_q4_K> W((size_t)M*nb); srand(42);
        for (auto &B : W) { for(int k=0;k<12;k++) B.scales[k]=rand(); for(int k=0;k<128;k++) B.qs[k]=rand(); B.d=f2h(0.001f*(1+rand()%100)); B.dmin=f2h(0.001f*(rand()%100)); }
        std::vector<float> x(K); for (auto &v : x) v=(rand()/(float)RAND_MAX)*2-1;
        // repack
        size_t qsb=(size_t)M*nb*128, smb=(size_t)M*nb*8*4;
        id<MTLBuffer> bqs=[dev newBufferWithLength:qsb options:MTLResourceStorageModeManaged], bsm=[dev newBufferWithLength:smb options:MTLResourceStorageModeManaged];
        uint8_t *pq=(uint8_t*)bqs.contents; uint16_t *ps=(uint16_t*)bsm.contents;
        for (size_t i=0;i<W.size();i++) { memcpy(pq+i*128, W[i].qs, 128); float d=h2f(W[i].d), dm=h2f(W[i].dmin);
            for (int sb=0; sb<8; sb++){ int sc,mn; scmin(sb, W[i].scales, sc, mn); ps[(i*8+sb)*2+0]=f2h(d*sc); ps[(i*8+sb)*2+1]=f2h(dm*mn); } }
        [bqs didModifyRange:NSMakeRange(0,qsb)]; [bsm didModifyRange:NSMakeRange(0,smb)];
        id<MTLBuffer> bx=[dev newBufferWithBytes:x.data() length:K*4 options:MTLResourceStorageModeManaged];
        id<MTLBuffer> by=[dev newBufferWithLength:M*4 options:MTLResourceStorageModeShared];
        std::vector<double> ref(64);
        for (int r=0;r<64;r++){ double a=0; for(int b=0;b<nb;b++){ const block_q4_K &B=W[(size_t)r*nb+b]; float d=h2f(B.d), dm=h2f(B.dmin);
            for(int j=0;j<4;j++){ int s1,m1,s2,m2; scmin(2*j,B.scales,s1,m1); scmin(2*j+1,B.scales,s2,m2);
                for(int l=0;l<32;l++){ a += (d*s1*(B.qs[32*j+l]&0xF) - dm*m1)*x[b*256+64*j+l]; a += (d*s2*(B.qs[32*j+l]>>4) - dm*m2)*x[b*256+64*j+32+l]; } } } ref[r]=a; }
        for (int NR : {4}) for (int NSG : {2}) {
            MTLCompileOptions *o=[MTLCompileOptions new]; o.preprocessorMacros=@{@"NR":@(NR)};
            id<MTLLibrary> L=[dev newLibraryWithSource:SRC options:o error:&e];
            id<MTLComputePipelineState> pso=[dev newComputePipelineStateWithFunction:[L newFunctionWithName:@"mv"] error:&e];
            int ngr=(M + NR*NSG-1)/(NR*NSG); uint uK=K, uM=M;
            for (int gap_us : {300}) for (int phase=0; phase<8; phase++) {
                double sum=0; int N=550;
                for (int it=0; it<N; it++) {
                    id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder];
                    [en setComputePipelineState:pso]; [en setBuffer:bqs offset:0 atIndex:0]; [en setBuffer:bsm offset:0 atIndex:1]; [en setBuffer:bx offset:0 atIndex:2]; [en setBuffer:by offset:0 atIndex:3];
                    [en setBytes:&uK length:4 atIndex:4]; [en setBytes:&uM length:4 atIndex:5];
                    [en dispatchThreadgroups:MTLSizeMake(ngr,1,1) threadsPerThreadgroup:MTLSizeMake(32*NSG,1,1)]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (it >= 50) sum += cb.GPUEndTime-cb.GPUStartTime;
                    uint64_t t0=mach_absolute_time(); mach_timebase_info_data_t tb; mach_timebase_info(&tb);
                    while ((mach_absolute_time()-t0)*tb.numer/tb.denom < (uint64_t)gap_us*1000) {}
                }
                double t=sum/(N-50); size_t q4kbytes=(size_t)M*nb*144;
                printf("phase %d M=%5d K=%5d gap=%4d us : gpu exec %6.3f ms  %5.1f GB/s\n", phase, M, K, gap_us, t*1e3, q4kbytes/t/1e9);
            }
        }
    }
    stop = true; if (filler_thr.joinable()) filler_thr.join();
}}
