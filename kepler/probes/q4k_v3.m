#import <Metal/Metal.h>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
struct block_q4_K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
static float h2f(uint16_t h){ __fp16 x; memcpy(&x,&h,2); return (float)x; }
static uint16_t f2h(float f){ __fp16 x=(__fp16)f; uint16_t h; memcpy(&h,&x,2); return h; }
static void scmin(int j, const uint8_t *q, int &d, int &m){ if(j<4){d=q[j]&63;m=q[j+4]&63;} else {d=(q[j+4]&0xF)|((q[j-4]>>6)<<4); m=(q[j+4]>>4)|((q[j]>>6)<<4);} }
static NSString *SRC = @R"MSL(
#include <metal_stdlib>
using namespace metal;
struct block_q4_K { half d; half dmin; uchar scales[12]; uchar qs[128]; };
static inline float esum(float v) { for (ushort m = 16; m > 0; m >>= 1) v += simd_shuffle_xor(v, m); return v; }
// v2: magic-float nibble decode (no int->float), header read as one uint4
static inline float mf(uint bits) { return as_type<float>(0x4B000000u | bits) - 8388608.0f; }
static inline uint byte_of(uint4 hd, uint k) { uint w = k < 4 ? hd.y : (k < 8 ? hd.z : hd.w); return (w >> (8*(k & 3))) & 0xFF; }
kernel void mv_q4k(device const block_q4_K * W [[buffer(0)]], device const float * x [[buffer(1)]], device float * y [[buffer(2)]],
                   constant uint & K [[buffer(3)]], constant uint & M [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint nb = K / 256;
    const uint row0 = (tg * nsg + sg) * NR;
    const ushort il = ln & 7, ib0 = ln >> 3;
    const ushort j = il >> 1, h = il & 1;
    const uint i1 = 2*j, i2 = 2*j + 1;
    const bool lo4 = il < 4;
    const uint pX = lo4 ? il : il + 4, pY = il + 4, pZ = lo4 ? 0 : il - 4, pW = lo4 ? 0 : il;
    const ushort src1 = (ln & ~7) | i1, src2 = (ln & ~7) | i2;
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
            device const block_q4_K * b = W + row*nb + ib;
            const uint4 hd = *(device const uint4 *)b;
            const uint4 q = *(device const uint4 *)(b->qs + 32*j + 16*h);
            const uint X = byte_of(hd, pX), Y = byte_of(hd, pY), Z = byte_of(hd, pZ), Wb = byte_of(hd, pW);
            const uint sc = lo4 ? (X & 63) : ((Y & 15) | ((Z >> 6) << 4));
            const uint mn = lo4 ? (Y & 63) : ((Y >> 4) | ((Wb >> 6) << 4));
            const uint pk = sc | (mn << 8);
            const uint p1 = simd_shuffle(pk, src1), p2 = simd_shuffle(pk, src2);
            const float s1 = p1 & 0xFF, m1 = p1 >> 8, s2 = p2 & 0xFF, m2 = p2 >> 8;
            const float2 dd = float2(as_type<half2>(hd.x));
            #define LO(QW, XV) (mf((QW) & 0xFu)*XV.x + mf((QW) & 0xF00u)*XV.y + mf(((QW)>>16) & 0xFu)*XV.z + mf(((QW)>>16) & 0xF00u)*XV.w)
            #define HI(QW, XV) (mf((QW) & 0xF0u)*XV.x + mf((QW) & 0xF000u)*XV.y + mf(((QW)>>16) & 0xF0u)*XV.z + mf(((QW)>>16) & 0xF000u)*XV.w)
            const float dl = LO(q.x, xl0) + LO(q.y, xl1) + LO(q.z, xl2) + LO(q.w, xl3);
            const float dh = HI(q.x, xh0) + HI(q.y, xh1) + HI(q.z, xh2) + HI(q.w, xh3);
            acc[r] += dd.x*(s1*dl + s2*dh) - dd.y*(m1*sxl + m2*sxh);
        }
    }
    for (short r = 0; r < NR; r++) { float v = esum(acc[r]); if (ln == 0 && row0 + r < M) y[row0 + r] = v; }
}
)MSL";
int main(int argc, char **argv){ @autoreleasepool {
 id<MTLDevice> dev=nil; for (id<MTLDevice> z in MTLCopyAllDevices()) if(!z.lowPower) dev=z;
 id<MTLCommandQueue> q=[dev newCommandQueue];

 { static NSString *WK=@"#include <metal_stdlib>\nusing namespace metal;\nkernel void w(device const uint4 *x [[buffer(0)]], device uint *o [[buffer(1)]], uint gid [[thread_position_in_grid]], uint gs [[threads_per_grid]]) { uint4 a=0; for (uint i=gid;i<(16u<<20);i+=gs) a^=x[i]; if (a.x==7u) o[0]=a.y; }";
   id<MTLLibrary> wl=[dev newLibraryWithSource:WK options:nil error:nil]; id<MTLComputePipelineState> wp=[dev newComputePipelineStateWithFunction:[wl newFunctionWithName:@"w"] error:nil];
   id<MTLBuffer> wb=[dev newBufferWithLength:256u<<20 options:MTLResourceStorageModePrivate], wo=[dev newBufferWithLength:16 options:0];
   for (int r=0;r<150;r++){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder]; [en setComputePipelineState:wp]; [en setBuffer:wb offset:0 atIndex:0]; [en setBuffer:wo offset:0 atIndex:1];
     [en dispatchThreadgroups:MTLSizeMake(1024,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; [en endEncoding]; [cb commit]; if(r==149)[cb waitUntilCompleted]; } }
 int shapes[][2] = {{4096,14336},{10240,2560},{2560,10240}};
 for (auto &sh : shapes) {
  int M=sh[0], K=sh[1], nb=K/256; size_t nbytes=(size_t)M*nb*sizeof(block_q4_K);
  id<MTLBuffer> bw=[dev newBufferWithLength:nbytes options:MTLResourceStorageModeManaged];
  block_q4_K *W=(block_q4_K*)bw.contents; srand(42);
  for (size_t i=0;i<(size_t)M*nb;i++){ for(int k=0;k<12;k++) W[i].scales[k]=rand(); for(int k=0;k<128;k++) W[i].qs[k]=rand(); W[i].d=f2h(0.001f*(1+rand()%100)); W[i].dmin=f2h(0.001f*(rand()%100)); }
  [bw didModifyRange:NSMakeRange(0,nbytes)];
  id<MTLBuffer> bx=[dev newBufferWithLength:K*4 options:MTLResourceStorageModeManaged]; float *x=(float*)bx.contents; for(int i=0;i<K;i++) x[i]=(rand()/(float)RAND_MAX)*2-1; [bx didModifyRange:NSMakeRange(0,K*4)];
  id<MTLBuffer> by=[dev newBufferWithLength:M*4 options:MTLResourceStorageModeShared];
  std::vector<double> ref(64);
  for (int r=0;r<64;r++){ double a=0; for(int b=0;b<nb;b++){ const block_q4_K &B=W[(size_t)r*nb+b]; float d=h2f(B.d), dm=h2f(B.dmin);
     for(int j=0;j<4;j++){ int s1,m1,s2,m2; scmin(2*j,B.scales,s1,m1); scmin(2*j+1,B.scales,s2,m2);
       for(int l=0;l<32;l++){ a += (d*s1*(B.qs[32*j+l]&0xF) - dm*m1)*x[b*256+64*j+l]; a += (d*s2*(B.qs[32*j+l]>>4) - dm*m2)*x[b*256+64*j+32+l]; } } } ref[r]=a; }
  for (int NR : {2,4,8}) for (int NSG : {2,4}) {
   MTLCompileOptions *o=[MTLCompileOptions new]; o.preprocessorMacros=@{@"NR":@(NR)}; NSError *e=nil;
   id<MTLLibrary> L=[dev newLibraryWithSource:SRC options:o error:&e]; if(!L){printf("%s\n",e.description.UTF8String);return 1;}
   id<MTLComputePipelineState> ps=[dev newComputePipelineStateWithFunction:[L newFunctionWithName:@"mv_q4k"] error:&e]; if(!ps){printf("%s\n",e.description.UTF8String);return 1;}
   int ngr=(M + NR*NSG-1)/(NR*NSG); double best=1e9; uint uK=K, uM=M;
   for(int it=0;it<3;it++){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder];
     for (int rep=0; rep<20; rep++) { [en setComputePipelineState:ps]; [en setBuffer:bw offset:0 atIndex:0]; [en setBuffer:bx offset:0 atIndex:1]; [en setBuffer:by offset:0 atIndex:2]; [en setBytes:&uK length:4 atIndex:3]; [en setBytes:&uM length:4 atIndex:4];
     [en dispatchThreadgroups:MTLSizeMake(ngr,1,1) threadsPerThreadgroup:MTLSizeMake(32*NSG,1,1)]; } [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
     best=fmin(best, (cb.GPUEndTime-cb.GPUStartTime)/20); }
   float *y=(float*)by.contents; double err=0, mag=0; for(int r=0;r<64;r++){ err=fmax(err,fabs(y[r]-ref[r])); mag=fmax(mag,fabs(ref[r])); }
   printf("M=%5d K=%5d NR=%d NSG=%d : %7.3f ms  %5.1f GB/s  maxerr=%.2e (|ref|max %.2e)\n", M,K,NR,NSG,best*1e3,nbytes/best/1e9,err,mag);
  }
 }
}}
