#import <Metal/Metal.h>
// variants: V0 = as llama.cpp; V1 = shuffle_down+broadcast; V2 = extra barrier before reading phase2 per-thread loop; V3 = no shuffle (threadgroup tree only) for phase2 per-lane values dump
static NSString *K(int v){ return [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n#define V %d\n#if V==3\n#define SHQ volatile threadgroup float *sh\n#else\n#define SHQ threadgroup float *sh\n#endif\n#if V==6\n#define BAR threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)\n#else\n#define BAR threadgroup_barrier(mem_flags::mem_threadgroup)\n#endif\n#if V==4\n#define P2 32\n#else\n#define P2 0\n#endif\n"
"static inline float esum(float v) {\n#if V==1\n for (ushort m = 16; m > 0; m >>= 1) { v += simd_shuffle_down(v, m); } return simd_broadcast(v, 0);\n#else\n for (ushort m = 16; m > 0; m >>= 1) { v += simd_shuffle_xor(v, m); } return v;\n#endif\n}\n"
"kernel void k(device const float *x [[buffer(0)]], device float *o [[buffer(1)]], constant int &n [[buffer(2)]], SHQ [[threadgroup(0)]],"
" ushort tp [[thread_position_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ti [[thread_index_in_simdgroup]], ushort nt [[threads_per_threadgroup]]) {\n"
" if (sg == 0) { sh[ti] = 0.0f; sh[32+ti] = 0.0f; }\n#if V==5\n BAR;\n#endif\n\n"
" float s = 0; for (int i = tp; i < n; i += nt) s += x[i];\n"
" s = esum(s);\n BAR;\n if (ti == 0) sh[sg] = s;\n BAR;\n"
" s = sh[ti]; s = esum(s);\n if (tp == 0) o[0] = s;\n"
"#if V==2\n BAR;\n#endif\n"
" float q = 0; for (int i = tp; i < n; i += nt) q += x[i]*x[i];\n o[2048+tp] = q;\n q = esum(q);\n o[1024+tp] = q;\n BAR;\n if (ti == 0) sh[P2+sg] = q;\n BAR;\n"
" q = sh[P2+ti]; o[3072+tp] = q; q = esum(q); if (tp == 0) o[1] = q;\n}", v]; }
int main(){ @autoreleasepool {
 id<MTLDevice> d=nil; for (id<MTLDevice> z in MTLCopyAllDevices()) if(!z.lowPower) d=z;
 for (int v=3; v<7; v++) {
 NSError *e=nil; id<MTLLibrary> L=[d newLibraryWithSource:K(v) options:nil error:&e]; if(!L){printf("%s\n",e.description.UTF8String);return 1;}
 id<MTLComputePipelineState> ps=[d newComputePipelineStateWithFunction:[L newFunctionWithName:@"k"] error:&e];
 int n=64, nth=64;
  id<MTLBuffer> bx=[d newBufferWithLength:n*4 options:0], bo=[d newBufferWithLength:4096*4 options:0];
  float *x=(float*)bx.contents, ref2=0; for(int i=0;i<n;i++){x[i]=(i%7)-3+0.5f; ref2+=x[i]*x[i];}
  id<MTLCommandBuffer> cb=[[d newCommandQueue] commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder];
  [en setComputePipelineState:ps]; [en setBuffer:bx offset:0 atIndex:0]; [en setBuffer:bo offset:0 atIndex:1]; [en setBytes:&n length:4 atIndex:2];
  [en setThreadgroupMemoryLength:64*4 atIndex:0];
  [en dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(nth,1,1)]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
  float *o=(float*)bo.contents, l0=0,l1=0; for(int i=0;i<32;i++){l0+=o[2048+i]; l1+=o[2048+32+i];}
  printf("V%d sumsq gpu=%g ref=%g | lane-sums sg0=%g sg1=%g | esum sg0 lane0=%g lane5=%g sg1 lane0=%g | read sh: t0=%g t1=%g t2=%g t33=%g\n", v, o[1], ref2, l0, l1, o[1024], o[1029], o[1056], o[3072], o[3073], o[3074], o[3105]);
 }
}}
