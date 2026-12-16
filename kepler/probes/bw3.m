#import <Metal/Metal.h>
#include <cmath>
#include <initializer_list>
static NSString *K = @"#include <metal_stdlib>\nusing namespace metal;\n"
"kernel void rd16(device const uint4 *x [[buffer(0)]], device float *o [[buffer(1)]], constant uint &n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gs [[threads_per_grid]]) {\n"
" uint4 a = 0; for (uint i = gid; i < n; i += gs) a ^= x[i]; if ((a.x ^ a.y ^ a.z ^ a.w) == 12345u) o[0] = 1; }\n"
// one warp per contiguous slab of S chunks (like one row per warp)
"kernel void slab(device const uint4 *x [[buffer(0)]], device float *o [[buffer(1)]], constant uint &S [[buffer(2)]], uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {\n"
" uint4 a = 0; device const uint4 *p = x + (tg*nsg + sg) * S; for (uint c = ln; c < S; c += 32) a ^= p[c]; if ((a.x ^ a.y ^ a.z ^ a.w) == 12345u) o[0] = 1; }\n";
int main(){ @autoreleasepool {
 id<MTLDevice> d=nil; for (id<MTLDevice> z in MTLCopyAllDevices()) if(!z.lowPower) d=z;
 NSError *e=nil; id<MTLLibrary> L=[d newLibraryWithSource:K options:nil error:&e];
 id<MTLCommandQueue> q=[d newCommandQueue]; id<MTLBuffer> bo=[d newBufferWithLength:64 options:0];
 id<MTLComputePipelineState> p1=[d newComputePipelineStateWithFunction:[L newFunctionWithName:@"rd16"] error:&e], p2=[d newComputePipelineStateWithFunction:[L newFunctionWithName:@"slab"] error:&e];
 
 { // warm-up: ~2 s of continuous work
   size_t wb = 256u<<20; id<MTLBuffer> bw=[d newBufferWithLength:wb options:MTLResourceStorageModePrivate]; uint wn=(uint)(wb/16);
   for (int r=0;r<150;r++){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder];
     [en setComputePipelineState:p1]; [en setBuffer:bw offset:0 atIndex:0]; [en setBuffer:bo offset:0 atIndex:1]; [en setBytes:&wn length:4 atIndex:2];
     [en dispatchThreadgroups:MTLSizeMake(1024,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; [en endEncoding]; [cb commit]; if (r==149) [cb waitUntilCompleted]; }
 }
 for (size_t mb : {4, 16, 33, 64, 256}) {
  size_t bytes = mb<<20; id<MTLBuffer> bx=[d newBufferWithLength:bytes options:MTLResourceStorageModePrivate]; uint n=(uint)(bytes/16);
  double best=1e9;
  for (int r=0;r<8;r++){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder];
   [en setComputePipelineState:p1]; [en setBuffer:bx offset:0 atIndex:0]; [en setBuffer:bo offset:0 atIndex:1]; [en setBytes:&n length:4 atIndex:2];
   [en dispatchThreadgroups:MTLSizeMake(1024,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted]; best=fmin(best,cb.GPUEndTime-cb.GPUStartTime); }
  printf("%4zu MB grid-stride        : %6.3f ms %5.1f GB/s\n", mb, best*1e3, bytes/best/1e9);
  { id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder]; int NB=40;
    for (int r=0;r<NB;r++){ [en setComputePipelineState:p1]; [en setBuffer:bx offset:0 atIndex:0]; [en setBuffer:bo offset:0 atIndex:1]; [en setBytes:&n length:4 atIndex:2];
    [en dispatchThreadgroups:MTLSizeMake(1024,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
    [en endEncoding]; [cb commit]; [cb waitUntilCompleted]; double t=(cb.GPUEndTime-cb.GPUStartTime)/NB;
    printf("%4zu MB grid-stride x40 batch: %6.3f ms %5.1f GB/s\n", mb, t*1e3, bytes/t/1e9); }
  for (uint S : {90u, 504u}) { best=1e9; uint nw = n / S; int nsg=4; int ngr = nw/nsg;
   for (int r=0;r<8;r++){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder];
    [en setComputePipelineState:p2]; [en setBuffer:bx offset:0 atIndex:0]; [en setBuffer:bo offset:0 atIndex:1]; [en setBytes:&S length:4 atIndex:2];
    [en dispatchThreadgroups:MTLSizeMake(ngr,1,1) threadsPerThreadgroup:MTLSizeMake(32*nsg,1,1)]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted]; best=fmin(best,cb.GPUEndTime-cb.GPUStartTime); }
   printf("%4zu MB slab/warp S=%4u (%5u B): %6.3f ms %5.1f GB/s\n", mb, S, S*16, best*1e3, (size_t)ngr*nsg*S*16/best/1e9); }
 }
}}
