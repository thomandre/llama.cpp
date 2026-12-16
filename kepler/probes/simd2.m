#import <Metal/Metal.h>
int main(){ @autoreleasepool {
 id<MTLDevice> d = nil; for (id<MTLDevice> x in MTLCopyAllDevices()) if (!x.lowPower) d = x;
 printf("%s\n", d.name.UTF8String);
 NSArray *tests = @[
  @[@"shuffle_xor f", @"o[t] = simd_shuffle_xor((float)t, 1u);", @"1"],
  @[@"shuffle_xor half", @"o[t] = simd_shuffle_xor((half)t, 1u);", @"1"],
  @[@"shuffle_xor float4", @"o[t] = simd_shuffle_xor(float4(t), 1u).x;", @"1"],
  @[@"shuffle_down int", @"o[t] = simd_shuffle_down((int)t, 1u);", @"1"],
  @[@"shuffle_up", @"o[t] = simd_shuffle_up((float)t, 1u);", @"0"],
  @[@"shuffle idx", @"o[t] = simd_shuffle((float)t, 5u);", @"5"],
  @[@"simd_max", @"o[t] = simd_max((float)t);", @"31"],
  @[@"simd_min", @"o[t] = simd_min((float)t);", @"0"],
  @[@"prefix_excl_sum", @"o[t] = simd_prefix_exclusive_sum((float)t);", @"0"],
  @[@"simd_ballot", @"o[t] = (float)(uint64_t)simd_ballot(t<3);", @"7"],
  @[@"simd_vote all", @"o[t] = simd_all(t<64) ? 1 : 0;", @"1"],
  @[@"simd_any", @"o[t] = simd_any(t==3) ? 1 : 0;", @"1"],
  @[@"emu sum via xor", @"float v=(float)t; for (ushort m=16;m>0;m>>=1) v += simd_shuffle_xor(v, m); o[t]=v;", @"496"],
  @[@"emu sum via down", @"float v=(float)t; for (ushort m=16;m>0;m>>=1) v += simd_shuffle_down(v, m); o[t]=simd_broadcast(v,0);", @"496"],
  @[@"lane id", @"o[t] = (float)l;", @"0"],
  @[@"simd width", @"o[t] = (float)w;", @"32"],
 ];
 for (NSArray *tt in tests) {
  NSString *s = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device float *o [[buffer(0)]], uint t [[thread_index_in_threadgroup]], ushort l [[thread_index_in_simdgroup]], ushort w [[threads_per_simdgroup]]) { %@ }", tt[1]];
  NSError *e=nil; MTLCompileOptions *op=[MTLCompileOptions new]; op.languageVersion=MTLLanguageVersion2_3;
  id<MTLLibrary> lib=[d newLibraryWithSource:s options:op error:&e];
  id<MTLComputePipelineState> ps = lib ? [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&e] : nil;
  NSString *res=@"-";
  if (ps) { id<MTLBuffer> b=[d newBufferWithLength:64*4 options:MTLResourceStorageModeShared];
   id<MTLCommandBuffer> cb=[[d newCommandQueue] commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder];
   [en setComputePipelineState:ps]; [en setBuffer:b offset:0 atIndex:0]; [en dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
   float *f=(float*)b.contents; res=[NSString stringWithFormat:@"%g (lane31=%g lane32=%g) teW=%lu", f[0], f[31], f[32], (unsigned long)ps.threadExecutionWidth]; }
  printf("%-20s expect %-4s -> %s %s\n", [tt[0] UTF8String], [tt[2] UTF8String], res.UTF8String, e ? e.localizedDescription.UTF8String : "");
 }
}}
