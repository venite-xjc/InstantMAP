#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <string>
#include <memory>
#include <vector>
#include <unordered_map>

namespace instantmap {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Encoder = id<MTLComputeCommandEncoder>;
using Cmd = id<MTLCommandBuffer>;

inline void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
inline void check(bool ok, NSError *error, const char *message) {
    if(!ok) throw std::runtime_error(error ? error.localizedDescription.UTF8String : message);
}
inline uint32_t divUp(uint32_t n,uint32_t d) {return (n+d-1)/d;}
struct Device {
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    std::string folder;
    explicit Device(const char *path): folder(path) {
        gpu=MTLCreateSystemDefaultDevice();
        require(gpu && [gpu supportsFamily:MTLGPUFamilyApple7], "Apple GPU with SIMD-group matrix support required");
        queue=[gpu newCommandQueue];
        require(queue!=nil,"Cannot create Metal queue");
    }
    id<MTLLibrary> compile(const char *name) {
        NSString *path=[@(folder.c_str()) stringByAppendingPathComponent:@(name)];
        NSError *e=nil;
        NSString *src=[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&e];
        check(src!=nil,e,"Cannot read Metal source");
        MTLCompileOptions *opts=[MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0,*)) opts.mathMode=MTLMathModeSafe;
        else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled=NO;
#pragma clang diagnostic pop
        }
        auto lib=[gpu newLibraryWithSource:src options:opts error:&e];
        check(lib!=nil,e,"Metal library failed to compile");
        return lib;
    }
    Pipeline pipeline(id<MTLLibrary> lib,const char *name) {
        auto function=[lib newFunctionWithName:@(name)];
        require(function!=nil,name);
        NSError *err=nil;
        auto p=[gpu newComputePipelineStateWithFunction:function error:&err];
        check(p!=nil,err,"Cannot create Metal pipeline");
        require(p.threadExecutionWidth==32,"Expected 32-wide Apple SIMD groups");
        return p;
    }
    Buffer buffer(size_t bytes,bool cpu=true) {
        require(bytes && bytes<=gpu.maxBufferLength,"Requested buffer exceeds device limit");
        auto b=[gpu newBufferWithLength:bytes options:(cpu ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)];
        require(b!=nil,"Metal allocation failed");
        return b;
    }
    Cmd command() {
        Cmd c=[queue commandBuffer];
        require(c!=nil,"Cannot obtain command buffer");
        return c;
    }
    static void finish(Cmd c) {
        [c commit];
        [c waitUntilCompleted];
        check(c.status==MTLCommandBufferStatusCompleted,c.error,"Metal execution failed");
    }
    static Encoder kernel(Cmd c, Pipeline p,std::initializer_list<Buffer> buffers) {
        Encoder e=[c computeCommandEncoder];
        require(e!=nil,"Unable to encode kernel");
        [e setComputePipelineState:p];
        int index=0;
        for(Buffer buf:buffers) [e setBuffer:buf offset:0 atIndex:index++];
        return e;
    }
    static void dispatch(Encoder e, MTLSize blocks, unsigned threads) {
        [e dispatchThreadgroups:blocks threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
        [e endEncoding];
    }
    static void zero(Cmd c,Buffer b) {
        id<MTLBlitCommandEncoder> blit=[c blitCommandEncoder];
        [blit fillBuffer:b range:NSMakeRange(0,b.length) value:0];
        [blit endEncoding];
    }
};

inline thread_local std::string error_text;
template<class F> int protect(F fn) {
    @autoreleasepool {
        try { fn(); return 0; }
        catch (const std::exception& ex) {error_text=ex.what();return -1;}
    }
}
} // namespace instantmap
