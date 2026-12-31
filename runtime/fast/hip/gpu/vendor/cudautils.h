#ifndef CUDAUTILS_H
#define CUDAUTILS_H

#include <hip/hip_runtime.h>

#include <cstdio>
#include <iostream>

#ifdef WIN32
#include <intrin.h>
#endif

#define safeCall(err)       __safeCall(err, __FILE__, __LINE__)
#define safeThreadSync()    __safeThreadSync(__FILE__, __LINE__)
#define checkMsg(msg)       __checkMsg(msg, __FILE__, __LINE__)

inline void __safeCall(hipError_t err, const char *file, const int line)
{
  if (hipSuccess != err) {
    fprintf(stderr, "safeCall() Runtime API error in file <%s>, line %i : %s.\n", file, line, hipGetErrorString(err));
    exit(-1);
  }
}

inline void __safeThreadSync(const char *file, const int line)
{
  hipError_t err = hipDeviceSynchronize();
  if (hipSuccess != err) {
    fprintf(stderr, "threadSynchronize() Driver API error in file '%s' in line %i : %s.\n", file, line, hipGetErrorString(err));
    exit(-1);
  }
}

inline void __checkMsg(const char *errorMessage, const char *file, const int line)
{
  hipError_t err = hipGetLastError();
  if (hipSuccess != err) {
    fprintf(stderr, "checkMsg() CUDA error: %s in file <%s>, line %i : %s.\n", errorMessage, file, line, hipGetErrorString(err));
    exit(-1);
  }
}

inline bool deviceInit(int dev)
{
  int deviceCount;
  safeCall(hipGetDeviceCount(&deviceCount));
  if (deviceCount == 0) {
    fprintf(stderr, "CUDA error: no devices supporting CUDA.\n");
    return false;
  }
  if (dev < 0) dev = 0;						
  if (dev > deviceCount-1) dev = deviceCount - 1;
  hipDeviceProp_t deviceProp;
  safeCall(hipGetDeviceProperties(&deviceProp, dev));
  if (deviceProp.major < 1) {
    fprintf(stderr, "error: device does not support CUDA.\n");
    return false;					
  }
  safeCall(hipSetDevice(dev));
  return true;
}

class TimerGPU {
public:
  hipEvent_t start, stop; 
  hipStream_t stream;
  TimerGPU(hipStream_t stream_ = 0) : stream(stream_) {
    hipEventCreate(&start); 
    hipEventCreate(&stop); 
    hipEventRecord(start, stream); 
  }
  ~TimerGPU() {
    hipEventDestroy(start); 
    hipEventDestroy(stop);  
  }
  float read() {
    hipEventRecord(stop, stream); 
    hipEventSynchronize(stop); 
    float time;
    hipEventElapsedTime(&time, start, stop);
    return time;
  }
};

class TimerCPU
{
  static const int bits = 10;
public:
  long long beg_clock;
  float freq;
  TimerCPU(float freq_) : freq(freq_) {   // freq = clock frequency in MHz
    beg_clock = getTSC(bits);
  }
  long long getTSC(int bits) {
#ifdef WIN32
    return __rdtsc()/(1LL<<bits);
#else
    unsigned int low, high;
    __asm__(".byte 0x0f, 0x31" :"=a" (low), "=d" (high));
    return ((long long)high<<(32-bits)) | ((long long)low>>bits);
#endif
  }
  float read() {
    long long end_clock = getTSC(bits);
    long long Kcycles = end_clock - beg_clock;
    float time = (float)(1<<bits)*Kcycles/freq/1e3f;
    return time;
  }
};

template <class T>
__device__ __inline__ T ShiftDown(T var, unsigned int delta, int width = 32) {
#if (HIP_VERSION >= 9000)
  return __shfl_down_sync(0xffffffffULL, var, delta, width);
#else
  return __shfl_down(var, delta, width);
#endif
}

template <class T>
__device__ __inline__ T ShiftUp(T var, unsigned int delta, int width = 32) {
#if (HIP_VERSION >= 9000)
  return __shfl_up_sync(0xffffffffULL, var, delta, width);
#else
  return __shfl_up(var, delta, width);
#endif
}

template <class T>
__device__ __inline__ T Shuffle(T var, unsigned int lane, int width = 32) {
#if (HIP_VERSION >= 9000)
  return __shfl_sync(0xffffffffULL, var, lane, width);
#else
  return __shfl(var, lane, width);
#endif
}


#endif
