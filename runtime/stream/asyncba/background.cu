// A distinct shared object guarantees that no foreground handle, scratch
// buffer or CUDA stream is reused. Both solvers keep identical mathematics.
#define local_warm_ba async_warm_ba
#define local_optimize async_optimize
#include "../localba/ba.cu"
extern "C" int async_warm_on(int device){
    CHECK(cudaSetDevice(device));
    return async_warm_ba();
}
extern "C" int async_device_id(){
    int device=-1;
    CHECK(cudaGetDevice(&device));
    return device;
}
