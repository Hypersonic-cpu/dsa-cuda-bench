#include <cutlass/cuda_host_adapter.hpp>

#ifdef _WIN32
#define TL_EXPORT __declspec(dllexport)
#else
#define TL_EXPORT
#endif

#define ERROR_BUF_SIZE 1024
static char error_buf[ERROR_BUF_SIZE];

extern "C" TL_EXPORT const char* get_last_error() {
    return error_buf;
}

extern "C" TL_EXPORT int init() {
    error_buf[0] = '\0';
    
    cudaError_t result_tl_topk_impl_kernel = cudaFuncSetAttribute(tl_topk_impl_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 33840);
    if (result_tl_topk_impl_kernel != cudaSuccess) {
        snprintf(error_buf, ERROR_BUF_SIZE, "Failed to set the allowed dynamic shared memory size to %d with error: %s", 33840, cudaGetErrorString(result_tl_topk_impl_kernel));
        return -1;
    }

    return 0;
}

extern "C" TL_EXPORT int call(float* __restrict__ input, int* __restrict__ index, int* __restrict__ starts, int* __restrict__ ends, int batch, int seq_len, cudaStream_t stream=cudaStreamDefault) {

	{
		cudaLaunchConfig_t config;
		cudaLaunchAttribute attribute[1];
		attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
		attribute[0].val.programmaticStreamSerializationAllowed = 1;
		config.attrs = attribute;
		config.numAttrs = 1;
		config.stream = stream;
		config.gridDim = dim3(batch, 1, 1);
		config.blockDim = dim3(1024, 1, 1);
		config.dynamicSmemBytes = 33840;
		cudaLaunchKernelEx(&config, tl_topk_impl_kernel, ends, index, input, starts, batch, seq_len);
	}
	TILELANG_CHECK_LAST_ERROR("tl_topk_impl_kernel");

	return 0;
}
