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
    
    return 0;
}

extern "C" TL_EXPORT int call(float* __restrict__ Logits, int* __restrict__ CuSeqLenKS, int* __restrict__ CuSeqLenKE, int seq_len, int seq_len_kv, cudaStream_t stream=cudaStreamDefault) {

	{
		cudaLaunchConfig_t config;
		cudaLaunchAttribute attribute[1];
		attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
		attribute[0].val.programmaticStreamSerializationAllowed = 1;
		config.attrs = attribute;
		config.numAttrs = 1;
		config.stream = stream;
		config.gridDim = dim3(seq_len, 1, 1);
		config.blockDim = dim3(512, 1, 1);
		config.dynamicSmemBytes = 0;
		cudaLaunchKernelEx(&config, clean_logits__kernel, CuSeqLenKE, CuSeqLenKS, Logits, seq_len, seq_len_kv);
	}
	TILELANG_CHECK_LAST_ERROR("clean_logits__kernel");

	return 0;
}
