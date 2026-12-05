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
    
    cudaError_t result_sparse_mla_fwd_kernel = cudaFuncSetAttribute(sparse_mla_fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 229632);
    if (result_sparse_mla_fwd_kernel != cudaSuccess) {
        snprintf(error_buf, ERROR_BUF_SIZE, "Failed to set the allowed dynamic shared memory size to %d with error: %s", 229632, cudaGetErrorString(result_sparse_mla_fwd_kernel));
        return -1;
    }

    return 0;
}

extern "C" TL_EXPORT int call(bfloat16_t* __restrict__ Q, bfloat16_t* __restrict__ KV, int* __restrict__ Indices, int* __restrict__ q_start_index_s, bfloat16_t* __restrict__ Output, float* __restrict__ Lse, int batch, int seq_len, int seq_len_kv, cudaStream_t stream=cudaStreamDefault) {

	CUtensorMap Output_desc;
	CUtensorMapDataType Output_desc_type= (CUtensorMapDataType)9;
	cuuint32_t Output_desc_tensorRank= 4;
	void *Output_desc_globalAddress= Output;
	cuuint64_t Output_desc_globalDim[4]= {512,128,seq_len,batch};
	cuuint64_t Output_desc_globalStride[4]= {2,1024,131072,(int64_t)seq_len * 131072};
	cuuint32_t Output_desc_boxDim[4]= {64,64,1,1};
	cuuint32_t Output_desc_elementStrides[4]= {1,1,1,1};
	CUtensorMapInterleave Output_desc_interleave= (CUtensorMapInterleave)0;
	CUtensorMapSwizzle Output_desc_swizzle= (CUtensorMapSwizzle)3;
	CUtensorMapL2promotion Output_desc_l2Promotion= (CUtensorMapL2promotion)2;
	CUtensorMapFloatOOBfill Output_desc_oobFill= (CUtensorMapFloatOOBfill)0;

	CUresult Output_desc_result = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
    &Output_desc, Output_desc_type, Output_desc_tensorRank, Output_desc_globalAddress, Output_desc_globalDim, Output_desc_globalStride + 1, Output_desc_boxDim, Output_desc_elementStrides, Output_desc_interleave, Output_desc_swizzle, Output_desc_l2Promotion, Output_desc_oobFill);

	if (Output_desc_result != CUDA_SUCCESS) {
		snprintf(error_buf, ERROR_BUF_SIZE, "Error: Failed to initialize the TMA descriptor Output_desc");
		return -1;
	}

	CUtensorMap Q_desc;
	CUtensorMapDataType Q_desc_type= (CUtensorMapDataType)9;
	cuuint32_t Q_desc_tensorRank= 4;
	void *Q_desc_globalAddress= Q;
	cuuint64_t Q_desc_globalDim[4]= {576,128,seq_len,batch};
	cuuint64_t Q_desc_globalStride[4]= {2,1152,147456,(int64_t)seq_len * 147456};
	cuuint32_t Q_desc_boxDim[4]= {64,64,1,1};
	cuuint32_t Q_desc_elementStrides[4]= {1,1,1,1};
	CUtensorMapInterleave Q_desc_interleave= (CUtensorMapInterleave)0;
	CUtensorMapSwizzle Q_desc_swizzle= (CUtensorMapSwizzle)3;
	CUtensorMapL2promotion Q_desc_l2Promotion= (CUtensorMapL2promotion)2;
	CUtensorMapFloatOOBfill Q_desc_oobFill= (CUtensorMapFloatOOBfill)0;

	CUresult Q_desc_result = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
    &Q_desc, Q_desc_type, Q_desc_tensorRank, Q_desc_globalAddress, Q_desc_globalDim, Q_desc_globalStride + 1, Q_desc_boxDim, Q_desc_elementStrides, Q_desc_interleave, Q_desc_swizzle, Q_desc_l2Promotion, Q_desc_oobFill);

	if (Q_desc_result != CUDA_SUCCESS) {
		snprintf(error_buf, ERROR_BUF_SIZE, "Error: Failed to initialize the TMA descriptor Q_desc");
		return -1;
	}

	{
		cudaLaunchConfig_t config;
		cudaLaunchAttribute attribute[1];
		attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
		attribute[0].val.programmaticStreamSerializationAllowed = 1;
		config.attrs = attribute;
		config.numAttrs = 1;
		config.stream = stream;
		config.gridDim = dim3(seq_len * 2, batch, 1);
		config.blockDim = dim3(384, 1, 1);
		config.dynamicSmemBytes = 229632;
		cudaLaunchKernelEx(&config, sparse_mla_fwd_kernel, Indices, KV, Lse, Output_desc, Q_desc, q_start_index_s, batch, seq_len, seq_len_kv);
	}
	TILELANG_CHECK_LAST_ERROR("sparse_mla_fwd_kernel");

	return 0;
}
