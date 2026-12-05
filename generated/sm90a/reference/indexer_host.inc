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
    
    cudaError_t result_mqa_attn_return_logits_kernel = cudaFuncSetAttribute(mqa_attn_return_logits_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 116736);
    if (result_mqa_attn_return_logits_kernel != cudaSuccess) {
        snprintf(error_buf, ERROR_BUF_SIZE, "Failed to set the allowed dynamic shared memory size to %d with error: %s", 116736, cudaGetErrorString(result_mqa_attn_return_logits_kernel));
        return -1;
    }

    return 0;
}

extern "C" TL_EXPORT int call(fp8_e4_t* __restrict__ IndexQ, fp8_e4_t* __restrict__ IndexK, float* __restrict__ IndexKScale, float* __restrict__ Weights, int* __restrict__ CuSeqLenKS, int* __restrict__ CuSeqLenKE, float* __restrict__ Logits, int seq_len_kv, int seq_len, cudaStream_t stream=cudaStreamDefault) {

	CUtensorMap IndexK_desc;
	CUtensorMapDataType IndexK_desc_type= (CUtensorMapDataType)0;
	cuuint32_t IndexK_desc_tensorRank= 2;
	void *IndexK_desc_globalAddress= IndexK;
	cuuint64_t IndexK_desc_globalDim[2]= {128,seq_len_kv};
	cuuint64_t IndexK_desc_globalStride[2]= {1,128};
	cuuint32_t IndexK_desc_boxDim[2]= {128,256};
	cuuint32_t IndexK_desc_elementStrides[2]= {1,1};
	CUtensorMapInterleave IndexK_desc_interleave= (CUtensorMapInterleave)0;
	CUtensorMapSwizzle IndexK_desc_swizzle= (CUtensorMapSwizzle)3;
	CUtensorMapL2promotion IndexK_desc_l2Promotion= (CUtensorMapL2promotion)2;
	CUtensorMapFloatOOBfill IndexK_desc_oobFill= (CUtensorMapFloatOOBfill)0;

	CUresult IndexK_desc_result = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
    &IndexK_desc, IndexK_desc_type, IndexK_desc_tensorRank, IndexK_desc_globalAddress, IndexK_desc_globalDim, IndexK_desc_globalStride + 1, IndexK_desc_boxDim, IndexK_desc_elementStrides, IndexK_desc_interleave, IndexK_desc_swizzle, IndexK_desc_l2Promotion, IndexK_desc_oobFill);

	if (IndexK_desc_result != CUDA_SUCCESS) {
		snprintf(error_buf, ERROR_BUF_SIZE, "Error: Failed to initialize the TMA descriptor IndexK_desc");
		return -1;
	}

	CUtensorMap IndexQ_desc;
	CUtensorMapDataType IndexQ_desc_type= (CUtensorMapDataType)0;
	cuuint32_t IndexQ_desc_tensorRank= 2;
	void *IndexQ_desc_globalAddress= IndexQ;
	cuuint64_t IndexQ_desc_globalDim[2]= {128,seq_len * 64};
	cuuint64_t IndexQ_desc_globalStride[2]= {1,128};
	cuuint32_t IndexQ_desc_boxDim[2]= {128,128};
	cuuint32_t IndexQ_desc_elementStrides[2]= {1,1};
	CUtensorMapInterleave IndexQ_desc_interleave= (CUtensorMapInterleave)0;
	CUtensorMapSwizzle IndexQ_desc_swizzle= (CUtensorMapSwizzle)3;
	CUtensorMapL2promotion IndexQ_desc_l2Promotion= (CUtensorMapL2promotion)2;
	CUtensorMapFloatOOBfill IndexQ_desc_oobFill= (CUtensorMapFloatOOBfill)0;

	CUresult IndexQ_desc_result = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
    &IndexQ_desc, IndexQ_desc_type, IndexQ_desc_tensorRank, IndexQ_desc_globalAddress, IndexQ_desc_globalDim, IndexQ_desc_globalStride + 1, IndexQ_desc_boxDim, IndexQ_desc_elementStrides, IndexQ_desc_interleave, IndexQ_desc_swizzle, IndexQ_desc_l2Promotion, IndexQ_desc_oobFill);

	if (IndexQ_desc_result != CUDA_SUCCESS) {
		snprintf(error_buf, ERROR_BUF_SIZE, "Error: Failed to initialize the TMA descriptor IndexQ_desc");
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
		config.gridDim = dim3((seq_len + 1) / 2, 1, 1);
		config.blockDim = dim3(640, 1, 1);
		config.dynamicSmemBytes = 116736;
		cudaLaunchKernelEx(&config, mqa_attn_return_logits_kernel, CuSeqLenKE, CuSeqLenKS, IndexKScale, IndexK_desc, IndexQ_desc, Logits, Weights, seq_len, seq_len_kv);
	}
	TILELANG_CHECK_LAST_ERROR("mqa_attn_return_logits_kernel");

	return 0;
}
