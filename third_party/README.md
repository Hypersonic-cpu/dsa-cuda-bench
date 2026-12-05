# CUDA headers

The TileLang 0.1.15 Linux wheel supplies these unmodified include dependencies
for the SM90a generated CUDA, except for two `inline` qualifiers in
`tl_templates/cuda/debug.h`. The qualifiers let several generated translation
units link together; neither debug helper is called by these kernels.

The pinned TileLang checkout records CUTLASS and TVM revisions in
[`codegen/upstream.lock.json`](../codegen/upstream.lock.json). This directory
contains the TileLang and CUTLASS header dependencies reported by NVCC 12.8 on
Linux x86-64, along with their upstream licenses. TVM is needed only during
generation and is supplied by the TileLang wheel.
