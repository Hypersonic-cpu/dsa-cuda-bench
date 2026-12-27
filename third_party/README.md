# Upstream CUDA dependencies

Run `./scripts/init_deps.sh` after cloning or changing revisions. The parent
repository pins TileLang and FlashMLA through Git submodules. Each upstream
repository pins its own CUTLASS submodule. TVM is supplied by the TileLang
wheel for regeneration and its source checkout is optional.

Use `git submodule status --recursive` to inspect the revisions. A leading
minus for TileLang's TVM checkout is expected with the minimal setup.
When updating TileLang, update `codegen/upstream.lock.json` and regenerate
the CUDA sources as described in the main README.

CMake applies `codegen/patches/cuda_build.patch` in the build tree. It makes
two TileLang debug helpers inline for linking and uses PTX mapa for the
FlashMLA two-CTA peer address. Neither checkout needs local edits.
