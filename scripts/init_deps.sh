#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
git submodule update --init --depth 1 --jobs 2
git -C third_party/tilelang submodule update --init --depth 1 3rdparty/cutlass
git -C third_party/flashmla submodule update --init --depth 1 csrc/cutlass
git -C third_party/deepgemm submodule update --init --depth 1 third-party/cutlass
