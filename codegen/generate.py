#!/usr/bin/env python3
"""Lower the pinned upstream kernels without allocating tensors or invoking NVCC."""

import argparse
import hashlib
import json
import runpy
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import tilelang
from tilelang import tvm
from tilelang.jit.adapter.wrapper import TLCUDASourceWrapper


ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "upstream.lock.json").read_text())
PROFILE = json.loads((ROOT / "profiles.json").read_text())


def git(checkout, *args):
    return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()


def write(path, source):
    path.write_text(source.rstrip() + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="TileLang Git checkout")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "generated/sm90a")
    args = parser.parse_args()
    if version("tilelang") != LOCK["tilelang_version"]:
        parser.error(f"install tilelang=={LOCK['tilelang_version']}")
    if git(args.upstream, "rev-parse", "HEAD") != LOCK["tilelang_commit"]:
        parser.error(f"checkout TileLang {LOCK['tilelang_commit']}")
    example_path = "examples/deepseek_v32"
    if git(args.upstream, "status", "--porcelain", "--", example_path):
        parser.error(f"{example_path} must match the pinned commit")

    sys.path.insert(0, str((args.upstream / example_path).resolve()))
    from fp8_lighting_indexer import clean_logits_, mqa_attn_return_logits
    from topk_selector import tl_topk_impl

    with tempfile.TemporaryDirectory(prefix="dsa-tilelang-") as temp:
        staged = Path(temp) / "sparse_mla_fwd_pipelined.py"
        shutil.copyfile(args.upstream / example_path / staged.name, staged)
        patch = ROOT / "patches/sparse_mla_lse.patch"
        subprocess.run(["patch", "-s", "-p1", "-i", str(patch)], cwd=temp, check=True)
        sparse_mla_fwd = runpy.run_path(str(staged))["sparse_mla_fwd"]
        lower_kernels(args.output, mqa_attn_return_logits, clean_logits_, tl_topk_impl,
                      sparse_mla_fwd, patch)


def lower_kernels(output, mqa_attn_return_logits, clean_logits_, tl_topk_impl,
                  sparse_mla_fwd, patch):
    p = PROFILE
    target = tvm.target.Target({"kind": "cuda", "arch": p["target"]})
    kernels = (
        ("indexer", mqa_attn_return_logits, (None,) * 6,
         dict(heads=p["index_heads"], index_dim=p["index_dim"])),
        ("clean_logits", clean_logits_, (None,) * 3, {}),
        ("topk", tl_topk_impl, (None,) * 4, dict(topk=p["topk"])),
        ("sparse_mla", sparse_mla_fwd, (None,) * 4,
         dict(heads=p["mla_heads"], dim=p["latent_dim"], tail_dim=p["rope_dim"],
              topk=p["topk"], kv_stride=p["kv_stride"], kv_group=p["kv_groups"], CP0=False)),
    )
    manifest = {
        "upstream": LOCK,
        "profile": p,
        "patches": {patch.name: hashlib.sha256(patch.read_bytes()).hexdigest()},
        "kernels": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    reference = output / "reference"
    reference.mkdir(exist_ok=True)
    declarations = ["#pragma once", "#include <cuda.h>", "#include <cutlass/bfloat16.h>",
                    "using cutlass::bfloat16_t;"]
    launch_constants = []
    for name, kernel, positional, kwargs in kernels:
        kernel.target = target
        prim_func = kernel.get_tir(*positional, **kwargs)
        config = kernel.pass_configs or {}
        with tvm.transform.PassContext(opt_level=3, config=config), target:
            artifact = tilelang.lower(prim_func, target=target, enable_device_compile=False)
            wrapper = TLCUDASourceWrapper(
                tvm.IRModule.from_expr(prim_func), artifact.kernel_source, artifact.target,
                device_mod=artifact.device_mod, host_mod=artifact.host_mod, pass_configs=config,
            )
        symbols = list(wrapper.function_names)
        if len(symbols) != 1 or symbols[0] not in artifact.kernel_source:
            raise RuntimeError(f"unexpected device symbols for {name}: {symbols}")
        symbol = symbols[0]
        declaration, = (line for line in artifact.kernel_source.splitlines()
                        if line.startswith('extern "C" __global__ void ')
                        and f" {symbol}(" in line and line.endswith(";"))
        declarations.append(declaration)
        if wrapper.cluster_dims.get(symbol) is not None or [int(x) for x in wrapper.block_info[symbol][1:]] != [1, 1]:
            raise RuntimeError(f"launch topology changed for {name}")
        launch_constants.extend((
            f"inline constexpr int {name}_threads = {wrapper.block_info[symbol][0]};",
            f"inline constexpr int {name}_smem = {wrapper.dynamic_smem_buf[symbol] or 0};",
        ))
        write(reference / f"{name}.tir", artifact.host_mod.script() + "\n" + artifact.device_mod.script())
        write(reference / f"{name}_host.inc", wrapper.lib_code.removeprefix(artifact.kernel_source))
        manifest["kernels"][name] = {
            "symbol": symbol,
            "grid": [str(x) for x in wrapper.grid_info[symbol]],
            "block": [str(x) for x in wrapper.block_info[symbol]],
            "dynamic_shared_bytes": wrapper.dynamic_smem_buf[symbol],
            "pass_config": {str(k): v for k, v in config.items()},
            "nvcc_options": ["--use_fast_math"] if config.get(tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) else [],
            "sha256": write(output / f"{name}.cu", artifact.kernel_source),
        }
        print(f"Lowered {name} as {symbol}")
    header = declarations + ["", "namespace dsa::generated {"] + launch_constants + ["}"]
    manifest["abi_sha256"] = write(output / "kernel_abi.cuh", "\n".join(header))
    write(output / "manifest.json", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
