"""Optional Linux CUDA 12 binding for XLA. Compiled once per specialization."""

import ctypes
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
import subprocess
import tempfile
from threading import RLock

import jax
import jax.numpy as jnp

from .options import Evolution
from .source import kernel_source

LOCK = RLock()


def cuda_unit(name, kernel, handler):
    """Generate one translation unit with an independent NVRTC cache per context."""
    runtime = Path(__file__).with_name("runtime.cc").read_text()
    return (runtime.replace("@NAME@", name).replace("@KERNEL@", kernel)
            .replace("@BINDING@", handler.strip()))


def translation_unit(pe, grid, directions, *, warp=False, evolution=Evolution()):
    if not jax.config.x64_enabled:
        raise ValueError("Use JAX_ENABLE_X64=true for the physical CUDA solver")
    kernel = kernel_source(pe, grid, directions, warp=warp, **evolution.options())
    cols, _ = pe._table_layout()
    header = Path(__file__).with_name("binding.cc").read_text()
    handler = (header.replace("@COLUMNS@", str(directions+1)).replace("@ROWS@", str(grid.size))
               .replace("@KEEP@", str(103 if cols is None else len(cols))))
    return cuda_unit("evolve", kernel, handler)


def compile_binding(source, dest):
    # The modax/Enzyme wheels use the merged CUDA 13 toolkit layout.
    # Preserve the original toolchain when both toolkits are present.
    try:
        runtime = distribution("nvidia-cuda-runtime-cu12").locate_file("nvidia/cuda_runtime")
        nvrtc = distribution("nvidia-cuda-nvrtc-cu12").locate_file("nvidia/cuda_nvrtc")
        major = 12
    except PackageNotFoundError:
        runtime = distribution("nvidia-cuda-runtime").locate_file("nvidia/cu13")
        nvrtc = distribution("nvidia-cuda-nvrtc").locate_file("nvidia/cu13")
        major = 13
    subprocess.run(["c++", "-std=c++17", "-O2", "-fPIC", "-shared", "-x", "c++", "-",
                    "-I", str(runtime/"include"), "-I", str(nvrtc/"include"),
                    "-isystem", jax.ffi.include_dir(), "-L", str(nvrtc/"lib"),
                    f"-Wl,-rpath,{nvrtc/'lib'}", f"-l:libnvrtc.so.{major}", "-o", str(dest)],
                   input=source, text=True, check=True)


@lru_cache(maxsize=None)
def _register(source):
    name = "abcmb_cuda_" + sha256(source.encode()).hexdigest()[:24]
    # Driver libraries are supplied by the machine, not by the CUDA Python wheel.
    driver = ctypes.CDLL("libcuda.so.1", mode=ctypes.RTLD_GLOBAL)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"kernel.so"
        compile_binding(source, path)
        lib = ctypes.CDLL(str(path))
    jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(lib.abcmb_call), platform="CUDA")
    return name, lib, driver


def register(source):
    with LOCK:
        target, _, _ = _register(source)
    return target


def make_call(pe, grid, directions, *, warp=False, evolution=Evolution()):
    """Bind a pure JIT-compatible launch for a statically known direction count."""
    target = register(translation_unit(pe, grid, directions, warp=warp, evolution=evolution))
    cols, _ = pe._table_layout()
    count = 103 if cols is None else len(cols)

    def launch(fields, start, cut, y, saves, k):
        nc, batch, width = start.shape
        n = saves.shape[-1]
        expected = ((nc, batch, grid.size, 64), start.shape, start.shape,
                    (*start.shape, 103), (nc, batch, n), (width,))
        args = fields, start, cut, y, saves, k
        if nc != directions+1 or tuple(v.shape for v in args) != expected:
            raise ValueError("Incompatible physical inputs")
        if any(v.dtype != jnp.float64 for v in args):
            raise TypeError("The scalar kernel accepts only FP64 physical inputs")
        shapes = (jax.ShapeDtypeStruct((nc, batch, width, n, count), jnp.float64),
                  jax.ShapeDtypeStruct((batch, width, 4), jnp.int32))
        return jax.ffi.ffi_call(target, shapes, vmap_method="sequential")(*args)
    return launch
