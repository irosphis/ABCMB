"""Execute modax FP64 value kernels alongside the FP32 Enzyme force.

The compiler precision in modax 0.9.0 is process-wide. Only compilation
takes place in the second process. The GPU context, JAX program, host
background and acceptance calculation stay in the original process.
"""

from contextlib import contextmanager
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import jax
import jax.numpy as jnp

from .double_image import PHASES, dimensions

# modax 0.9.0 hashes the original generated solver and the reversible
# selected-save substitutions provide a second, stricter build identity.
TARGET = "0a95384a5a8fc494957bd361eec1f17f88fe1f0181d7ff799279fc10e0892581"


def kinds():
    from modax._jax_numba_custom_call import ABI_ARRAY, ABI_SCALAR_F64, ABI_SCALAR_I32

    return (ABI_ARRAY,) * 3 + (ABI_SCALAR_F64,) * 3 + (ABI_SCALAR_I32,) * 2 + (ABI_ARRAY,) * 3


def check_images(record, target):
    if (
        record["precision"] != "double"
        or tuple(record["compiler_target"]) != tuple(target)
        or record["kernel"]["source_sha256"] != TARGET
        or tuple(image["phase"] for image in record["images"]) != PHASES
    ):
        raise RuntimeError("Incompatible FP64 kernel build")
    for image in record["images"]:
        spec = dimensions(image["phase"])
        if (
            any(image[k] != v for k, v in spec.items())
            or tuple(image["input_kinds"]) != kinds()
            or image["block"] <= 0
            or image["block"] > 1024
            or not image["entry"]
        ):
            raise RuntimeError("FP64 interval declaration does not match the active ABCMB system")


def bind(launch, phase, y, times, params, table, rows, settings):
    """The subset of the modax reader ABI with one table and no sensitivities."""
    from modax._jax_numba_custom_call import ffi_abi_call

    dims = dimensions(phase)
    count, n = y.shape
    weights = settings.error_weights
    if (
        not jax.config.x64_enabled
        or count < 1
        or n != dims["n"]
        or times.ndim != 2
        or times.shape[0] != count
        or times.shape[1] < 2
        or params.shape != (count, dims["params"])
        or rows.shape != (count,)
        or table.ndim != 3
        or table.shape[2] != 17
        or table.shape[1] < 2
        or weights.shape != y.shape
        or rows.dtype != jnp.int32
        or any(a.dtype != jnp.float64 for a in (y, times, params, table, weights))
    ):
        raise ValueError(
            "Provide one FP64 state, time grid, weight and compact parameter row per mode"
        )
    cols = len(dims["outputs"])
    stats = jax.ShapeDtypeStruct((count,), jnp.int32)
    specs = (
        jax.ShapeDtypeStruct((count, 1, n), jnp.float64),
        stats,
        stats,
        stats,
        jax.ShapeDtypeStruct((count, times.shape[1] * cols), jnp.float64),
    )
    raw = ffi_abi_call(
        launch,
        (y, times.reshape(-1), params, jnp.asarray(weights), table, rows[:, None]),
        specs,
        input_kinds=kinds(),
        scalar_f64_values=(settings.dt0, settings.rtol, settings.atol),
        scalar_i32_values=(settings.max_steps, count),
    )
    last, accepted, rejected, loops, history = raw
    return (
        last,
        history.reshape(count, times.shape[1], 1, cols),
        dict(accepted_steps=accepted, rejected_steps=rejected, loop_steps=loops),
    )


@contextmanager
def primary():
    """Bind the same CUDA primary context as the single JAX device for loading only."""
    devices = jax.local_devices(backend="gpu")
    if len(devices) != 1:
        raise RuntimeError("Expose one CUDA device to the mixed precision sampler")
    driver = ctypes.CDLL("libcuda.so.1")
    device = int(devices[0].local_hardware_id)
    ctx = ctypes.c_void_p()

    def check(code):
        if code != 0:
            raise RuntimeError(f"Unable to bind the JAX CUDA primary context ({code})")

    check(driver.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), device))
    try:
        check(driver.cuCtxPushCurrent_v2(ctx))
        try:
            yield driver
        finally:
            previous = ctypes.c_void_p()
            check(driver.cuCtxPopCurrent_v2(ctypes.byref(previous)))
    finally:
        # Release only our extra reference. The primary JAX client owns the context.
        check(driver.cuDevicePrimaryCtxRelease_v2(device))


def load_function(driver, image, path):
    # Only read the just-built private image. The program never accepts
    # binary paths, deserialized functions or module handles as user input.
    code = path.read_bytes()
    if len(code) != image["size_bytes"] or hashlib.sha256(code).hexdigest() != image["sha256"]:
        raise ValueError("Incomplete FP64 kernel image")
    # Follow modax.compile_kernel, using the CUDA driver directly.
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    status = driver.cuModuleLoadData(ctypes.byref(module), ctypes.c_char_p(code))
    if status != 0 or module.value is None:
        raise RuntimeError(f"CUDA module load failed: {status}")
    status = driver.cuModuleGetFunction(ctypes.byref(fn), module, image["entry"].encode())
    if status != 0 or fn.value is None:
        raise RuntimeError(f"CUDA entry lookup failed: {status}")
    return module, fn.value


def assemble(directory, count, comparison=False):
    with primary() as driver:
        return _assemble(directory, count, driver, comparison)


def _assemble(directory, count, driver, comparison):
    from modax._jax_numba_custom_call import CudaLaunch, compile_target, l2_resident_shared_memory

    record = json.loads((directory / "metadata.json").read_text())
    check_images(record, compile_target())
    launches = {}
    owners = []
    for image in record["images"]:
        phase = image["phase"]
        owner, fn = load_function(driver, image, directory / f"{phase}.cubin")
        owners.append(owner)
        block = image["block"]
        for n in (count, count // 2) if comparison else (count,):
            grid = (n + block - 1) // block
            memory = int(l2_resident_shared_memory(fn, block, grid))
            config = dict(grid=grid, shared_bytes=memory, trajectories=n)
            if n == count:
                image.update(config)
            else:
                image["half"] = config
            launches[phase, n] = CudaLaunch(fn, (grid, 1, 1), (block, 1, 1), memory)

    def call(phase, y, *args):
        key = phase, y.shape[0]
        if key not in launches or not owners:
            raise ValueError("Unexpected FP64 launch geometry")
        return bind(launches[key], phase, y, *args)

    return call, record


@contextmanager
def compiler(overlay):
    """Compile in parallel with model setup. Tear down the compiler on early exits."""
    with tempfile.TemporaryDirectory(prefix="abcmb-fp64-") as folder:
        env = dict(os.environ, JAX_PLATFORMS="cpu", MODAX_TARGET="cuda", JAX_ENABLE_X64="true")
        env["PYTHONPATH"] = os.pathsep.join((str(overlay), env.get("PYTHONPATH", "")))
        # Simultaneous writers must not share a Numba cache index.
        env["NUMBA_CACHE_DIR"] = str(Path.cwd() / "cache-value64")
        start = time.monotonic()
        proc = subprocess.Popen([sys.executable, "-m", "modax_pe.double_image", folder], env=env)
        try:

            def finish(count, *, comparison=False):
                wait = time.monotonic()
                if proc.wait():
                    raise RuntimeError("FP64 compiler process failed")
                done = time.monotonic()
                call, record = assemble(Path(folder), count, comparison)
                record.update(
                    wait_s=done - wait, build_window_s=done - start, load_s=time.monotonic() - done
                )
                return call, record

            yield finish
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
