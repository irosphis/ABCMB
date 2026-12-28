"""Isolate a JAX platform allocator statistics call from ABCMB and the solver processes."""

import argparse
import os
from pathlib import Path

import jax
import jax.numpy as jnp

from .measure import begin, snapshot


def run(folder):
    if os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") != "platform":
        raise ValueError("The diagnostic is specific to the GPU platform allocator")
    metadata = begin(folder, "probe")
    a = jax.jit(lambda x: x + 1)(jnp.arange(64, dtype=jnp.float64))
    jax.block_until_ready(a)
    (device,) = a.devices()
    assert float(a[-1]) == 64.0 and device.platform == "gpu"
    metadata["before"] = "array and device synchronized"
    snapshot(folder, metadata)
    print("Probe calls memory_stats on the platform allocator", flush=True)
    stats = device.memory_stats()
    metadata["after"] = "returned"
    metadata["stats"] = stats
    snapshot(folder, metadata)
    print("Probe completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
