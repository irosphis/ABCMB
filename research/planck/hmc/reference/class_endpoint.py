"""CLASS and Cobaya endpoints for a CPU inference control with the same proposal."""

import os
from pathlib import Path
import subprocess
import time

import jax.numpy as jnp
import numpy as np
from forward.class_anchor import RESOLUTIONS


class ClassEndpoint:
    """Process isolation keeps CLIPY_NOJAX local to the independent score workers."""

    def __init__(self, python, data, workers, level="base"):
        if level not in RESOLUTIONS:
            raise ValueError("Unknown CLASS accuracy settings")
        self.level = level
        self.class_python = python
        self.data = data
        self.workers = workers
        self.setup = {}
        self.processes = []

    def accuracy(self):
        """Keep old base checkpoints valid. Bind finer grids to the numerical settings."""
        if self.level == "base":
            return {}
        return dict(reference_level=self.level, reference_overrides=dict(RESOLUTIONS[self.level]))

    def __enter__(self):
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.update(CLIPY_NOJAX="1", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        command = [str(self.class_python), "-u", str(Path(__file__).with_name("class_worker.py")),
                   str(self.data.resolve()), self.level]
        try:
            for _ in range(self.workers):
                self.processes.append(subprocess.Popen(
                    command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE))
            for p in self.processes:
                if p.stdout.read(5) != b"READY":
                    raise RuntimeError("CLASS worker failed to initialize")
        except BaseException:
            self.__exit__(True, None, None)
            raise
        return self

    def __exit__(self, exception, *_):
        failed = False
        for p in self.processes:
            if exception is not None and p.poll() is None:
                p.terminate()
            p.stdin.close()
        for p in self.processes:
            try:
                failed |= p.wait(timeout=30) != 0
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                failed = True
            p.stdout.close()
        if failed and exception is None:
            raise RuntimeError("A CLASS worker exited abnormally")

    def evaluate(self, x):
        start = time.perf_counter()
        rows = np.asarray(x, dtype="<f8")
        if rows.shape[1:] != (27,) or not np.isfinite(rows).all():
            raise ValueError("Expected physical parameters in Planck order")
        results = []
        count = 4+4*2509
        for lo in range(0, len(rows), self.workers):
            group = rows[lo:lo+self.workers]
            for p, data in zip(self.processes, group):
                p.stdin.write(data.tobytes())
                p.stdin.flush()
            for p in self.processes[:len(group)]:
                raw = p.stdout.read(count*8)
                if len(raw) != count*8:
                    raise RuntimeError("Incomplete CLASS reply")
                results.append(np.frombuffer(raw, dtype="<f8"))
        result = np.stack(results)
        elapsed = time.perf_counter()-start
        # CLASS and the reference likelihood are measured together.
        return (jnp.asarray(result[:, 4:].reshape(-1, 4, 2509)), jnp.asarray(result[:, :4]),
                np.array([len(x), 0, 0]), np.array([elapsed, 0., 0.]))
