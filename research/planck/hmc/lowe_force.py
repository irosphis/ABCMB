"""Optional lowE proposal force. The likelihood and acceptance test stay in target.py."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class LowEForce:
    table: np.ndarray
    factor: np.ndarray
    first: int
    calibration: int

    @classmethod
    def read(cls, data, names):
        import clipy
        from target import FILES

        path, = data.rglob(dict(FILES)["SimAll_EE"])
        low = clipy.clik(str(path))
        tab = low._internal
        if (tuple(low.get_lmax()) != (-1, 29, -1, -1, -1, -1)
                or tuple(low.get_extra_parameter_names()) != ("A_planck",)
                or tab.free_calib != "A_planck" or tab.lmin != 2 or tab.lmax != 29):
            raise ValueError("The secant proposal requires the original Planck 2018 SimAll EE table")
        weights = np.asarray(tab.llp1)/tab.stepEE
        table = np.asarray(tab.probEE)
        if (weights.shape != (28,) or table.shape != (28, tab.nstepsEE)
                or not np.isfinite(table).all() or np.any(weights <= 0)):
            raise ValueError("Invalid lowE lookup table")
        return cls(table, weights, 2, names.index("A_planck"))

    @property
    def multipoles(self):
        return slice(self.first, self.first+len(self.factor))

    def kick(self, x, c):
        """Derivative of a one-bin half-width uniform average used only for momentum."""
        a = x[:, self.calibration, None]
        r = jnp.asarray(self.factor)/(a*a)
        u = c[:, 1, self.multipoles]*r
        idx = jnp.floor(u).astype(jnp.int32)
        table = jnp.asarray(self.table)
        rows = jnp.arange(table.shape[0])

        def lookup(offset):
            return table[rows, jnp.clip(idx+offset, 0, table.shape[1]-1)]

        slope = .5*(lookup(1)-lookup(-1))
        dx = jnp.zeros_like(x).at[:, self.calibration].set(jnp.sum(slope*(-2.*u/a), axis=-1))
        dc = jnp.zeros_like(c).at[:, 1, self.multipoles].set(slope*r)
        return dx, dc

    def curvature(self, x, c, jac, dx):
        """A fixed positive approximation to the precision in standardized coordinates.

        Evaluate only at the predeclared seeds, before drawing any momentum.
        The second difference spans four bins on each side to avoid amplifying
        rounding in the table. This matrix only rescales proposals.
        """
        x, c, jac, dx = map(np.asarray, (x, c, jac, dx))
        a = x[:, self.calibration, None]
        r = self.factor/(a*a)
        u = c[:, 1, self.multipoles]*r
        i = np.floor(u).astype(int)
        if np.any((i < 4) | (i+4 >= self.table.shape[1])):
            raise ValueError("Seed too close to the edge of the SimAll table")
        rows = np.arange(len(self.factor))
        tab = self.table
        precision = np.maximum((2.*tab[rows, i]-tab[rows, i+4]-tab[rows, i-4])/16., 0.)
        direction = np.zeros((*x.shape, len(rows)))
        direction[:, :6] = jac[:, :, 1, self.multipoles].transpose(1, 0, 2)*r[:, None]
        direction[:, self.calibration] = -2.*u/a
        direction *= dx[:, :, None]
        return np.einsum("bik,bk,bjk->ij", direction, precision, direction)/len(x)
