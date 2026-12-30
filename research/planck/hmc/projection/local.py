"""Half-integer initial values for local integration of the radial Bessel equation."""

import numpy as np

from .options import PAIRED

KNOTS = 2*8192+1


def debye(ell, x, *, pi=np.pi):
    """Use the same oscillatory expansion as the native FP64 kernel."""
    nu = ell+.5
    s = np.sqrt(x*x-nu**2)
    c = nu/s
    q = c*c
    phase = s-nu*(pi/2.)+nu*np.arcsin(nu/x)-pi/4.
    even = 1.-q*(81.+q*(462.+385.*q))/1152./nu**2
    odd = (c*(3.+5.*q)/24./nu
           -c*q*(30375.+q*(369603.+q*(765765.+425425.*q)))/414720./nu**3)
    return (np.cos(phase)*even+np.sin(phase)*odd)/np.sqrt(x*s)


def initial_values(specs, precision):
    """Compute (u, u') for u=x*j_l(x) once. All node positions are exact."""
    from .panels import PANELS

    if precision in PANELS:
        from .debye_pair import coefficients

        panel = PANELS[precision]
        return panel.encode(coefficients(specs, panel.grid))
    if precision in PAIRED:
        from .debye_pair import coefficients, layout, pack

        grid = layout(precision)
        values = coefficients(specs, grid)
        return values if precision == "paired64" else pack(values, grid)
    if precision not in ("float32", "float64"):
        raise ValueError("Use float32 or float64 for the local radial solution")
    ell = np.asarray(specs, dtype=np.float64)[:, :1]
    high = np.max(np.asarray(specs)[:, 3::2], axis=1, keepdims=True)
    if np.any(high < ell+2.):
        raise ValueError("The oscillating region is too close to the turning point")
    # Entries below the first usable knot are never queried. Evaluate a
    # safe argument there to keep both Debye evaluations in their domain.
    x = np.maximum(ell+1.75, .5*np.arange(KNOTS))
    j = debye(ell, x)
    return np.stack((x*j, (ell+1.)*j-x*debye(ell+1., x)), axis=-1).astype(precision)
