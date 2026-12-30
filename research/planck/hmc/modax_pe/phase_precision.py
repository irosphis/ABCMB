"""Choose a compiled value kernel at a physical event, keeping the carry in FP64."""

from dataclasses import dataclass
from functools import partial
from itertools import product

PHASES = ("early", 2, 3)
CONFIGS = tuple("".join(mask) for mask in product("ds", repeat=len(PHASES)))


def policy(code):
    if code not in CONFIGS:
        raise ValueError("Expected a d/s letter at every regime")
    return dict(zip(("pre_fluid", "fluid", "streaming"), code, strict=True))


@dataclass(frozen=True)
class PhasePrecision:
    """One letter per reduced system. Both pre-fluid intervals share the first letter."""

    double: object
    code: str

    def __post_init__(self):
        if self.code not in CONFIGS or not (
            callable(self.double) or (self.double is None and self.code == "sss")
        ):
            raise ValueError("Choose a d/s policy with a bound launch for every FP64 regime")

    def record(self):
        return policy(self.code)


def bind(segment, launch):
    if not isinstance(launch, PhasePrecision):
        return segment if launch is None else partial(segment, value_ffi=launch)

    def dispatch(tab, initial, *args, phase, **opts):
        # The phase is a static specialization of the existing scan.
        # The single-precision reader and the isolated double images bind
        # different CUDA functions. No precision change happens at run time.
        if (
            initial.shape[0] != 1
            or phase not in PHASES
            or opts.get("lu") != "fp64"
            or opts.get("split_quotients")
            or opts.get("constants") is None
            or opts.get("tighten") != 1.0
        ):
            raise ValueError("Expected the compact nominal value-only system")
        if launch.code[PHASES.index(phase)] == "d":
            opts["value_ffi"] = launch.double
        else:
            import modax

            if modax.precision != "single":
                raise ValueError("Single phases need a single-precision modax parent")
            opts.update(lu="fp32", split_quotients=True)
        return segment(tab, initial, *args, phase=phase, **opts)

    return dispatch


def balanced_order(group):
    """Eight cyclic rows of a balanced Latin square. Each arm visits every launch rank."""
    if not isinstance(group, int) or group < 0:
        raise ValueError("Expected a nonnegative integral group")
    return tuple(CONFIGS[(i + group) % 8] for i in (0, 1, 7, 2, 6, 3, 5, 4))
