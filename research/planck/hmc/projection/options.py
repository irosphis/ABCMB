"""Explicit, opt-in projection choices. Native FP64 remains the baseline."""

from dataclasses import asdict, dataclass

from .support import BANDS

PAIRED = ("paired64", "packed64", "inverse64", "ordered64", "crossing64", "medium64", "short64", "spin64")
RECIPROCAL = PAIRED[2:]
BATCHED_ANGLES = {"grouped": "exp", "offset": "offset"}
COMPACT_ANGLES = ("sweep", "combined", *BATCHED_ANGLES)
ANGLE_MAPS = ("factored", "separate", "fused", *COMPACT_ANGLES)
LOCAL = ("float64", "float32", *PAIRED)


@dataclass(frozen=True)
class Projection:
    radial: str | None = None
    fraction: float | None = None
    angular: str = "float64"
    support: str = "full"

    def __post_init__(self):
        if self.support != "full" and self.support not in BANDS:
            raise ValueError("Unknown radial support")
        if self.radial not in (None, *LOCAL) or self.angular not in ("float64", "float32"):
            raise ValueError("Unknown projection precision or radial method")
        if self.fraction is None and self.angular != "float64":
            raise ValueError("Single precision requires the angular correction")
        if self.fraction is not None and not 0. < self.fraction <= 1.:
            raise ValueError("The angular fraction must be in (0, 1]")

    def options(self):
        opts = asdict(self)
        if self.support == "full":
            del opts["support"]
        return opts

    @staticmethod
    def arguments(parser):
        parser.add_argument("--local-radial", choices=LOCAL,
                            help="Evaluate the high-x tail with a local ODE or paired FP64 Debye tables in either layout")
        parser.add_argument("--radial-support", choices=("full", *BANDS), default="full",
                            help="Optional high-k band and smooth late-time source cutoff")
        parser.add_argument("--angle-fraction", type=float,
                            help="Project the lensing correction through this fraction of pi")
        parser.add_argument("--angle-precision", choices=("float64", "float32"), default="float64",
                            help="Storage and summation precision for the lensing correction")

    @classmethod
    def parse(cls, args, parser):
        try:
            return cls(args.local_radial, args.angle_fraction, args.angle_precision, args.radial_support)
        except ValueError as e:
            parser.error(str(e))
