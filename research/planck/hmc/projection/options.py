"""Explicit, opt-in projection choices. Native FP64 remains the baseline."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Projection:
    radial: str | None = None
    fraction: float | None = None
    angular: str = "float64"

    def __post_init__(self):
        if self.radial not in (None, "float64", "float32") or self.angular not in ("float64", "float32"):
            raise ValueError("Use float64 or float32 for each selected operator")
        if self.fraction is None and self.angular != "float64":
            raise ValueError("Single precision requires the angular correction")
        if self.fraction is not None and not 0. < self.fraction <= 1.:
            raise ValueError("The angular fraction must be in (0, 1]")

    def options(self):
        return asdict(self)

    @staticmethod
    def arguments(parser):
        parser.add_argument("--local-radial", choices=("float64", "float32"),
                            help="Integrate the oscillatory Bessel tail from nearby half-integers")
        parser.add_argument("--angle-fraction", type=float,
                            help="Project the lensing correction through this fraction of pi")
        parser.add_argument("--angle-precision", choices=("float64", "float32"), default="float64",
                            help="Storage and summation precision for the lensing correction")

    @classmethod
    def parse(cls, args, parser):
        try:
            return cls(args.local_radial, args.angle_fraction, args.angle_precision)
        except ValueError as e:
            parser.error(str(e))
