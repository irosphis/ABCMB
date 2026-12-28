"""Optional physical time stepping choices. Defaults reproduce the first CUDA driver."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Evolution:
    method: str = "kvaerno5"
    align_events: bool = False
    descending: bool = False
    register_factors: bool = False
    pcr_precision: str = "fp64"

    def options(self):
        return asdict(self)

    @classmethod
    def parse(cls, args, parser):
        setting = cls(args.ode_method, args.align_events, args.descending,
                      args.register_factors or args.pcr_precision != "fp64", args.pcr_precision)
        if setting != cls() and not getattr(args, "cuda_evolution", True):
            parser.error("These integration options require --cuda-evolution")
        if setting.method == "rodas5p" and not getattr(args, "warp_evolution", True):
            parser.error("Rodas5P requires --warp-evolution")
        if setting.register_factors and not getattr(args, "warp_evolution", True):
            parser.error("Local factors require --warp-evolution")
        return setting

    @staticmethod
    def arguments(parser):
        parser.add_argument("--ode-method", choices=("kvaerno5", "rodas5p"), default="kvaerno5",
                            help="CUDA scalar integration tableau")
        parser.add_argument("--align-events", action="store_true",
                            help="End steps at UFA, massive fluid and RSA transitions")
        parser.add_argument("--pcr-precision", choices=("fp64", "mixed", "fp32"), default="fp64",
                            help="Precision of the warp tridiagonal factorization and substitutions")
        parser.add_argument("--register-factors", action="store_true",
                            help="Keep per-row PCR factors and low-rank corrections in lane-local storage")
        parser.add_argument("--descending", action="store_true",
                            help="Schedule expensive high-k modes first")
