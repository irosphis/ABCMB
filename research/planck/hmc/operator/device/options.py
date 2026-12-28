"""Optional physical time stepping choices. Defaults reproduce the first CUDA driver."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Evolution:
    method: str = "kvaerno5"
    align_events: bool = False
    descending: bool = False
    register_factors: bool = False
    pcr_precision: str = "fp64"
    phase_limit: bool = False
    refinement: int = 0

    def options(self):
        options = asdict(self)
        if not self.phase_limit:
            del options["phase_limit"]
        if not self.refinement:
            del options["refinement"]
        return options

    @classmethod
    def parse(cls, args, parser):
        setting = cls(args.ode_method, args.align_events, args.descending,
                      args.register_factors or args.pcr_precision != "fp64", args.pcr_precision,
                      args.phase_limit, args.ode_refinement)
        if setting != cls() and not getattr(args, "cuda_evolution", True):
            parser.error("These integration options require --cuda-evolution")
        if setting.method == "rodas5p" and not getattr(args, "warp_evolution", True):
            parser.error("Rodas5P requires --warp-evolution")
        if setting.refinement and setting.phase_limit:
            parser.error("A uniform refinement requires the ordinary early step ceiling")
        if setting.phase_limit and not (setting.align_events and setting.method == "rodas5p"):
            parser.error("The early phase limiter requires --ode-method rodas5p --align-events")
        if setting.register_factors and not getattr(args, "warp_evolution", True):
            parser.error("Local factors require --warp-evolution")
        return setting

    @staticmethod
    def arguments(parser):
        parser.add_argument("--ode-method", choices=("kvaerno5", "rodas5p"), default="kvaerno5",
                            help="CUDA scalar integration tableau")
        parser.add_argument("--align-events", action="store_true",
                            help="End steps at UFA, massive fluid and RSA transitions")
        parser.add_argument("--ode-refinement", type=int, choices=(0, 1, 2), default=0,
                            help="Halve the step ceiling and divide both tolerances by five per level")
        parser.add_argument("--phase-limit", action="store_true",
                            help="Relax only the early step ceiling according to conformal phase")
        parser.add_argument("--pcr-precision", choices=("fp64", "mixed", "fp32"), default="fp64",
                            help="Precision of the warp tridiagonal factorization and substitutions")
        parser.add_argument("--register-factors", action="store_true",
                            help="Keep per-row PCR factors and low-rank corrections in lane-local storage")
        parser.add_argument("--descending", action="store_true",
                            help="Schedule expensive high-k modes first")
