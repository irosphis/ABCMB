"""Map an independent population into thermal pairs, ODE launches and optical pairs."""

from dataclasses import dataclass


# Shared by the standard-library launcher and the two physical drivers.
FIVE_FIELD = ("direct164", "combined164")
EVOLUTION_SIZES = {"weighted200": 200, "weighted164": 164, "direct164": 164, "combined164": 164}
FULL_ANGLES = ("combined", "grouped", "offset")
BATCH_SKIES = ("ordered-offset-batch",)
TABLE_SKIES = tuple("ordered-" + angular for angular in FULL_ANGLES) + BATCH_SKIES
SPLINE_SKIES = (*TABLE_SKIES, *("spin-" + angular for angular in FULL_ANGLES))


@dataclass(frozen=True)
class EndpointPlan:
    """The frozen response bypasses the old coupling of force and acceptance widths.

    This module must also work in the standard-library-only installation driver.
    The selected-save reader stores wave number first, then cosmology.
    """

    chains: int
    rows: int

    def __post_init__(self):
        if self.chains not in (16, 32, 64) or self.rows not in (8, 16, 32):
            raise ValueError("Use 16, 32 or 64 live chains and 8, 16 or 32 rows per launch")
        if self.chains % self.rows or self.batches not in (1, 2, 4):
            raise ValueError("Use one, two or four equal endpoint batches")

    @property
    def batches(self):
        return self.chains // self.rows

    @property
    def groups(self):
        # Preserve the original grouping in checkpoints and host counters.
        return 2 * self.batches

    @classmethod
    def from_groups(cls, chains, groups):
        if groups not in (2, 4, 8) or 2 * chains % groups:
            raise ValueError("A physical endpoint joins two whole chain groups")
        return cls(chains, 2 * chains // groups)

    def validate(self, *, rolling, prefetch, common, evolution=None):
        if prefetch != (self.batches > 1):
            raise ValueError("Prefetch exactly when multiple endpoint batches are present")
        if rolling and self.batches != 2:
            raise ValueError("Rolling execution requires exactly two independent endpoint batches")
        if self.rows == 32 and common and evolution not in FIVE_FIELD:
            raise ValueError(
                "32 rows require the moving FP64 projection or a five-field observer"
            )

    def launch(self, waves, images, *, five=False):
        """Check the actual external modax ABI before recording a mode per warp."""
        count = self.rows * waves
        if (
            self.rows != 32
            or waves < 1
            or (five and waves != 164)
            or len(images) != 3
            or not all(
                i["block"] == 32 and i["grid"] * 32 == count and i["trajectories"] == count
                for i in images
            )
        ):
            raise ValueError("Incompatible interval grid for one warp per mode")
        return dict(
            chains=self.chains,
            batches=self.batches,
            modes=waves,
            trajectories=count,
            rows=self.rows,
            rows_per_background=2,
            rows_per_sky=16 if five else 2,
            groups_per_launch=2,
            modes_per_warp=1,
        )


def rotation_option(parser):
    parser.add_argument(
        "--live-rotation",
        action="store_true",
        help="Use one Gaussian rotation and one fresh ABCMB Jacobian per live HMC proposal",
    )


def frame_option(parser):
    parser.add_argument(
        "--measure-width",
        action="store_true",
        help="Replay 32-row batches as two 16-row calls before starting a five-field sampler",
    )
    parser.add_argument(
        "--warm-frame",
        type=int,
        default=0,
        metavar="ROUNDS",
        help="Freeze a nine-variable HMC covariance after this many discarded rounds",
    )


def check_frame(parser, args):
    live = getattr(args, "live_rotation", False)
    rolling = getattr(args, "pipeline_rounds", None)
    if live and (
        not getattr(args, "live_band", False)
        or getattr(args, "drift_queue", None)
        or rolling
        or getattr(args, "pipeline_blocks", None)
    ):
        parser.error("A live rotation needs live banded gradients and no drift or round queue")
    if not args.warm_frame:
        return
    block = getattr(args, "block", 8)
    if (
        not (live or rolling == "apply")
        or getattr(args, "pipeline_blocks", None)
        or block < 1
        or not 0 < args.warm_frame <= (block * args.blocks) // 4
        or args.warm_frame % block
    ):
        parser.error(
            "A warm frame needs a live rotation or --pipeline-rounds apply, "
            "no block previews and a positive "
            "whole-block prefix within the first quarter of the run"
        )


def spline_option(parser):
    parser.add_argument(
        "--evolution-profile",
        choices=tuple(EVOLUTION_SIZES),
        help="Use direct164 for five fields with ordinary steps or combined164 for the growth cap.",
    )
    parser.add_argument(
        "--projection-profile",
        choices=("compact", "disco"),
        help="Opt into the ABCMB compact lens with the full (compact) or DISCO-like band (disco). Sets the shared-grid projection flags.",
    )
    parser.add_argument(
        "--lens-residual",
        type=float,
        choices=(1.0, 0.125),
        help="Invert only the FP64 lensing correction on the full or tapered eighth angular range",
    )
    parser.add_argument(
        "--time-panels",
        action="store_true",
        help="Apply the experimental fixed 224-column optical time projection",
    )
    parser.add_argument(
        "--fp32-source-products",
        action="store_true",
        help="Use four FP32 high-wave source products on the shared grid with FP32 tables",
    )
    parser.add_argument(
        "--thermal-rodas",
        nargs="?",
        choices=("all", "hydrogen", "binary"),
        const="all",
        help="Use FP64 Rodas5P for combined164 (binary changes the hydrogen clock). "
        "Live164 supports hydrogen and binary",
    )
    parser.add_argument(
        "--thermal-batches",
        action="store_true",
        help="Split endpoint histories into vector batches with parallel HyRex output on CPU",
    )
    parser.add_argument(
        "--thermal-lu",
        action="store_true",
        help="Inline the FP64 scalar and two-state HyRex linear solves on CPU",
    )
    parser.add_argument(
        "--panel-opacity",
        action="store_true",
        help="Use Saha panels and four-node opacity cells with the original expansion clock",
    )
    parser.add_argument(
        "--primary-spline",
        choices=("quintic", "weighted"),
        help="Change only the sparse unlensed power interpolation to quintic Cl or quintic Dl",
    )


def projection_pair(variant, common):
    """Return the moving fallback and the optional common-grid method for a physical trial."""
    if variant in BATCH_SKIES and not common:
        raise ValueError("A population-wide Wigner transform requires --common-grid")
    moving = variant.removesuffix("-batch") if variant in BATCH_SKIES else variant
    return moving, variant.removeprefix("ordered-") if common else None


def check_spline(parser, args):
    evolution = getattr(args, "evolution_profile", None)
    if evolution is not None:
        if (
            evolution not in EVOLUTION_SIZES
            or getattr(args, "phase_precision", None) not in (None, "sss")
            or getattr(args, "projection_profile", None) not in (None, "disco")
            or not getattr(args, "pilot_bank", None)
        ):
            parser.error("Source weighting requires SSS, the banded profile and a verified bank")
        args.projection_profile = "disco"
        args.phase_precision = "sss"
    profile = getattr(args, "projection_profile", None)
    if profile is not None:
        if (
            profile not in ("compact", "disco")
            or getattr(args, "lens_residual", None) is not None
            or getattr(args, "primary_spline", None) not in (None, "quintic")
            or getattr(args, "endpoint_sky", "packed")
            not in ("native", "packed", "ordered-offset-batch")
            or (profile == "disco" and getattr(args, "time_panels", False))
        ):
            parser.error(
                "The profile selects its own angular map, time rule and quintic C-ell interpolation"
            )
        args.endpoint_sky = "ordered-offset-batch"
        args.primary_spline = "quintic"
        args.common_grid = args.single_tables = args.fp32_source_products = True
        args.time_panels = profile == "compact"
    if getattr(args, "lens_residual", None) is not None and not (
        args.lens_residual in (1.0, 0.125)
        and getattr(args, "common_grid", False)
        and getattr(args, "endpoint_sky", None) == "ordered-offset-batch"
    ):
        parser.error(
            "The residual endpoint requires --common-grid --endpoint-sky ordered-offset-batch"
        )
    if getattr(args, "time_panels", False) and not getattr(args, "fp32_source_products", False):
        parser.error("Time panels require --fp32-source-products on the shared grid")
    if getattr(args, "thermal_rodas", False) and not (
        (getattr(args, "thermal_batches", False) and evolution == "combined164")
        or (getattr(args, "live_band", False) and args.thermal_rodas in ("hydrogen", "binary"))
    ):
        parser.error(
            "Rodas5P chemistry needs --thermal-batches and --evolution-profile combined164 or --live-band with a hydrogen or binary clock"
        )
    if getattr(args, "thermal_batches", False) and not (
        getattr(args, "thermal_lu", False) and getattr(args, "panel_opacity", False)
    ):
        parser.error("Batched thermal output requires --panel-opacity and --thermal-lu")
    if getattr(args, "fp32_source_products", False) and not (
        getattr(args, "common_grid", False) and getattr(args, "single_tables", False)
    ):
        parser.error("FP32 source products require --common-grid and --single-tables")
    if getattr(args, "thermal_lu", False) and not getattr(args, "common_grid", False):
        parser.error("The inline thermal solve requires a shared-grid endpoint")
    if getattr(args, "panel_opacity", False) and not getattr(args, "common_grid", False):
        parser.error("The experimental opacity producer is part of the shared-grid endpoint")
    try:
        projection_pair(args.endpoint_sky, getattr(args, "common_grid", False))
    except ValueError as err:
        parser.error(str(err))
    if args.primary_spline and (
        getattr(args, "ode_precision", "double") != "double"
        or (getattr(args, "common_grid", False) and args.endpoint_sky not in TABLE_SKIES)
        or getattr(args, "compare_values", False)
        or args.endpoint_sky not in SPLINE_SKIES
    ):
        parser.error("Use a full combined, grouped or offset projection with FP64 primary spectra")
