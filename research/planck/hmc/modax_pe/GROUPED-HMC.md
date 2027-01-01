# Grouped HMC with fresh physical Jacobians

[Direct integrator](direct_hmc.py) · [Thermal queue](DRIFT-QUEUE.md) ·
[Five source columns](LIVE-SOURCES.md) · [Reduction](grouped_hmc.py)

## Unit of work

The position is a 27-parameter vector for the same three Planck 2018
likelihoods and priors as in the [eight-chain comparison](BAND-HMC.md).
At each of three BlackJAX velocity Verlet drifts, each trajectory
recomputes its lensed sky and all six physical spectral columns.
The smooth score derivative and the local SimAll secant supply the
force. The original SimAll lookup enters the acceptance test. No
lensing reconstruction likelihood or fixed response bank is used.

One round advances 32 chains. Four groups of eight at three drifts
mean 12 joint launches and 96 physical evaluations. The initial
gradient is retained. The final sky also serves as the acceptance
endpoint. Each block contains eight rounds and each run uses 32
blocks. The 64 discarded rounds leave 6,144 retained positions.
There are 8,192 proposals and 24,576 joint evaluations inside the
timed sampling blocks. These are workload counts. Measured times
and effective sample sizes must come from completed trajectories.

## Reproduction

Use the [input kit and isolated environments](RUN.md). Use three
separate work directories. The matched controller and the optional
binary clock have different discretization errors. The first comparison
includes both a thermal change and a schedule change. To isolate the
queue, inspect the same-input replays of the first and last blocks.
To isolate source formation, compare the second and third commands.

~~~bash
RUN=research/planck/hmc/modax_pe/planck2018.sh
bash "$RUN" live164 "$INPUTS" "$CONTROL" --install --chains 32 --blocks 32 \
    --passive-tau measure
bash "$RUN" live164 "$INPUTS" "$QUEUED" --install --chains 32 --blocks 32 \
    --passive-tau apply --thermal-rodas binary --drift-queue measure
bash "$RUN" live164 "$INPUTS" "$SOURCES" --install --chains 32 --blocks 32 \
    --passive-tau apply --thermal-rodas binary --drift-queue measure \
    --response-optics sources
~~~

After checking all saved spectra with the separate CPU environment and
running the [chain analysis](stream_analysis.py), use the extracted
archives as inputs. The reduction checks for the same starting population,
prior scales, perturbation binaries, foreground configuration and seed.
It keeps the within-chain pairing when calculating uncertainties for
parameter differences. It reports the metric hash separately because
the metric is computed from the physical derivatives of each run.

~~~bash
python -m modax_pe.grouped_hmc report.json "$BASE_ARCHIVE" "$QUEUE_ARCHIVE" "$SOURCE_ARCHIVE"
~~~

## One fresh derivative per proposal

The optional [Gaussian rotation](LIVE-ROTATION.md) uses one new
physical Jacobian at the proposed endpoint. The 32-chain comparison
keeps the same grouped source path, hydrogen controller, initial rows,
foreground pool and random seed. It moves nine active coordinates and
freezes a fitted frame after 48 discarded rounds. The three-drift arm
moves all 27 coordinates before the foreground step. This comparison
measures the combined change in integrator and active coordinates.
The queue between Verlet drifts is disabled in this one-step arm.

~~~bash
bash "$RUN" live164 "$INPUTS" "$ROTATION" --install --chains 32 --blocks 32 \
    --passive-tau apply --thermal-rodas binary --response-optics sources \
    --live-rotation --warm-frame 48
~~~

The driver runs the independent Gaussian proposal-density check after
sampling. The grouped reduction verifies the saved audit against the
run signature and path count. For a controller workspace without a
saved audit it performs the same check from the blocks on CPU.

The matched reduction expects 2,144 saved skies for CPU rescoring in
the rotation arm and 4,256 in each three-drift arm. Inspect the
acceptance, reverse log ratio and minimum ESS per program second before
choosing a production default. Neither the lower count nor a successful
CPU-only preparation establishes GPU performance.
