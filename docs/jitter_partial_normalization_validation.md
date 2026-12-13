# Partial movement normalization and direction-of-change validation

The goal is a movement-relative, ground-truth-independent measure of
temporal instability for comparisons on the same videos. No optical
flow, inference, training, or changes to the production metric.

## Run

~~~bash
python -m unittest discover -s tests -p test_jitter_partial_normalization.py -v
python Bird_HKE/tools/run_jitter_partial_normalization.py --allow-pending --check-only
python -u Bird_HKE/tools/run_jitter_partial_normalization.py --allow-pending
~~~

`--full-only` skips real snippets but retains all 180 synthetic conditions
and every full registered FD trajectory and historical annotation.
Default seed 2030, 50 synthetic, 30 full-video and 12 snippet repetitions,
8 direction-test repetitions per synthetic/full-video baseline. All
14 doses from 0 to 8 px and eight previously specified noise families
(subject to applicability) remain unchanged. Baseline validity is
fixed across doses. The full cohort loader verifies frozen predictions,
detector boxes and reference hashes, with absent pending runs permitted
only under the explicit flag.

## Candidate formulas

23 candidates: six previous comparators, fifteen combinations of
movement estimates and exponents, and two spatial-floor variants.
A = norm(p[t+1]-2p[t]+p[t-1]).
J = A / [epsilon * (1+S/epsilon)^gamma].
Epsilon = 1 px, gamma in {.25,.5,.75,1}.

- chord: norm(p[t+1]-p[t-1])/2.
- context: (norm(p[t-1]-p[t-3])+norm(p[t+3]-p[t+1]))/4.
- reg3: mean norms of two OLS slopes, offsets [-4,-3,-2] and [2,3,4].
- reg5: mean norms of two OLS slopes, offsets [-6,-5,-4,-3,-2] and [2,3,4,5,6].

The chord gamma=1 is original NJ. Raw acceleration and fixed-scale
acceleration are controls, not movement-normalized replacements.
The two half-power scale variants have epsilon=.01 L, where L is
the common median detector box maximum side. The regression estimates
exclude all three numerator positions, but disjoint observations are
not necessarily statistically independent under correlated noise.
Common support is 13 consecutive valid positions, not necessarily
the future production metric's native support. Coverage relative to
3/7/9-frame support is recorded.

If A and S both grow linearly at high noise amplitude sigma,
gamma<1 yields asymptotic growth proportional to sigma^(1-gamma)
rather than saturation. This is not a finite-dose monotonicity theorem.

## Why velocity context matters

For the same observed second-difference magnitude, the intended
interpretation is that the fluctuation is relatively more suspicious
at low surrounding genuine velocity than at high velocity. This is
a motion-relative weighting rationale, not a calibrated probability
of error. True sudden acceleration at low speed and noisy estimates
of high speed are counterexamples to an unconditional rule.

For a sampled equal-speed turn through angle theta:
A=2 v sin(theta/2), chord=v cos(theta/2). At 180 degrees chord
vanishes, whereas the separate incoming and outgoing velocity estimates
recover v for piecewise uniform movement. Full side normalization
gives 2 v sin(theta/2)/(v+epsilon). At speeds large relative to
epsilon, it approaches a function of angle alone. Partial
normalization trades some of this motion scaling for improved noise
sensitivity. Do not select solely on monotonicity.

Additional controlled acceleration-context tables evaluate:
- fixed absolute central spike at velocities 0/.25/1/4/16/32 px/frame;
- equal spike-to-velocity ratios at positive speeds;
- genuine turns of 0/15/45/90/135/180 degrees at several speeds;
- matched genuine absolute accelerations .5/2/8 px, where feasible;
- the same clean turn with a central spike of .25/1/4/8 px, over a
  uniform grid of 32 error directions. Report centre and sequence
  responses, including cancellation and reinforcement of true motion.

These controls are illustrative synthetic paths, not measured avian
kinematics. A true rapid turn and a prediction fluctuation can have
identical sampled trajectories. No coordinate-only rule eliminates
that ambiguity.

## Direction and invariance tests

Add/remove the same jitter pattern (.5 -> 2 or 2 -> .5 px RMS):
desired increase/decrease. These are inverse comparisons, not
independent evidence. Remove jitter while adding a constant 8 px
per-axis bias: desired decrease despite increasing positional RMSE.
Constant offsets, on clean and noisy baselines: exact invariance.
Increase error frequency at exactly equal RMS (circular error
patterns .025/.05/.1/.2/.3/.4/.5 cycles/frame): desired increase,
not an unconditional per-realization theorem on nonlinear motion.
Add a second isolated spike at the same amplitude on disjoint
support, where available: desired increase. Affine drift,
equal-RMS new realizations and attenuation of observed motion are
diagnostics, not demanded invariances. Accuracy and motion fidelity
are distinct from jitter.

Known injected error RMS and second-difference roughness are recorded.
For real trajectories these describe only the artificial perturbation,
not the total prediction error against unknown true motion. Direction
tolerance is numerical (1e-10 times max(1,abs(before),abs(after))).

Movement trade-off: same noise at different uniform true velocities,
using transverse alternating flicker, IID and AR1 noise, amplitudes
.25/1/4/8 px. For exact transverse alternating noise and the 1 px
floor, the score ratio relative to stationary motion is
(1+v)^(-gamma). Raw acceleration's ratio is one. No arbitrary
combined ranking or minimum attenuation threshold is imposed.

## Outputs and interpretation

Reuse dose-response statistics: strict complete sweeps, adjacent
rankings, ties, downward variation, empirical mean curves, slope
ratios, and within-trajectory AUC. Real full-video and snippet
results remain separate, with equal-video weighting and descriptive
source-video bootstrap intervals. New seed and 13-frame support
mean that all legacy baselines must be compared on the new support,
not to the previous seven-frame results.

- denominator_response.csv.gz: observed movement and acceleration
  response at each dose.
- local_failure_decomposition.csv.gz: score decreases split into
  decreasing, increasing and unchanged acceleration. Decreases
  despite increasing numerator identify normalization-induced
  failures; decreases with decreasing numerator may also involve
  denominator changes.
- direction_trials.csv.gz, direction_summary.csv: expected vs observed
  direction with injected RMS and roughness.
- movement_tradeoff.csv: response to identical noise at different
  genuine velocities.
- acceleration_context.csv, turn_noise_response.csv: matched
  acceleration/velocity controls and spike response on genuine turns.
- support_coverage.csv: valid 3/7/9/13-frame support.
- macro_summary.csv, video_paired_differences.csv,
  synthetic_motion_summary.csv, condition_summary.csv.gz,
  dose_curves.csv.gz, adjacent_steps.csv.gz, acquisition.csv.gz:
  main dose-response and acquisition results.
- real_model_scores.csv, real_model_equal_video_means.csv: actual
  model results, never a metric selection criterion.
- figures/ and manifest.json: plots and reproducibility receipts.

A metric is not successful simply because its exponent approaches
zero. Retain the scientifically motivated motion dependence and
assess it alongside noise response. No calibration of a probability
of error is claimed. Historical model-assisted reference data and
the five-video source cohort limit generalization. Candidate selection
remains exploratory; independent confirmation is desirable.
