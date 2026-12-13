# Normalized Jitter: factorial acceleration/jerk numerator validation

This experiment tests whether jerk, or a mixture of acceleration and
jerk, improves the original NJ under exactly the same movement-relative
normalization. It is an exploratory continuation, not a change to the
production metric or an architecture ranking exercise.

## Run

~~~bash
python -m unittest discover -s tests -p test_jitter_jerk_factorial.py -v
python Bird_HKE/tools/run_jitter_jerk_factorial.py --allow-pending --check-only
python -u Bird_HKE/tools/run_jitter_jerk_factorial.py --allow-pending
~~~

Append `--full-only` for the deadline-focused experiment: all synthetic
conditions and full real videos, omitting only 32-frame real snippets.
New seed 2031; 50 synthetic noise repetitions, 30 per full real video,
12 per snippet, 8 directional-test repetitions, 2000 source-video
bootstrap resamples. Identical noise patterns across candidates and
all 14 doses; all eight previous noise families where applicable.
Isolated spikes are now placed on valid 15-frame centres.

## Definitions

Let a_t = p[t+1] - 2 p[t] + p[t-1]. Define

- A_t = norm(a_t).
- K_t = (norm(a_t-a[t-1]) + norm(a[t+1]-a_t))/4.
- H_t = (A_t+K_t)/2.

K is a symmetric, scaled third-difference magnitude in pixel/frame
sampling units, not a physical jerk in px/s^3. For ideal alternating
flicker with amplitude d, A=K=4d. For circular sinusoidal errors
of amplitude d and frequency f cycles/frame, A=4d sin^2(pi f) and
K=4d |sin^3(pi f)|. Thus K preferentially suppresses lower frequencies
relative to A. This does not establish that all high-frequency
movement is localization jitter. Genuine saccades, pecks and turns
can exhibit high jerk. The factor 1/4 and the equal mixture are
fixed exploratory choices, not tuned to the model ranking.

For each numerator N in {A,K,H}, evaluate
J = N / [epsilon * (1+S/epsilon)^gamma],
epsilon=1 px, gamma in {.5,.75,1}.

S = (norm(v_minus)+norm(v_plus))/2, with separate least-squares
velocity estimates on:

- Reg4: offsets [-6,-5,-4,-3] and [3,4,5,6];
- Reg5: offsets [-7,-6,-5,-4,-3] and [3,4,5,6,7].

Both omit the entire central five-position numerator neighbourhood,
even when N=A only needs three positions. This makes the numerator
comparison exactly matched. Disjoint frame sets are not necessarily
statistically independent under temporally correlated noise.
Reg4's even-length slopes need not eliminate alternating noise,
whereas symmetric Reg5 slopes do for ideal alternating noise.

There are 18 factorial candidates (3 x 2 x 3), and 11 controls:
raw acceleration, original NJ, fixed-scale acceleration, previous
NJ-jerk, NJ-residual, NJ-balanced, previous acceleration-based Reg5
with three exponents, fixed-scale K, and fixed-scale H.
The previous Reg5 starts its regression at offsets +/-2;
the new Reg5 starts at +/-3. Keep these separate in tables.
Fixed-scale controls are not velocity-normalized alternatives.

## Matched evaluation

Use 15 consecutive valid positions for every comparison, including
the older controls. Native 13-frame support is sufficient for Reg4;
coverage at 3/7/9/13/15 frames is recorded separately. At 25 FPS
the 15-frame support spans 560 ms, which can include multiple
genuine avian movement events. Long support may therefore
misrepresent rapidly changing velocities.

Reuse all 180 synthetic conditions, including 25--300 ms bird-like
movements, and every available raw FD model-video trajectory and
historical annotation. Test full-video and snippet dose response
separately. Score actual OS/CS/FD predictions on matched per-video,
per-scenario support; never choose the candidate by which model wins.

Primary analyses:
- strictly increasing complete noise-amplitude sweeps;
- adjacent increments, ties, downward variation and saturation;
- denominator changes and local failures classified by the actual
  numerator (A, K or H), not acceleration alone;
- paired jerk-minus-acceleration, mixture-minus-acceleration and
  mixture-minus-jerk contrasts for each identical regression and
  exponent, with descriptive source-video bootstrap intervals;
- synthetic motion-specific results, especially genuine oscillations,
  rapid saccades and erratic tracking;
- directional tests: add/remove jitter, increase its frequency at
  equal RMS, offset invariance, removing jitter while adding spatial
  bias, and additional isolated spikes;
- same absolute jitter at different genuine speeds; fixed relative
  jitter, equal-acceleration and equal-turn-angle controls; added
  jitter on genuine directional changes;
- acquisition sensitivity at 15/25/30/60/120 FPS with a common
  continuous 5 Hz injected perturbation, and five spatial scales.

The expected direction of a score change is statistical, not a
guarantee on every realization. Constant offset should not alter
the score; more positional error alone need not mean more jitter.
Do not require all clean motion types to have identical scores.
We seek an improvement in dose response while retaining meaningful
velocity normalization, not merely a rescaled acceleration metric.

## Outputs

The existing partial-normalization result schema is retained,
with per-numerator local failure diagnostics. New table
`factorial_contrasts.csv` reports matched differences and confidence
intervals. `matched_numerator_comparison.pdf/png` shows the direct
factorial comparison across exponent choices. The manifest includes
source and table SHA-256 hashes, missing baselines and skipped
cases. No files inside the frozen evaluation batch are modified.

The real source-video cohort remains small and historical, and
any final selection is exploratory. The numerical results cannot
establish scientific novelty or independent generalization.
