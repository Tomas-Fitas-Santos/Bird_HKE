# Normalized jitter: paired dose-response validation

This experiment tests the intended use of NJ: comparison of prediction
instability on the **same underlying video/trajectory**, not an absolute
smoothness threshold across different biological movements.

No optical flow, pose inference, retraining, image-motion algorithms or
changes to the production metric. Previously completed validation results
remain intact. The saved raw coordinates are read-only.

~~~bash
python -m unittest discover -s tests -p test_jitter_dose_response.py -v
python Bird_HKE/tools/run_jitter_dose_response.py --allow-pending --check-only
python -u Bird_HKE/tools/run_jitter_dose_response.py --allow-pending
~~~

`--mode synthetic` and `--mode real` run either component. The
default full experiment uses 100 synthetic repetitions, 30 full-video
repetitions and 20 short-window repetitions, independent noise draws
with seed 2029, and batches of 12 replicates to bound memory. Reduce
`--batch-reps` if RAM is limited, without reducing the requested number
of repetitions. `--save-trials` additionally retains all trial-level
score vectors; the default keeps the complete condition-level curves,
dispersion, adjacent-step and failure summaries, with reproducible
seeds and source hashes. The output is a new timestamped folder under
`Bird_HKE/videos_experiments/jitter_dose_response/`. No output is
permitted inside the frozen evaluation batch.

## Candidate definitions

Use a_t = p[t+1] - 2 p[t] + p[t-1]. Define

- A = norm(a_t).
- D = norm(p[t+1] - p[t-1])/2 (original chord).
- S = (norm(p[t-1] - p[t-3]) + norm(p[t+3] - p[t+1]))/4.
- C(a,b) = (norm(a)+norm(b)-norm(a+b))/2.
- C- = C(a[t-1],a_t), C+ = C(a_t,a[t+1]).
- W = (norm(a[t-1])+A+norm(a[t+1])-norm(a[t-1]+a_t+a[t+1]))/3.
- P = min(A,C-+C+).
- B = min(A,2 min(C-,C+)).
- K = sqrt((norm(a_t-a[t-1])^2 + norm(a[t+1]-a_t)^2)/2).
- R = norm(a[t+1]-2*a_t+a[t-1])/6.
- L = median maximum side of frozen detector boxes, common across
  all model runs of a video. Not assumed to be anatomical head diameter.

Epsilon = 1 px, alpha = 0.01. All candidates use exactly the same seven
consecutive valid positions and centre support, including the legacy
metrics. Predicted coordinates determine the candidate numerators;
L is shared frozen detection evidence, not GT and not recomputed after
perturbing predictions. NaN denotes no valid support.

| Candidate | Local cost | Aggregation |
|---|---|---|
| raw_acceleration | A times FPS squared | Mean |
| nj | A/(D+epsilon) | Mean |
| nj_path | Previous path-normalized acceleration | Mean |
| nj_jerk | Previous symmetrically averaged third-difference magnitude divided by local path+epsilon | Mean |
| nj_residual | Previous five-frame R/(outer step mean+epsilon) | Mean |
| nj_residual_scale | R/(outer step mean+alpha L) | Mean |
| nj_context | A/(S+epsilon) | Mean |
| nj_cancellation | W/(D+epsilon) | Mean |
| nj_paired | P/(D+epsilon) | Mean |
| nj_balanced | B/(D+epsilon) | Mean |
| nj_balanced_context | B/(S+epsilon) | Mean |
| nj_balanced_scale | B/(D+alpha L) | Mean |
| nj_mean_scale | A/L | Mean |
| nj_mean_context_scale | A/(S+alpha L) | Mean |
| nj_rms | A/(D+epsilon) | RMS |
| nj_rms_context | A/(S+epsilon) | RMS |
| nj_rms_scale | A/L | RMS |
| nj_rms_context_scale | A/(S+alpha L) | RMS |
| nj_rms_balanced | B/(D+epsilon) | RMS |
| nj_rms_balanced_context | B/(S+epsilon) | RMS |
| nj_rms_jerk_scale | K/L | RMS |
| nj_rms_residual_scale | R/L | RMS |
| nj_energy_scale | A/L | Mean square |
| nj_energy_jerk_scale | K/L | Mean square |
| nj_energy_residual_scale | R/L | Mean square |

For a fixed positive normalization scale L and fixed support, each
linear finite-difference energy obeys

E(g+sigma e) = E(g) + 2 sigma K(g,e) + sigma^2 E(e).

Here K(g,e) denotes an inner product, not the jerk magnitude above.
For conditional zero-mean additive noise, the expected interaction
term vanishes. Expected energy is nondecreasing and strictly
increasing if the difference energy of the noise is positive.
This does not prove per-realization monotonicity or the same expectation
theorem for mean RMS, cancellation or prediction-dependent denominators.
RMS and its squared energy have identical within-trial ordering,
but means across independent repetitions need not have identical
monotonicity. The exact antithetic (+e,-e) identity is checked
separately, at sigma=1, not used to artificially improve the primary
independently sampled results.

## Dose-response protocol

For each fixed baseline g and independently drawn temporal pattern e,
evaluate p(sigma)=g+sigma e at all 14 amplitudes:

0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8 px.

The unit pattern is not redrawn at different amplitudes. Baseline
validity determines the mask at every dose, including positions that
would be out of image after an artificial perturbation. No clipping
or dose-dependent deletion. Actual Euclidean displacement RMS is
reported through the mean unit RMS (and individual values if
`--save-trials` is set), with actual RMS = sigma times unit RMS.
Nominal sigma is per-coordinate SD for IID/AR1/shared Gaussian noise;
amplitude or envelope parameter for the other patterns. Do not equate
nominal sigma across distinct noise distributions.

### Underlying movements

180 synthetic conditions:
37 previous single-landmark motion-speed conditions; 128 new bird-like
conditions (single/consecutive saccades, repeated pecks, head bobbing,
erratic tracking, stopping and rapid turns; two speeds, event durations
25/75/150/300 ms, two camera phases, two erratic-tracking seeds);
15 projected nonplanar four-landmark head configurations. All at 30 FPS
for the principal experiment. These are illustrative movement models,
not measurements of avian kinematics. Short genuine events can be
undersampled or indistinguishable from localization jitter.

Noise types: IID Gaussian, AR(1) with coefficient 0.9, alternating
flicker, isolated spikes, short noise bursts, heteroscedastic noise,
motion-dependent Gaussian noise, and shared landmark translation
(four-landmark trajectories only). All zero-mean conditional on baseline.

Real full-video and 32-frame non-overlapping windows: raw historical
annotations and raw predictions of **every registered FD architecture**.
All eight error types on full sequences; IID, AR1, bursts and shared
translation in snippets. No assumption that these baseline trajectories
have zero existing errors. The purpose is to detect additional
instability on already imperfect trajectories. Prediction snippet
selection does not depend on annotation visibility. Full-video and
short-window results are reported separately.

Separate acquisition experiment: identical continuous 5 Hz perturbation,
six motion types, 15/25/30/60/120 FPS, and .25/.5/1/2/4 uniform spatial
scales. Detector scale changes with spatial scaling. Same noise
amplitudes expressed in original coordinate units.

## Primary outcomes

For each fixed underlying trajectory and noise type, report:

- Empirical mean score at all doses, empirical SD and 2.5/97.5
  percentiles across independent realizations, and paired change.
- Whether the empirical mean dose curve is nondecreasing and strictly
  increasing; the number of decreasing steps.
- Fraction of complete individual sweeps that are nondecreasing or
  strictly increasing; adjacent dose increases, decreases and ties.
- Downward variation: sum of negative step magnitudes divided by total
  absolute step variation. Flat responses have zero downward variation
  but zero strict monotonicity.
- Mean relative worst single-step drop, Spearman correlation with dose,
  and proportion of trials with positive final response.
- High/low response slope ratio (4--8 px versus 0--1 px) to expose
  saturation or loss of sensitivity. Undefined if the initial slope
  is not positive; compare ratios and within-metric slopes, not raw
  magnitudes across unlike units.
- Local score decrease fractions for key formulations, separate from
  sequence-level failures.

Within-trajectory AUROC versus the zero dose and adjacent-dose AUROC
are secondary. Do not pool unrelated clean trajectories or choose
a metric based on model rankings. Empirical mean monotonicity is not
a proof of monotonicity in the underlying expectation; sample mean
dips at low amplitudes may reflect finite sampling. No claim that
constant offset, temporal delay, or arbitrary localization error must
increase jitter. A true brief movement and an identically sampled
prediction fluctuation are fundamentally indistinguishable from
coordinates alone.

Summaries average synthetic conditions equally. For real snippets
average within model/video, then within video, then across source
videos. Full-video results are separate. Report paired improvements
over original NJ with descriptive 95% source-video bootstrap
intervals (2000 draws, few independent videos). The same historical
five-video cohort remains exploratory, not independent confirmation.

Actual model scores: all registered OS/CS/FD models, common prediction
support within each scenario/video, optional common reference mask,
native availability, per-keypoint means and equal-video-weight
summaries. No architecture chosen by its score. Native support differs
between models, so use common prediction support for fair primary
comparisons.

## Outputs

Manifest includes candidate definitions, software versions, seed,
cohort, source SHA-256 hashes and result file hashes. Main files:

- condition_summary.csv.gz: primary metrics per underlying condition.
- dose_curves.csv.gz: all fourteen levels, means, dispersion and paired changes.
- adjacent_steps.csv.gz: ranking and direction at every adjacent dose.
- local_decreases.csv.gz: fraction of local observations decreasing.
- energy_identity.csv.gz: numerical check of fixed-scale energy theorem.
- macro_summary.csv: equal-condition or equal-video primary outcomes.
- synthetic_motion_summary.csv: motion-specific success and worst cases.
- video_paired_differences.csv: paired macro-video improvement over NJ.
- acquisition.csv.gz: scale and FPS sensitivity.
- real_model_scores.csv, real_model_equal_video_means.csv: actual model results.
- figures/: dose curves and monotonicity comparisons.

Do not adopt a new definition until the complete same-trajectory
evidence supports it. Different genuine motion types need not share a
common clean baseline; temporal jitter should remain distinct from
overall accuracy and motion fidelity.
