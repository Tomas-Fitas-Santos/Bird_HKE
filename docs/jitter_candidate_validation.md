# Ground-truth-independent jitter candidate comparison

This exploratory extension preserves the original normalized-jitter
validation and all archived video results. It does not replace the
production metric. No model inference, retraining or video filtering.

~~~bash
python -m unittest discover -s tests -p test_jitter_candidates.py -v
python -u Bird_HKE/tools/run_jitter_candidates.py --allow-pending
~~~

Use `--mode synthetic` to run controlled tests only. Outputs default to
a new timestamped directory under `Bird_HKE/videos_experiments/jitter_candidates/`.
The runner refuses to overwrite an existing output or write inside the
frozen evaluation batch. Only wholly absent HRFormer/HRVMamba evaluations
may be skipped with `--allow-pending`.

## Candidate definitions

Let a,b,c,d,e be five consecutive predicted keypoint positions, with
u=c-b, v=d-c, path=(norm(u)+norm(v))/2, chord=norm(u+v)/2,
outside=(norm(b-a)+norm(e-d))/2. L is the median maximum side of
the frozen detector boxes across a video (never GT boxes). Epsilon
is one pixel; alpha=0.01. The two adjacent third differences are
averaged in magnitude to centre jerk symmetrically at c. The fourth
difference residual is norm(a-4b+6c-4d+e)/6.

| ID | Cost (lower means smoother) |
| --- | --- |
| raw_acceleration | norm(v-u)*FPS^2 |
| nj | norm(v-u)/(chord+epsilon) |
| nj_path | norm(v-u)/(path+epsilon) |
| nj_jerk | mean of the two third-difference magnitudes / ((path+outside)/2+epsilon) |
| residual_px | fourth difference residual |
| nj_residual | residual/(outside+epsilon) |
| nj_residual_scale | residual/(outside+alpha*L) |
| head_relative_residual | residual/L |
| spectral_raw | affine-detrended high-band RMS (>=0.25 cycles/frame) |
| sparc_cost | negative published SPARC of speed magnitudes |
| sparc_stationary_zero | separate operational extension, assigning zero to an exactly stationary segment |

All local metrics use the same five consecutive valid positions and
average only the same interior centres. Standard SPARC and spectral RMS
are computed on the identical whole input segment. No interpolation over
missing frames. This is shared input support, not an assertion that a
segment metric is temporally local. Legacy three-frame NJ is verified
against the archive but the primary candidate NJ uses five-frame support.

SPARC implements the published frequency-domain definition independently:
nonnegative speed profile, zero-padding factor 2^4 beyond the next power
of two, normalized magnitude spectrum, last threshold crossing at
0.05, 10 Hz maximum cutoff capped at Nyquist, negative spectral arc
length converted to a positive cost. Reference: Balasubramanian et al.,
On the analysis of movement smoothness, JNER (2015),
https://doi.org/10.1186/s12984-015-0090-9.
Authors' example: https://github.com/siva82kb/SPARC/blob/master/scripts/smoothness.py.
Standard SPARC is undefined at zero speed. Report a common-defined
comparison (identical pairs for every metric) separately from the
operational comparison using the explicitly modified stationary-zero
variant. Do not silently substitute the latter for published SPARC.

## Experiments and selection

Defaults: 100 paired noise realizations, seed 2027, original six motion
families and 21 motion-speed conditions, plus 16 conditions from four
additional stress families: piecewise sharp reversal, 150 ms peck,
200 ms rotation, and genuine 5 Hz oscillation. The stress cases check
that local polynomial assumptions do not merely favour overly smooth
synthetic references. The new random seed gives fresh noise draws,
not independent validation on new real birds. Noise includes IID,
AR(1), alternating and isolated spikes (amplitude rather than SD for
spikes). Levels 0, .25, .5, 1, 2, 4 pixels per axis. Synthetic L=100 px
is an explicit reference scale; for spatial rescaling L scales with
the trajectory. Epsilon sensitivity from .1 to 5 px also varies alpha
correspondingly. Frequency, spatial scale/FPS, noisy reference, lag,
attenuation, offset, drift and moving-average distortion are tested.

Raw predictions and reference snapshots are read using the final model
registry and verified archive hashes/scores. Detector boxes must match
exactly across all included model runs for a given video; missing or
inconsistent boxes fail, never substitute a GT scale. Real-derived
perturbations use disjoint 32-frame valid annotation windows and cubic
proxies, separated by reference type, IID/AR(1) noise, 20 realizations.
Real predictions include all valid five-frame centres, common prediction
centres, and common reference centres (visibility required only for
reference-based evaluation). Segment metrics use shared prediction-valid
windows, with a separate common-reference flag. SPARC duration/cutoff
sensitivity uses 16/32/64/128 frames and 5/10/20 Hz maxima. Reference
speed and acceleration strata use the original percentile scheme,
recomputed on reference five-frame centres.

Report pooled descriptive AUROC on the prespecified mixture, paired
score increases/decreases, local failures, noise monotonicity,
cross-motion AUROC (including worst cases and proportion below 0.5),
per-video/model/keypoint scores, reference-motion correlations, and
paired macro-video AUROC differences against original NJ with bootstrap
intervals across source videos. Undefined-score coverage is explicit.
The five-video sample and historical annotation noise limit inference.
Raw annotation and cubic proxies are not exact clean truth.

Do not choose the candidate according to favourable model rankings.
Compare noise discrimination across original and stress families and
real-derived snippets, local failure rates, acquisition sensitivity,
reference-motion dependence and motion-fidelity failure cases.
No candidate can identify all true motion vs prediction error from
coordinates alone. Candidate selection on these data is exploratory;
an independent clip cohort is required for confirmatory evidence.

## Outputs

- manifest.json: parameters, source hashes, git state, included/missing
  models, CSV checksums and completion status.
- csv/synthetic_discrimination.csv and synthetic_auc_vs_original.csv:
  same-support comparisons by motion family, noise distribution and level.
- csv/cross_motion_discrimination.csv and cross_motion_summary.csv:
  clean/noisy motion confusions and worst-case behaviour.
- csv/local_decrease_fractions.csv, synthetic_monotonicity.csv,
  failure_cases.csv: detailed limitations.
- csv/real_discrimination.csv, real_auc_video_differences.csv,
  real_correlations.csv, real_local_equal_video_means.csv,
  real_window_equal_video_means.csv and detector_scales.csv.
- Full replicate/centre/window outputs, sensitivity tables and plots in
  CSV, PDF and PNG format. Figures are candidates for the paper, not
  selected conclusions.
