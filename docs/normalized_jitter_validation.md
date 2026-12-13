# Normalized jitter validation

Run from the repository root in the existing mamba environment. No GPU,
model loading, retraining, video decoding or modifications to the frozen
evaluation batch are required.

~~~bash
python -m unittest discover -s tests -p test_jitter_validation.py -v
python -u Bird_HKE/tools/run_jitter_validation.py --allow-pending
~~~

By default the pipeline writes a new timestamped folder under
`Bird_HKE/videos_experiments/jitter_validation/`. Supply a new explicit
`--output-dir` to control it. Existing output folders are not overwritten.
`--mode synthetic` runs the controlled experiments without the video batch.
The `--allow-pending` switch permits only wholly absent HRFormer-B and
HRVMamba-Base video runs. Do not use it to bypass incomplete existing results.
After their video evaluations are registered, rerun without this switch.

## Scientific scope

The frozen metric uses the Euclidean second difference divided by the
magnitude of the average of two consecutive displacement vectors plus
one image pixel. It measures relative local changes in the displacement
vector, not the cause of the change. It is not a ground-truth-free
measure of motion fidelity. Its numerator is also the raw acceleration
numerator; physical image-plane acceleration multiplies it by FPS squared.
No new metric, filtering method, or model is introduced.

The main validation compares raw acceleration and NJ on exactly the same
synthetic trajectories. It includes perfect rapid movements, stationary
noise, and true direction changes, rather than assuming high speed
necessarily implies high acceleration. The mixture of motion conditions
is designed for characterization, not estimated from the distribution of
wild bird movements. AUROC measures the probability that a corrupted
trajectory scores above a clean trajectory (half credit for ties).
Within-condition and cross-motion AUROCs, paired increases/decreases,
monotonicity and per-triplet cancellation diagnostics reveal when
normalization does or does not help. There is no fitted classification
threshold and no claim that these AUROCs generalize to all birds.

## Controlled experiments

- Six continuous trajectory families: stationary, uniform translation,
  smooth acceleration, circular motion, pause/burst, and reversal.
  Twenty-one motion-speed conditions. Four nonzero speed parameters at
  30 FPS; these are not all identical mean speeds across motion families.
- 100 independent paired noise realizations per condition by default,
  seed 2026. Noise SD per coordinate is 0, 0.25, 0.5, 1, 2 or 4 px.
  Independent Gaussian, AR(1) with coefficient 0.9 and alternating
  noise. The same realization is scaled across levels.
- Reference noise factorial: independently sampled prediction and
  reference perturbations, fixed prediction across reference-noise
  levels. Report both observed and exact-reference derivative errors.
- Epsilon sweep: 1e-6, 0.1, 0.5, 1, 2, 5 px. Report scores, tail values,
  fraction of triplets with chord at or below epsilon, and real model
  rank sensitivity. Epsilon remains one pixel in primary results.
- Exact displacement magnitude/ratio/turn geometry grid, including
  reversals without prediction error.
- Frequency experiment: sinusoidal perturbations of prescribed per-axis
  RMS, random phase, 0.01 to 0.5 cycles/frame. The second-difference
  response is linear but full NJ is nonlinear.
- Identical continuous paths sampled at 15, 25, 30, 60 and 120 FPS, scaled
  by 0.25 to 4, with fixed epsilon and a continuous 5 Hz perturbation.
- Deterministic failure cases: lag, attenuation, constant prediction,
  offset, linear drift and synthetic moving-average distortion. These
  are tests of the metric, not filtering of model predictions.

Spectral measures: affine-detrended high-band RMS (pixels), using FFT
power with Parseval normalization and frequencies at or above 0.25
cycles/frame. Raw and reference-residual spectra are different measures.
Finite-window spectral leakage and genuine rapid motion can contribute
to high-band energy. Lag: signed frame delay estimated by matching
mean-centred velocity vectors over a common interior window, searching
plus/minus five frames; constant or ambiguous signals return missing
estimates. Delay is positive if predictions occur late. Synthetic
perturbation experiments additionally report position error and velocity
error; none of these metrics is assumed to be an infallible jitter label.

## Real trajectories

The current batch has five source videos. Use the exact reference snapshots
verified by SHA-256, and the saved raw `initial` coordinates. All final
model/scenario/video runs are required except the explicitly pending
additional baselines. Recompute archived NJ and verify its numerical
agreement before any analysis. Preserve input paths and hashes.

Compute NJ and raw acceleration on all valid predicted triplets,
independently of annotation visibility. Separately compute matched
reference metrics on triplets with three visible valid reference
positions and predictions. The common-reference cohort intersects
validity across all included models within each scenario/video. No
interpolation across missing frames. Report triplet counts, per-video
and per-keypoint scores and common valid-pair MPJVE. The triplet velocity
error is the mean of the two adjacent velocity-error magnitudes;
window MPJVE and common-pair MPJVE use the standard adjacent-pair mean.

Motion-speed groups use percentiles 0/10/45/75/95/100 of reference speed
(mean magnitude of the two adjacent velocities), evaluated once per
reference triplet. Recompute boundaries from this cohort; tied
boundaries may create empty bins. An analogous reference-acceleration
stratification distinguishes high speed from rapid changes in velocity.
Compare per-video Spearman correlations, report their equal-video
mean, and descriptive bootstrap intervals resampling whole source
videos. Pooled correlations are descriptive only. No iid frame-level
p-values. Five videos and historical reference noise limit interpretation.

Use disjoint 32-frame valid windows for spectral and lag calculations
and real-derived synthetic perturbations. For the latter, compare raw
annotation snippets and their cubic fits separately, perturb each with
20 paired noise realizations by default, and report fitting error.
Neither raw historical annotations nor fitted proxies are exact truth.
Independent annotation clips should be added in a separate validation
batch when available.

## Outputs

- `manifest.json`: settings, included/missing models, software versions,
  source hashes, output CSV checksums, and completion/error status.
- `csv/`: replicate-level synthetic results, condition summaries,
  cross-motion discrimination, real triplets and windows, real-derived
  perturbations, per-video and per-keypoint metrics, correlations and
  bootstrap intervals, epsilon sensitivity, and input provenance.
- `figures/main_metric_validation.pdf`: proposed manuscript composite
  (noise discrimination, noise response, reference contamination,
  genuine-direction-change failure case).
- `latex/real_correlations.tex`: compact FD correlation table.
- `latex/synthetic_discrimination.tex`: optional compact synthetic AUROC
  table.
- Supplementary figures (PDF and PNG): trajectories, motion/noise,
  epsilon, frequency, scale/FPS, failure cases and real correlations.

The figures and tables contain measured results only. Review their
actual findings before making claims; a higher NJ score is not
necessarily caused by unwanted prediction instability. The current
historical reference cohort must not be presented as independently
annotated ground truth. The pipeline does not overwrite the existing
video evaluation, trained weights or previous analyses.
