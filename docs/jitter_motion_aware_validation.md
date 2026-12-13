# Motion-aware normalized jitter candidate validation

This is a third, isolated validation stage. It preserves the original
normalized-jitter and derivative-order candidate results and **does not**
replace the production metric. The saved raw model outputs are read only.
No pose model inference, retraining, or post-processing of predictions.

~~~bash
python -m unittest discover -s tests -p test_jitter_motion_aware.py -v
python Bird_HKE/tools/run_jitter_motion_aware.py --allow-pending --check-only
python -u Bird_HKE/tools/run_jitter_motion_aware.py --allow-pending
~~~

`--check-only` verifies the final registered raw prediction matrix,
archived original NJ, exact shared detector boxes, video/reference
hashes, FPS and initial video decoding, with no output files.
`--mode synthetic` and `--mode real` run either stage independently.
If original videos were relocated, supply `--video-root` containing
species/species.mp4 or species.mp4. The file hash must match the frozen
video manifest. The default complete batch is
`Bird_HKE/videos_experiments/quantitative_evaluation/20261201_024000`.
The two additional baselines can be absent only with `--allow-pending`;
partially evaluated model/video matrices fail. New output folders are
created under `Bird_HKE/videos_experiments/jitter_motion_aware/`.

## Metrics

All scores are costs (lower denotes smoother or more consistent
predictions, not necessarily more accurate landmarks). The eight
previous derivative-based candidates are represented by raw acceleration,
original NJ, path-normalized NJ, NJ-jerk, NJ-residual,
NJ-residual-scale and head-relative residual (seven local costs;
the unnormalized residual and segment-only SPARC/spectral RMS
remain in the preceding validation archive). All new local comparisons
use nine consecutive positions at common centres. No interpolation
over missing positions. The detector scale L is the median maximum side
of frozen detector boxes, identical for all models on the video. It is
not asserted to be the anatomical head diameter.

### Adaptive temporal residuals

Fit a quadratic in time to the neighbours (excluding the centre) in
5/7/9-frame symmetric windows. Compute PRESS/leave-one-out prediction
error on the neighbours for window selection. Choose the smallest
mean neighbour error, preferring longer windows within 0.0001 L of
the best score. Two Huber IRLS updates make the final fitted centre
less sensitive to outlying neighbours. The robust scale is the
median residual magnitude times 1.4826, floored at 0.001 L, and the
Huber constant is 1.345. The scale of surrounding motion is the median
of adjacent displacement magnitudes on either side of the centre;
displacements involving the centre are excluded.

- temporal_robust5, temporal_robust7, temporal_robust9:
  fixed-window residual / (surrounding motion + 1 px).
- temporal_adaptive: selected-window residual / (surrounding motion + 1 px).
- temporal_adaptive_scale: selected-window residual / (surrounding motion + 0.01 L).
- temporal_adaptive_head: selected-window residual / L.

No centre residual is used to choose the window. All three windows
must be available for the adaptive score. The approach is offline
and symmetric, not causal. It cannot resolve genuine changes that
are not predictable from the neighbours.

### Multi-landmark geometric compensation

For landmark j, estimate a 2D translation or orientation-preserving
similarity transformation from the other three landmarks, between
each adjacent frame and the centre. Transform the excluded landmark
from each side and average the two Euclidean transfer errors.
Similarity estimation uses centred complex least squares, with a
minimum peer RMS spread of 0.005 L and a scale ratio between 0.25 and
4; undefined fits are missing values.

- geometry_translation: bidirectional translation residual / L.
- geometry_similarity: bidirectional similarity residual / L.
- geometry_similarity_motion: similarity residual divided by median
  neighbouring peer displacement + 0.01 L.

The reference pose is not used in fitting. Similarity compensation
can fail for real perspective changes; common errors that are
themselves a similarity transformation may be completely invisible
to it. Neither limitation is concealed.

### Image-motion compensation

Use OpenCV DIS dense optical flow in both directions for every
adjacent pair of RGB-decoded grayscale frames. The medium preset is
default. The longest side is capped at 1280 pixels by default
(`--flow-max-side 0` uses native resolution), with pixel-centre
coordinate mapping and transfer errors expressed back in original
image pixels. A single pair of fields is reused for every model and
perturbation querying those frames; only a pair of fields is retained
in memory. This uses actual video evidence, not annotation trajectories
or the synthetic renderer's exact homographies.

Bilinearly sample flow at the neighbouring prediction, propagate it
to the centre, and calculate the Euclidean discrepancy from the centre
prediction. Require both forward and backward transfer observations.
The independent flow gate requires forward/backward disagreement <=
1 + 0.05 times the flow magnitude (working pixels), photometric error
<= 30 grayscale intensity levels, and local intensity standard
deviation >= 5 in a 9x9 neighbourhood at the source and propagated
endpoint. These are fixed exploratory thresholds, not calibrated
occlusion detection. Confidence is not based on the centre residual.
Out-of-image/undefined/unreliable observations are NaN, not zero.

- image_motion: mean of the two transfer errors / L.
- image_motion_relative: mean transfer error / (outside adjacent motion
  magnitude + 0.01 L).

Flow may follow the wrong feature, fail under blur or occlusion, or
be self-consistent despite inaccurate motion. A stationary wrong
prediction on a stationary image region may still score well. These
are video-assisted consistency metrics, not ground-truth accuracy.

## Experimental protocol

Three-dimensional synthetic coordinates: a rigid nonplanar four-point
configuration projected through a pinhole camera. Eleven motion
families, 21 motion-strength conditions, 2 seconds at 30 FPS.
Stationary, translation, acceleration, sharp reversal, peck,
in-plane rotation, scale, yaw, pitch, compound movement and 5 Hz
oscillation. The head proxy is not an anatomical model.

Separate rendered-video experiments use a planar textured proxy
under the same camera model: all 11 motions and three additional
low-texture, blur and partial-occlusion cases. No exact renderer
motion enters the image score. Report simulated visibility vs flow
coverage. Coordinate-only 3D experiments test nonplanar projections
independently of these rendered image experiments.

Noise: IID, AR(1), single-landmark noise, coherent shared translation,
shared AR(1), shared rotation, shared scale, isolated spike and
alternating noise. Rendered experiments use six of these (IID, AR1,
single landmark, shared translation, shared rotation, impulse).
Nominal amplitude levels are 0, .25, .5, 1, 2, 4 pixels; rotations
and scale perturbations are parameterized by approximate displacement.
The actual injected RMS displacement is recorded for every realization.
All candidates receive the same perturbation. Defaults: seed 2028,
30 replicates per coordinate condition/noise type, 12 per rendered
condition/noise type. Synthetic head scale is 100 px. Distortion
experiments test lag, attenuation, constant prediction, offset, drift,
synthetic moving-average distortion and missing landmarks. Coordinate
acquisition experiments cover 15/25/30/60/120 FPS and .25/.5/1/2/4
spatial scale. Rendered acquisition tests cover 15/30/60 FPS and
.5/1/2 scale under compound motion and yaw. All evaluate the same
continuous 5 Hz perturbation across the acquisition conditions.

Real evaluation uses exact frozen videos, all registered raw predictions
and detector scales. Controlled perturbations are injected into
disjoint 32-frame reference annotation windows (without polynomial
fitting), and separately into raw FD HRNet-W32 prediction windows
chosen independently of annotation visibility. These are imperfect
baseline trajectories, not exact truth. Geometry requires all peers;
temporal/image candidates can score individual available landmarks.
Default 12 repetitions per noise family/window, fresh seed. For
actual model predictions, reference motion and derivative errors enter
only diagnostic correlations, not the scores themselves.

### Fair support and statistics

For each clean/noisy pair, evaluate on identical valid nine-frame
centres under each comparison scope:

- temporal_common: derivative-based and temporal candidates;
- coordinate_common: the preceding plus geometric candidates;
- image_temporal_common: temporal/derivative-based plus image scores;
- image_common: all 18 local candidates.

Where the scope includes image scores, intersect image reliability for
both clean/noisy versions and every comparator. Report native score
coverage separately, as well as common-centre and defined-pair
coverage. AUROC is conditional on these eligible observations; it
must never be interpreted without coverage. Per-centre noise-induced
score decreases and paired increases are reported. Strict monotonicity
is asserted only for trials whose entire eligible support is retained
at all noise levels; conditional monotonicity is flagged separately.
Cross-motion AUROC uses comparable scores at a fixed noise level,
but supports can differ across motion conditions.

For real model comparisons, additionally intersect the scope's valid
centres across all included models within each scenario/video. Report
native and reference-matched results separately, counts, per-joint
means and equal-video-weight summaries. Macro-video Spearman
correlations with reference speed/acceleration/turn and reference
errors are descriptive, with video-level bootstrap intervals.
Real-derived AUROC differences vs original NJ use 2,000 source-video
bootstrap draws. Do not treat frames/perturbations as independent
source videos. The five historical videos and model-assisted
annotation provenance limit generalization. Every candidate remains
annotation-independent by definition; the regression suite verifies
the same scores under changed reference coordinates.

## Outputs and interpretation

`manifest.json` records sources, parameter definitions, git state,
software versions, flow settings and CSV hashes. Large trial-level
tables are CSV.GZ; small summary tables are CSV. Primary files:
synthetic_discrimination, real_discrimination, cross_motion_summary,
real_auc_video_differences, real_correlations, real_model_equal_video_means,
synthetic_distortions, real_distortions, synthetic_flow_diagnostics,
acquisition, image_acquisition, and real_flow_provenance. PDF/PNG
plots show discrimination, coverage and motion confounding.

Selection is exploratory, not automatic. Do not choose the metric
that favours our architectures. Require improvement across relevant
motion/noise settings, realistic trajectory perturbations, coverage,
acquisition conditions and known failure cases. An independent
annotation/video cohort is still needed for confirmatory evidence.
