# Trained model storage

All nine architectures share a model/scenario/seed layout. The default root
is `Bird_HKE/trained_models` relative to the repository. Set the environment
variable `BIRD_HKE_TRAINED_MODELS_ROOT` to an absolute path on another disk
to use that collection for new training, status and native inference.

PowerShell:

```powershell
$env:BIRD_HKE_TRAINED_MODELS_ROOT = "E:\updated_trained_models"
python -m model_paths --model hr-mamba-sum --scenario FD --seed 2026
```

Linux:

```bash
export BIRD_HKE_TRAINED_MODELS_ROOT=/mnt/storage/updated_trained_models
python -m model_paths --model vitpose-b --scenario CS --seed 2026
bash comparison_models/scripts/run_definitive_training.sh --status
```

The exact folder names are:

| Model | Folder |
| --- | --- |
| hrnet-w32 | `HRNet-W32` |
| hr-mamba-sum | `HR-Mamba_sum` |
| hr-mamba-concat-gate | `HR-Mamba_concat_gate` |
| hr-mambavit | `HR-MambaViT` |
| hr-mambavision | `HR-MambaVision` |
| vhr-birdpose | `External_Baselines/VHR-BirdPose` |
| vitpose-b | `External_Baselines/ViTPose-B` |
| posebh-b | `External_Baselines/PoseBH-B` |
| rtmpose-m | `External_Baselines/RTMPose-M` |

Every model folder contains `OS/seed_2026`, `CS/seed_2026` and
`FD/seed_2026`. The detector remains `YOLOv8Bird.pt` at the root.
Native video outputs use the same model/scenario/seed hierarchy under
`Bird_HKE/videos_experiments`, separately from training artifacts.

Native training uses the existing 18 experiment YAMLs; overriding
`REPRODUCIBILITY.SEED 2027` also changes the canonical output, checkpoint
and inference paths. To stop a run started with CLI overrides, pass its
saved `resolved_config.yaml` to request_training_stop.py. The comparison
trainers currently fix seed 2026 in their recipes; arbitrary seed support
requires a separately validated recipe change.

## Compatibility and migration

This migration does not move, rename, delete, or rewrite existing checkpoints,
logs, or saved historical configuration/recipe manifests. Copy verified runs
into the canonical hierarchy with the correct scenario and seed; keep the
source intact. Explicit paths in a historical config remain explicit. Do not
silently choose a legacy checkpoint when a canonical checkpoint is missing.

The original native training protocols and strict resume validation remain.
A canonical slot with completed weights must not be overwritten. For an
independent run use a different seed or a deliberately separate root.
Legacy native resumes can use their saved resolved config and matching
checkpoint. For existing external comparison runs, the original code and
recipe hashes (and for ViTPose/PoseBH the original manifest path) must match:
resume them using the original checkout and run directory, not this refactor.
This includes the active Titan runs. Do not update active training checkouts.

Checkpoint formats are not normalized by a storage migration. Native and
ViTPose/PoseBH weights retain their original filenames and contents; RTMPose
retains MMEngine epoch/best checkpoints and last_checkpoint pointer. A
relocated MMEngine last_checkpoint may contain an old absolute path; it is
provenance, not a valid new resume pointer. No manifest/hash bypass is provided.
Use the appropriate architecture and training configuration when evaluating.
A storage inventory alone does not establish model-loading compatibility.

VHR-BirdPose is stored under External_Baselines but continues using its
native Bird_HKE trainer and environment. The other three baselines remain in
their isolated comparison environments. No model or optimizer math changes
are part of this layout migration.
