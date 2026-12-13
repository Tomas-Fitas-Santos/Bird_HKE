"""Dependency-free storage paths shared by all BirdGaze model families."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
ROOT_ENV = "BIRD_HKE_TRAINED_MODELS_ROOT"
SCENARIOS = ("OS", "CS", "FD")
MODEL_FOLDERS = {
    "hrnet-w32": "HRNet-W32",
    "hr-mamba-sum": "HR-Mamba_sum",
    "hr-mamba-concat-gate": "HR-Mamba_concat_gate",
    "hr-mambavit": "HR-MambaViT",
    "hr-mambavision": "HR-MambaVision",
    "vhr-birdpose": "External_Baselines/VHR-BirdPose",
    "vitpose-b": "External_Baselines/ViTPose-B",
    "posebh-b": "External_Baselines/PoseBH-B",
    "rtmpose-m": "External_Baselines/RTMPose-M",
}
# Keep the original nine-model registry unchanged for historical sweeps.
STRUCTURED_MODEL_FOLDERS = {
    "hrnet-gau-simcc": "HRNet-GAU-SimCC",
    "hr-mamba-cg-structured": "HR-Mamba-CG-Structured",
    "hr-mamba-sum-structured": "HR-Mamba-Sum-Structured",
    "hr-mambavit-structured": "HR-MambaViT-Structured",
    "hr-mambavision-structured": "HR-MambaVision-Structured",
}
# Historical output paths must remain stable for the existing video batches.
EVALUATION_MODEL_FOLDERS = {**MODEL_FOLDERS, **STRUCTURED_MODEL_FOLDERS}
ADDITIONAL_FD_MODEL_FOLDERS = {
    "rtmpose-l": "External_Baselines/RTMPose-L",
    "hrformer-b": "External_Baselines/HRFormer-B",
    "hrvmamba-base": "External_Baselines/HRVMamba-Base",
}
EVALUATION_MODEL_FOLDERS.update(ADDITIONAL_FD_MODEL_FOLDERS)
ALL_MODEL_FOLDERS = {
    **EVALUATION_MODEL_FOLDERS,
    "hrnet-w32": "External_Baselines/HRNet-W32",
}
FINAL_EXTERNAL_MODELS = (
    "hrnet-w32", "vhr-birdpose", "vitpose-b", "posebh-b", "rtmpose-m",
    *ADDITIONAL_FD_MODEL_FOLDERS,
)
FINAL_INTERNAL_MODELS = tuple(STRUCTURED_MODEL_FOLDERS)
FINAL_MODEL_IDS = FINAL_EXTERNAL_MODELS + FINAL_INTERNAL_MODELS
STRUCTURED_CONFIG_STEMS = {
    f"{variant}_{scenario}": model
    for scenario in SCENARIOS
    for variant, model in zip(("local", "cg", "sum", "vit", "vision"), STRUCTURED_MODEL_FOLDERS)
}
NATIVE_CONFIG_STEMS = {
    stem.format(scenario=scenario): model
    for scenario in SCENARIOS
    for stem, model in (
        ("hrnet_w32_birdgaze_{scenario}", "hrnet-w32"),
        ("hr_mamba_{scenario}_sum", "hr-mamba-sum"),
        ("hr_mamba_{scenario}_concat_gate", "hr-mamba-concat-gate"),
        ("hr_mamba_vit_{scenario}", "hr-mambavit"),
        ("hr_mamba_vision_{scenario}", "hr-mambavision"),
        ("vhr_b_{scenario}", "vhr-birdpose"),
    )
}


def trained_models_root(repo_root: Path = REPO_ROOT) -> Path:
    root = Path(os.environ.get(ROOT_ENV) or Path(repo_root) / "Bird_HKE/trained_models").expanduser()
    if not root.is_absolute():
        root = Path(repo_root) / root
    return root.resolve()


def model_relative(model: str) -> Path:
    """Canonical trained-model directory, independent of historical video outputs."""
    try:
        return Path(ALL_MODEL_FOLDERS[model.lower()])
    except KeyError:
        raise ValueError(f"Unknown model: {model!r}") from None


def run_relative(model: str, scenario: str, seed: int = 2026) -> Path:
    """Historical run layout, retained for video outputs and archived YAML audits."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"Invalid seed: {seed!r}")
    model_relative(model)  # Validate the identifier before looking up its historical path.
    return Path(EVALUATION_MODEL_FOLDERS[model.lower()]) / scenario / f"seed_{seed}"


def run_directory(model: str, scenario: str, seed: int = 2026,
                  repo_root: Path = REPO_ROOT) -> Path:
    root = trained_models_root(repo_root)
    relative = run_relative(model, scenario, seed)  # Validate scenario and seed.
    path = (model_root(model, repo_root) / relative.parts[-2] / relative.parts[-1]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Run path escapes trained-model root: {path}")
    return path


def model_root(model: str, repo_root: Path = REPO_ROOT) -> Path:
    root = trained_models_root(repo_root)
    canonical = root / model_relative(model)
    # Older training machines still have the original HRNet directory. Prefer
    # canonical storage, but retain compatibility until those machines migrate.
    legacy = root / EVALUATION_MODEL_FOLDERS[model.lower()]
    if canonical != legacy and not canonical.exists() and legacy.is_dir():
        canonical = legacy
    resolved = canonical.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Model path escapes trained-model root: {resolved}")
    return resolved


def resolve_config_path(value: str, seed: int = 2026,
                        repo_root: Path = REPO_ROOT) -> str:
    """Resolve canonical relative YAML paths using the configured root and seed.

    Explicit absolute and older noncanonical paths remain explicit. Both HRNet
    directory spellings resolve to the selected checkpoint storage location;
    historical video output paths remain unchanged.
    """
    if not value:
        return value
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    parts = path.parts
    if len(parts) < 3 or parts[0] != "Bird_HKE":
        return str(path)
    if parts[1] not in ("trained_models", "videos_experiments"):
        return str(path)
    suffix = Path(*parts[2:])
    if parts[1] == "trained_models" and suffix == Path("YOLOv8Bird.pt"):
        return str(trained_models_root(repo_root) / suffix)
    for model in ALL_MODEL_FOLDERS:
        aliases = dict.fromkeys((model_relative(model), Path(EVALUATION_MODEL_FOLDERS[model])))
        for alias in aliases:
            folder = alias.parts
            tail = suffix.parts[len(folder):]
            if suffix.parts[:len(folder)] != folder or len(tail) < 2:
                continue
            if tail[0] not in SCENARIOS or not tail[1].startswith("seed_"):
                continue
            if not tail[1][5:].isdigit() or ".." in tail:
                raise ValueError(f"Invalid canonical artifact path: {value}")
            if parts[1] == "trained_models":
                root = trained_models_root(repo_root)
                target = run_directory(model, tail[0], seed, repo_root).joinpath(*tail[2:]).resolve()
            else:
                root = (Path(repo_root) / "Bird_HKE/videos_experiments").resolve()
                target = (root / run_relative(model, tail[0], seed)).joinpath(*tail[2:]).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Artifact path escapes root: {value}")
            return str(target)
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=ALL_MODEL_FOLDERS)
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--external-root", action="store_true")
    args = parser.parse_args()
    if args.external_root and not args.model and not args.scenario:
        print(trained_models_root() / "External_Baselines")
    elif args.model and args.scenario and not args.external_root:
        print(run_directory(args.model, args.scenario, args.seed))
    else:
        parser.error("provide --model and --scenario, or --external-root")


if __name__ == "__main__":
    main()
