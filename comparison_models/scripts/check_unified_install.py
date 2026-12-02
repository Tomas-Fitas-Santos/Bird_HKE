"""Fail before modifying an existing incompatible core Python/CUDA runtime."""
import importlib.metadata as md
import os
import sys


def main():
    if sys.version_info[:2] != (3, 10):
        raise SystemExit("Use a Python 3.10 Conda environment.")
    for package, expected in (("torch", "2.7.0+cu128"),
                              ("torchvision", "0.22.0+cu128"),
                              ("torchaudio", "2.7.0+cu128")):
        try:
            actual = md.version(package)
        except md.PackageNotFoundError:
            continue
        if actual != expected:
            raise SystemExit(f"{package} {actual} is incompatible with {expected}. "
                             "Use a fresh environment rather than replacing an existing CUDA stack.")
    try:
        numpy = md.version("numpy")
    except md.PackageNotFoundError:
        numpy = ""
    if numpy and numpy.split(".")[0] != "1" and os.environ.get("BIRD_HKE_ALLOW_ABI_MIGRATION") != "1":
        raise SystemExit("RTMPose requires the tested NumPy 1.x ABI. To explicitly migrate this "
                         "environment to NumPy 1.26.4 / OpenCV 4.11, set BIRD_HKE_ALLOW_ABI_MIGRATION=1; "
                         "otherwise select a fresh environment.")
    for package in ("opencv-python-headless", "opencv-contrib-python",
                    "opencv-contrib-python-headless", "mmcv-lite"):
        try:
            md.version(package)
        except md.PackageNotFoundError:
            continue
        raise SystemExit(f"Conflicting distribution {package} is installed. "
                         "Use a fresh environment or explicitly remove that conflicting distribution first.")


if __name__ == "__main__":
    main()
