"""Opt in to the verified all-model Conda runtime without weakening legacy guards."""
import json
from pathlib import Path
import sys


def is_unified_environment(prefix: Path) -> bool:
    try:
        if not (prefix / "conda-meta").is_dir():
            return False
        data = json.loads((prefix / "bird_hke_unified_env.json").read_text(encoding="utf-8"))
        return data.get("schema") == 1 and data.get("profile") == "bird_hke_all_models"
    except (OSError, ValueError, AttributeError):
        return False


if __name__ == "__main__":
    sys.exit(0 if is_unified_environment(Path(sys.prefix)) else 1)
