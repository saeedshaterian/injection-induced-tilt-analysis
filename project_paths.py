
"""Centralized dataset paths for the HF1 tilt analysis project."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
ANALYSIS_DIR = ROOT / "analysis"
FIGURES_DIR = ROOT / "figures"


def resolve_dataset(env_var, folder_name):
    """Resolve a dataset directory without user-specific hardcoded paths."""

    configured = os.environ.get(env_var)

    if configured:
        return Path(configured).expanduser().resolve()

    local_path = DATA_DIR / folder_name

    if local_path.exists():
        return local_path

    desktop_path = Path.home() / "Desktop" / folder_name

    if desktop_path.exists():
        return desktop_path

    return local_path


TILT_ROOT = resolve_dataset(
    "ASPO_TILT_DATA",
    "DATA-TILT",
)

HYDRAULIC_ROOT = resolve_dataset(
    "ASPO_HYDRAULIC_DATA",
    "ASPO-COMPREHENSIVE",
)

TILT_DATASET = (
    TILT_ROOT
    / "2021-007_Niemz-et-al_Data"
    / "2021-007_Niemz-et-al_Data"
)

TILT_DIR = TILT_DATASET / "tilt"

INJECTION_DIR = TILT_DATASET / "injection_parameters"

HF1_HYDRAULIC_FILE = (
    HYDRAULIC_ROOT
    / "hydraulic_data"
    / "hf"
    / "HF1_hydraulics_0.csv"
)

HF1_A89_FILE = (
    TILT_DIR / "A89_HF1_20000s_20s_tilt_RT.mseed"
)

HF1_A8B_FILE = (
    TILT_DIR / "A8B_HF1_1333s_20s_tilt_RT.mseed"
)


if __name__ == "__main__":

    paths = {
        "Tilt dataset": TILT_DATASET,
        "Hydraulic dataset": HYDRAULIC_ROOT,
        "HF1 hydraulic CSV": HF1_HYDRAULIC_FILE,
        "HF1 A89 MiniSEED": HF1_A89_FILE,
        "HF1 A8B MiniSEED": HF1_A8B_FILE,
        "Injection parameters": INJECTION_DIR,
    }

    print("=" * 75)
    print("HF1 DATASET PATH VALIDATION")
    print("=" * 75)

    missing = []

    for label, path in paths.items():

        exists = path.exists()
        status = "PASS" if exists else "MISSING"

        print(f"\n{label}: {status}")
        print(path)

        if not exists:
            missing.append(label)

    print("\n" + "=" * 75)

    if missing:
        print(f"VALIDATION FAILED: {len(missing)} missing paths")
        raise SystemExit(1)

    print("ALL DATASET PATHS VALIDATED")
