#!/usr/bin/env python3
"""
Copy figures from the Indoor Heat Risk HTML report into MTF/figures.
Run from project root. Pass the path to the HTML file or its _files folder.

Examples:
  python scripts/copy_indoor_heat_figures.py
  python scripts/copy_indoor_heat_figures.py ~/Downloads/Indoor\ Heat\ Risk*.html
  python scripts/copy_indoor_heat_figures.py ~/Downloads/Indoor\ Heat\ Risk*_files/
"""
import shutil
import sys
from pathlib import Path
from typing import Optional

# Map source filename -> destination filename
FIGURES = {
    "output.png": "fig19_indoor_heatwave_simulation.png",
    "Day-By-Day.png": "fig20_indoor_day_by_day.png",
    "House_Analysis.png": "fig21_indoor_house_analysis.png",
    "Error.png": "fig22_indoor_error_distributions.png",
    "regression_house.png": "fig23_indoor_regression.png",
}

MTF_ROOT = Path(__file__).resolve().parent.parent
DEST_DIR = MTF_ROOT / "figures"
# Check these locations (in order). Add your _files folder to MTF for guaranteed access.
DEFAULT_SEARCH = [
    MTF_ROOT / "indoor_heat_figures_src",  # Copy _files folder here if Downloads is restricted
    Path.home() / "Downloads",
    Path.home() / "Desktop",
    MTF_ROOT,
]


def folder_has_figures(path: Path) -> bool:
    """True if this folder contains output.png (and thus is the _files folder or its contents)."""
    return (path / "output.png").exists()


def find_files_folder() -> Optional[Path]:
    """Find the _files folder by searching common locations."""
    for base in DEFAULT_SEARCH:
        if not base.exists():
            continue
        try:
            # Check if base itself has the figures (user copied contents directly)
            if folder_has_figures(base):
                return base
            for p in base.iterdir():
                if p.is_dir() and folder_has_figures(p):
                    return p
        except PermissionError:
            continue
    return None


def main():
    src_dir = None

    if len(sys.argv) > 1:
        arg = Path(sys.argv[1]).expanduser().resolve()
        if arg.is_dir():
            src_dir = arg
        elif arg.is_file():
            # HTML file: sibling _files folder has same stem + _files
            parent = arg.parent
            stem = arg.stem
            candidates = [
                parent / f"{stem}_files",
                parent / (arg.name.replace(".html", "_files")),
            ]
            for c in candidates:
                if c.is_dir():
                    src_dir = c
                    break
        if src_dir is None:
            print(f"Could not find _files folder from: {arg}")
            sys.exit(1)
    else:
        src_dir = find_files_folder()
        if src_dir is None:
            print("Could not find Indoor Heat Risk _files folder.")
            print("")
            print("OPTION 1: Drag the '_files' folder into MTF, then run again:")
            print('  Drag "Indoor Heat Risk..._files" into MTF/indoor_heat_figures_src/')
            print("  (Create indoor_heat_figures_src if needed)")
            print("")
            print("OPTION 2: Run from Terminal with the path:")
            print('  python scripts/copy_indoor_heat_figures.py ~/Downloads/Indoor\\ Heat\\ Risk*_files')
            sys.exit(1)

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src_name, dest_name in FIGURES.items():
        src_file = src_dir / src_name
        dest_file = DEST_DIR / dest_name
        try:
            if src_file.exists():
                shutil.copy2(src_file, dest_file)
                print(f"  {dest_name} OK")
                copied += 1
            else:
                print(f"  {dest_name}: {src_name} not found in {src_dir}")
        except PermissionError as e:
            print(f"  {dest_name}: permission error - {e}")
        except Exception as e:
            print(f"  {dest_name}: {e}")

    print(f"\nCopied {copied}/{len(FIGURES)} figures to {DEST_DIR}")
    if copied < len(FIGURES):
        sys.exit(1)


if __name__ == "__main__":
    main()
