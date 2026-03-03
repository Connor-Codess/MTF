#!/bin/bash
# Copy figures from the Indoor Heat Risk HTML report's _files folder into MTF/figures.
# Run from MTF project root. Source is typically in Downloads.

SRC_DIR="${1:-$HOME/Downloads/Indoor Heat Risk in Non‑Air‑Conditioned Homes_ A Physics‑Based Temperature Prediction Model_files}"
DEST_DIR="$(dirname "$0")/../figures"
mkdir -p "$DEST_DIR"

if [[ ! -d "$SRC_DIR" ]]; then
  echo "Source directory not found: $SRC_DIR"
  echo "Usage: $0 [path_to_Indoor_Heat_Risk_..._files]"
  exit 1
fi

cp "$SRC_DIR/output.png"         "$DEST_DIR/fig19_indoor_heatwave_simulation.png" 2>/dev/null && echo "fig19 OK" || echo "fig19: output.png not found"
cp "$SRC_DIR/Day-By-Day.png"    "$DEST_DIR/fig20_indoor_day_by_day.png"          2>/dev/null && echo "fig20 OK" || echo "fig20: Day-By-Day.png not found"
cp "$SRC_DIR/House_Analysis.png" "$DEST_DIR/fig21_indoor_house_analysis.png"    2>/dev/null && echo "fig21 OK" || echo "fig21: House_Analysis.png not found"
cp "$SRC_DIR/Error.png"         "$DEST_DIR/fig22_indoor_error_distributions.png" 2>/dev/null && echo "fig22 OK" || echo "fig22: Error.png not found"
cp "$SRC_DIR/regression_house.png" "$DEST_DIR/fig23_indoor_regression.png"      2>/dev/null && echo "fig23 OK" || echo "fig23: regression_house.png not found"

echo "Done. Figures are in $DEST_DIR"
