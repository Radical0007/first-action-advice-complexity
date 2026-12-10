"""Regenerate the off-grid E5 packing and cover in the local runs directory."""
from fractions import Fraction
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.io import ROOT, write_json
from exact_certificates.exp2_tol_sweep.run import OUT as SWEEP, run_large
from exact_certificates.refinement.generate import test


if __name__ == "__main__":
    epsilon = Fraction(1, 1000)
    raw = SWEEP / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    output = ROOT / "grid_completion"
    output.mkdir(parents=True, exist_ok=True)
    row = run_large("E5", epsilon, 1)
    result = test(epsilon, sweep_directory=raw, output=output)
    write_json(output / "completion.json", result)
    print(f"Verified bounds {result['menu_lower']} to {result['menu_upper']}, "
          f"{row['compatible_pairs']} compatible pairs.")
