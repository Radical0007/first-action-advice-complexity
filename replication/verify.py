"""Check the paper results offline, in a disposable working directory."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys

HOME = Path(__file__).resolve().parent
REPO = HOME.parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def check_input():
    records = (REPO / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
    seen = set()
    for row in records:
        sig, name = row.split("  ", 1)
        path = (REPO / name).resolve()
        if (
            name in seen
            or not path.is_relative_to(REPO)
            or not path.is_file()
            or digest(path) != sig
        ):
            raise ValueError("Invalid or modified release file: " + name)
        seen.add(name)
    required = {
        p.relative_to(REPO).as_posix()
        for p in HOME.rglob("*")
        if p.is_file() and p.suffix in (".py", ".json", ".csv", ".npz", ".md")
    }
    if not required <= seen:
        raise ValueError("Missing from release inventory: " + str(sorted(required - seen)))
    print("Verified", len(seen), "release hashes.", flush=True)


def compare_rows(old, new, fields):
    def project(p):
        with p.open(encoding="utf8", newline="") as fp:
            return sorted(tuple(row[k] for k in fields) for row in csv.DictReader(fp))

    if project(old) != project(new):
        raise ValueError("Recomputed table differs: " + str(old))


def run(args, root):
    def go(script, *argv):
        p = root / script
        print("Running", script, flush=True)
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(p), *argv], cwd=p.parent, check=True
        )

    m = "experiments/menus/"
    c = "certification/"
    cert = root / c
    ref = HOME / c
    subprocess.run(
        [sys.executable, "-B", str(REPO / "src/exact_certificates/example1/audit_example1.py")],
        check=True,
    )
    if args.rebuild:
        go(m + "run.py", "--workers", str(args.workers))
    if not args.proof_only:
        go(m + "certify.py")
        compare_rows(
            HOME / m / "results/certificates.csv",
            root / m / "results/certificates.csv",
            ["fleet", "minimum", "locked_training_pass", "certified_training_pass", "test_checks"],
        )
        if not args.rebuild:
            # Compression libraries can encode the same arrays differently.
            import numpy as np

            for archived in (HOME / m / "results/certificates").glob("*.npz"):
                fresh = root / archived.relative_to(HOME)
                with (
                    np.load(archived, allow_pickle=False) as a,
                    np.load(fresh, allow_pickle=False) as b,
                ):
                    assert all(np.array_equal(a[k], b[k]) for k in ("fixed", "frozen")), (
                        archived.name
                    )
                shutil.copyfile(archived, fresh)
    if args.rebuild:
        go(m + "budget.py")
        compare_rows(
            HOME / m / "results/budget.csv",
            root / m / "results/budget.csv",
            ["fleet", "method", "bits", "entries", "n", "passed"],
        )
        go(c + "universal.py")
        go(c + "construct.py")
        compare_rows(
            ref / "continuum/cover.csv",
            cert / "continuum/cover.csv",
            ["fleet", "training_min", "rounded_original_covers_all", "universal_min", "bits"],
        )
    go(c + "theory/horizon.py")
    go(c + "theory/last_vehicle.py")
    go(c + "exact_tracking.py", "--output", str(cert / "exact_tracking.csv"))
    if digest(cert / "exact_tracking.csv") != digest(ref / "exact_tracking.csv"):
        raise ValueError("Exact-tracking lower bounds differ from the archive.")
    go(c + "independent_zero/verify_zero.py")
    zero = cert / "independent_zero/results.json"
    receipt = read(cert / "independent_pairs/singleton_receipts.json")
    if not args.rebuild:
        assert digest(zero) == receipt["prior_sha256"], "Singleton enumeration changed"
    enumerated = read(zero)["results"]
    for tag, row in receipt["items"].items():
        facts = enumerated[tag]
        assert facts["witness"]["proper_maximum"]["signed_gap"] == row["signed_gap"] <= 0
        assert facts["witness"]["all_subsets"] == row["masks"]
        assert facts["original"]["passes"] == row["original_pass"]
    go(c + "independent_pairs/verify_pairs.py")
    new = read(cert / "independent_pairs/results.json")
    assert new["summary"] == read(ref / "independent_pairs/results.json")["summary"]
    go(c + "conflicts.py")
    assert digest(cert / "conflicts.csv") == digest(ref / "conflicts.csv")
    go("experiments/replay/analyze.py")
    go("experiments/replay/workday_checks.py", str(REPO))
    go("experiments/replay/last_two_slots.py", str(REPO))
    go("experiments/replay/check_openings.py")
    go("experiments/replay/evening_exact.py")
    go("experiments/replay/deadline.py")
    if not args.proof_only:
        go(c + "selection.py")
        go("experiments/replay/opening_plot.py")
        go("experiments/replay/evening_plot.py")
        go("experiments/replay/evening.py")
        go("experiments/replay/small_cases.py")
        assert read(cert / "selection.json") == read(ref / "selection.json")
        go("experiments/validate.py")
        go(c + "theory/check.py")
        a, b = [read(path / "theory/results.json") for path in (ref, cert)]
        assert all(a[k] == b[k] for k in a if k != "python")
        go("dispatch_figures.py")
        for name in ["fleets", "deadline"]:
            figure = root / "figures" / (name + ".pdf")
            if not figure.is_file() or not figure.read_bytes().startswith(b"%PDF-"):
                raise ValueError(f"Missing or invalid figure: {name}")
    table = Path("experiments/replay/workplace_openings.csv")
    go("paper_tables.py", "--out", str(root / table))
    if (HOME / table).read_text("utf8") != (root / table).read_text("utf8"):
        raise ValueError("Recomputed opening table differs from Table II.")
    if args.output:
        outputs = [
            table,
            "experiments/replay/table.csv",
            "experiments/replay/table_ii.csv",
            "experiments/replay/coverage.csv",
            "experiments/replay/opening.csv",
            "experiments/replay/losses.csv",
            "experiments/replay/evening.json",
            "experiments/replay/evening_exact.json",
            "experiments/replay/same_objective.json",
            "experiments/replay/slack.csv",
            "certification/conflicts.csv",
            "certification/exact_tracking.csv",
            "certification/independent_pairs/results.json",
            "certification/independent_zero/results.json",
        ]
        if not args.proof_only:
            outputs.extend(["figures", "certification/figures", "certification/selection.csv"])
        for name in outputs:
            src = root / name
            if not src.exists():
                continue
            dst = args.output / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
    print("PASS. All requested checks completed.", flush=True)


def main():
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        raise RuntimeError("Run with Python assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--proof-only",
        action="store_true",
        help="Use only NumPy to check continuum certificates and workplace results.",
    )
    mode.add_argument(
        "--rebuild",
        action="store_true",
        help="Regenerate all 40 synthetic fleets, menus, budget comparisons and certificates.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Save audit tables and available figures in a separate directory.",
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.output and args.output.resolve().is_relative_to(HOME):
        parser.error("Choose a destination outside the replication source folder.")
    check_input()
    with TemporaryDirectory(prefix="ev-advice-") as tmp:
        root = Path(tmp) / "replication"
        shutil.copytree(HOME, root, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if not args.proof_only:
            shutil.copytree(
                REPO / "src",
                root.parent / "src",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        if args.rebuild:
            for rel in [
                "experiments/menus/results",
                "certification/continuum",
                "certification/universal",
            ]:
                # Only remove the disposable copies before regeneration.
                folder = (root / rel).resolve()
                assert folder.is_relative_to(root.resolve()) and folder.is_dir()
                shutil.rmtree(folder)
        run(args, root)


if __name__ == "__main__":
    main()
