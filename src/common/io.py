"""Experiment-local I/O, timers and SHA-256 inventories."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time


REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "runs"
CERTIFICATES = REPO / "certificates"


def require(condition, details):
    if not condition:
        raise ValueError(details)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def open_lines(path, mode):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", encoding="utf-8", newline="\n")
    return path.open(mode, encoding="utf-8", newline="\n")


def records(path):
    with open_lines(path, "r") as stream:
        yield from map(json.loads, stream)


def emit(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def write_csv(path, rows):
    rows = list(rows)
    require(bool(rows), ("empty CSV", path))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
        return sha.hexdigest()


def inventory(base, directories, exclude=()):
    return {
        path.relative_to(base).as_posix(): {"bytes": path.stat().st_size, "sha256": digest(path)}
        for directory in directories
        for path in sorted((base / directory).rglob("*"))
        if path.is_file() and path.relative_to(base).as_posix() not in exclude
    }


def bit_length(menu_size):
    require(menu_size >= 1, ("invalid menu size", menu_size))
    return (menu_size - 1).bit_length()


class Timer:
    def __init__(self):
        self.wall = perf_counter()
        self.cpu = process_time()

    def read(self):
        return {"wall_s": perf_counter() - self.wall, "process_cpu_s": process_time() - self.cpu}


def audit_main(output, audit):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true", help="write the audit receipt")
    args = parser.parse_args()
    timer = Timer()
    report = {"status": "PASS", **audit(), "solver_calls": 0, "resources": timer.read()}
    if args.record:
        receipt = ROOT / output.name / "audit.json"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        write_json(receipt, report)
    print(json.dumps(report, ensure_ascii=False))

