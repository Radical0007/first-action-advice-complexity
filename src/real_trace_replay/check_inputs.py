"""Compare raw reacquired data with portable release fingerprints."""
import gzip
import hashlib
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import REPO, ROOT, digest, read_json, require


def check(data):
    source=read_json(REPO / "data_provenance/data_provenance.json")
    raw_hash=read_json(REPO / "data_provenance/acn_payload_hashes.json")
    other_wrappers=0
    for row in source["acn_files"]:
        rel=row["file"]
        f=data/rel
        require(f.is_file(), "Missing input "+rel)
        with gzip.open(f,"rb") as h:
            content=hashlib.sha256()
            for chunk in iter(lambda:h.read(1<<20),b""):
                content.update(chunk)
        require(content.hexdigest()==raw_hash[rel],"ACN response differs: "+rel)
        other_wrappers+=digest(f)!=row["sha256"]
    for row in [source["grid_file"],source["hardware_file"]]:
        f=data/row["file"]
        require(f.is_file() and f.stat().st_size==row["bytes"] and digest(f)==row["sha256"],"Source differs: "+row["file"])
    print(f"PASS {len(raw_hash)} ACN responses, OPSD observations and equipment configuration. "
          f"Changed gzip wrappers with identical payloads: {other_wrappers}.")


if __name__=="__main__":
    check(ROOT/"data")
