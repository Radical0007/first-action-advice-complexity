"""Fetch and preserve public ACN-Data and OPSD inputs with attributable receipts."""
import argparse
import os
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from email.utils import format_datetime
import gzip
import json
from pathlib import Path
import sys
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.io import ROOT, digest, read_json, require, write_json


DATA = ROOT / "data"
EV_URL = "https://ev.caltech.edu/api/v1/sessions/jpl/ts"
GRID_URL = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_15min_singleindex.csv"
BEGIN = date(2019, 9, 2)
END = date(2019, 10, 19)


def fetch(url, headers=None):
    for attempt in range(4):
        try:
            request = Request(url, headers={"User-Agent": "Paper5 reproducible research data acquisition",
                                            **(headers or {})})
            with urlopen(request, timeout=50) as stream:
                require(stream.status == 200, ("incomplete HTTP download", stream.status, url))
                body = stream.read()
                if stream.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                return body, {
                    "url": url, "resolved_url": stream.geturl(),
                    "downloaded_utc": datetime.now(timezone.utc).isoformat(),
                    "http_last_modified": stream.headers.get("Last-Modified"),
                }
        except HTTPError as error:
            if error.code in (401, 403, 404) or attempt == 3:
                raise
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 3:
                raise
        sleep(2**attempt)
    raise RuntimeError("HTTP retry unexpectedly exited")


def store(path, body, details):
    if path.suffix == ".gz":
        body = gzip.compress(body, compresslevel=3, mtime=0)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_bytes(body)
    temp.replace(path)
    result = {"file": path.relative_to(DATA).as_posix(), "bytes": path.stat().st_size,
              "sha256": digest(path), **details}
    return result


def ev_day(day):
    out = DATA / "acn_jpl"
    receipt = out / f"{day}.receipt.json"
    if receipt.exists():
        return read_json(receipt)
    start = datetime.combine(day, time(7), timezone.utc)  # PDT throughout the acquisition interval.
    end = start + timedelta(days=1)
    where = f'connectionTime >= "{format_datetime(start, usegmt=True)}" and connectionTime < "{format_datetime(end, usegmt=True)}"'
    projection = {key: 1 for key in ("sessionID", "stationID", "connectionTime", "disconnectTime",
                                     "kWhDelivered", "chargingCurrent", "pilotSignal")}
    token = os.environ.get("ACN_API_TOKEN")
    if not token:
        raise ValueError("Set ACN_API_TOKEN to your registered ACN-Data API token.")
    credentials = b64encode((token + ":").encode("utf-8")).decode("ascii")
    headers = {"Authorization": "Basic " + credentials, "Accept-Encoding": "gzip"}
    pages = []
    rows = 0
    page = 1
    while True:
        params = {"where": where, "sort": "connectionTime", "max_results": 20, "page": page,
                  "projection": json.dumps(projection, separators=(",", ":"))}
        url = f"{EV_URL}?{urlencode(params)}"
        body, details = fetch(url, headers)
        parsed = json.loads(body)
        count = len(parsed["_items"])
        total = parsed["_meta"]["total"]
        require(parsed["_meta"]["page"] == page, ("wrong API page", day, page))
        pages.append(store(out / f"{day}_page{page:02}.json.gz", body,
                           {"raw_rows": count, "source": "Caltech ACN-Data, JPL site", **details}))
        rows += count
        if rows >= total:
            require(rows == total, ("unexpected API population", day, rows, total))
            break
        require(count > 0, ("empty partial ACN page", day, page))
        page += 1
    write_json(receipt, pages)
    print(f"ACN JPL {day}  {rows} sessions across {len(pages)} pages", flush=True)
    return pages


def grid():
    dest = DATA / "opsd_time_series_15min.csv"
    receipt = DATA / "opsd_receipt.json"
    if receipt.exists():
        return read_json(receipt)
    body, details = fetch(GRID_URL)
    require(body.startswith(b"utc_timestamp,cet_cest_timestamp,") and len(body) > 10_000_000,
            "OPSD response does not match the full 15-minute source CSV")
    rows = body.count(b"\n") - 1
    result = store(dest, body, {"raw_rows": rows, "source": "Open Power System Data, ENTSO-E observations",
                                **details})
    write_json(receipt, result)
    print(f"OPSD grid  {rows} raw observations", flush=True)
    return result


def hardware():
    """Fetch the versioned equipment configuration referenced by the experiment."""
    from common.io import REPO
    record = read_json(REPO / "data_provenance" / "data_provenance.json")["hardware_file"]
    body, details = fetch(record["url"])
    result = store(DATA / record["file"], body, {"source": record["source"], "raw_rows": record["raw_rows"], **details})
    require(result["sha256"] == digest(DATA / record["file"]) == record["sha256"],
            "Equipment configuration digest differs from the published version.")
    write_json(DATA / "jpl_hardware_receipt.json", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ev-only", action="store_true")
    parser.add_argument("--grid-only", action="store_true")
    opts = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "acn_jpl").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        grid_task = None if opts.ev_only else pool.submit(grid)
        if not opts.grid_only:
            dates = [BEGIN + timedelta(days=i) for i in range((END - BEGIN).days)]
            for _ in pool.map(ev_day, dates):
                pass
        if grid_task:
            grid_task.result()
    if not opts.grid_only:
        hardware()


if __name__ == "__main__":
    main()
