# Data provenance and acquisition

## Caltech workplace sessions

Caltech ACN-Data provides the JPL connection and disconnection times, delivered meter energy and timestamped charging currents. The acquisition covers local connection dates 2019-09-02 through 2019-10-18 inclusive, with a daily query in Pacific daylight time (UTC−07). Caltech asks API users to register and limits registered use to education and research. Cite Zachary J. Lee, Tongxin Li and Steven H. Low, *ACN-Data: Analysis and Applications of an Open EV Charging Dataset*, ACM e-Energy 2019. Obtain session-level observations directly from the provider. [ACN-Data documentation](https://ev.caltech.edu/dataset.html) · [Registration and terms](https://ev.caltech.edu/register) · [Dataset paper](https://doi.org/10.1145/3307772.3328313)

Across 144 response pages, 2,426 raw sessions yielded 2,349 eligible sessions. Screening removed 77 and clipped 26,982 current samples to nameplate across 131 sessions. Timestamps and nominal voltage determine the current integral. Each positive retained session is closed to its metered total. The hardware model uses 32 A nameplate and 208 V nominal line voltage, from ACN-Sim JPL configuration. [Equipment configuration at the recorded revision](https://raw.githubusercontent.com/zach401/acnportal/5a2373dbab480f56383e4ecf2d118c72c8430df1/acnportal/acnsim/network/sites/jpl_acn.py) · [Session preprocessing](../src/real_trace_replay/exp6_real_trace/inputs.py)

## Open Power System Data and ENTSO-E

Open Power System Data, *Data Package Time series*, version 2020-10-06, provides the ENTSO-E observations for Germany. Subtract `DE_wind_generation_actual` and `DE_solar_generation_actual` from `DE_load_actual_entsoe_transparency`, average adjacent quarter-hours and scale the resulting half-hourly shape to the replay. The JPL observations and the German grid shape are independent inputs. Credit OPSD and ENTSO-E and identify these transformations. The release-specific OPSD metadata identifies the primary source. ENTSO-E licenses its listed reuse items under CC BY 4.0, subject to the scope and exclusions in its published list. The repository's MIT license applies to the authors' code and documentation. [OPSD release and attribution](https://data.open-power-system-data.org/time_series/2020-10-06/) · [ENTSO-E reuse list](https://transparency.entsoe.eu/content/static_content/download?path=%2FStatic+content%2Fterms+and+conditions%2F220218_List_of_Data_available_for_reuse.pdf) · [OPSD legal context](https://open-power-system-data.org/legal/)

The quarter-hour CSV contains 201,604 observations. Preprocessing uses the 2019-05-01 through 2019-10-19 local-date window (CEST, UTC+02). It retained 172 complete days and selected 60 workday shapes from 2019-05-01 through 2019-10-18.

## Replay population

The nominal sample has 30 static snapshots and 1,800 static profiles. The dynamic sample uses 20 workdays from 2019-09-03 through 2019-10-08, with 1,396 session appearances and 891 within-window arrivals. Individual energy limits use half-hour overlap with the 07:00–21:00 local replay window. Regimes share the same snapshots and workdays. [Clipping, utilization and replay results](../docs/EXTENDED_EXPERIMENTS.md)

## Source fingerprints

| Reference object | Bytes | SHA-256 |
|---|---|---|
| Original provenance JSON | 179756 | `61dc8a156f95c37f390371946d0aa8263b6f9274d0109891b38b205c81162a44` |
| OPSD quarter-hour CSV | 112072477 | `194f3ee7d110d04389751602132899172cdd8b7ca73c07d6e9009ddac066b2a1` |
| JPL equipment configuration | 5991 | `0a8c9de3c972995dd323e3c2a976bff8511b795553f3926b60251b5418d6140d` |

Each ACN receipt identifies the query URL, retrieval time, page count or row count, byte size and compressed-file hash. The companion index hashes decompressed response bytes for repeat downloads with different gzip headers. [Download records](data_provenance.json) · [Decompressed page hashes](acn_payload_hashes.json)

## Reacquisition

Register with Caltech and set `ACN_API_TOKEN` in the calling environment. The downloader uses the registered token as the HTTP Basic username with an empty password. Files and receipts go under `runs/data/`. The input check reports the relative name of any changed observation. The offline audit uses the included exact certificates and aggregate results.

```sh
python src/real_trace_replay/exp6_real_trace/download.py
python src/real_trace_replay/check_inputs.py
python src/real_trace_replay/exp6_real_trace/run.py
python src/real_trace_replay/exp6b_congested_real_trace/run.py
```

Synthetic fleet experiments that require only grid shapes can use `download.py --grid-only`. [Dispatch and replay commands](../docs/REPRODUCTION.md#run-the-full-dispatch-and-replay-experiments)
