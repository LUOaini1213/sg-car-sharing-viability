"""Download the public datasets and rebuild data/*.csv (needs internet; not run in CI).

Usage: python scripts/fetch_public_data.py --raw-dir <folder for raw downloads>
No API key is used: SingStat Table Builder and data.gov.sg open endpoints only.
Raw files stay outside the repository; only small derived tables and their provenance
(dataset id, last-updated stamp, SHA-256 of the raw file) are committed.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from carshare import geo  # noqa: E402

DATA = ROOT / "data"
SINGSTAT = {
    "ghs2025_mode_to_work": "C020139",
    "ghs2025_household_size": "C020144",
}
DATAGOV = {
    "pa2019": ("d_4765db0e87b9c86336792efe8a1f7a66", "geojson"),
    "busstop": ("d_3f172c6feb3f4f92a2f47d93eed2908a", "geojson"),
    "mrtexit": ("d_b39d3a0871985372d7e1637193335da5", "geojson"),
    "hdbcp": ("d_23f946fa557947f93a8043bbef41dd09", "csv"),
}


def _get(url: str) -> bytes:
    for _ in range(8):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sg-open-data-client", "Accept": "*/*"})
            return urllib.request.urlopen(req, timeout=120).read()
        except Exception as exc:  # data.gov.sg rate-limits anonymous calls
            if "429" not in str(exc):
                raise
            time.sleep(15)
    raise RuntimeError(f"rate-limited: {url}")


def fetch(raw: Path) -> dict:
    prov = {}
    for name, tid in SINGSTAT.items():
        f = raw / f"tb_{tid}.json"
        if not f.exists():
            f.write_bytes(_get(f"https://tablebuilder.singstat.gov.sg/api/table/tabledata/{tid}?limit=3000"))
        d = json.loads(f.read_text(encoding="utf-8"))["Data"]
        prov[name] = {"publisher": "Singapore Department of Statistics", "table_id": tid, "title": d["title"],
                      "survey": d["tableType"], "data_last_updated": d["dataLastUpdated"],
                      "url": f"https://tablebuilder.singstat.gov.sg/table/CT/{tid}"}
    for name, (did, ext) in DATAGOV.items():
        f = raw / f"{name}.{ext}"
        if not f.exists():
            url = json.loads(_get(f"https://api-open.data.gov.sg/v1/public/api/datasets/{did}/poll-download"))["data"]["url"]
            f.write_bytes(_get(url))
            time.sleep(12)
        meta_f = raw / f"{name}.meta.json"
        if not meta_f.exists():
            meta_f.write_bytes(_get(f"https://api-production.data.gov.sg/v2/public/api/datasets/{did}/metadata"))
            time.sleep(12)
        m = json.loads(meta_f.read_text(encoding="utf-8"))["data"]
        prov[name] = {"publisher": m.get("managedBy"), "dataset_id": did, "title": m.get("name"),
                      "data_last_updated": m.get("lastUpdatedAt"),
                      "url": f"https://data.gov.sg/datasets/{did}/view",
                      "raw_sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    return prov


def _num(v: str) -> int:
    v = v.strip()
    return 0 if v in ("-", "", "na") else int(float(v))


def table_to_csv(raw: Path, tid: str, out: Path) -> None:
    rows = json.loads((raw / f"tb_{tid}.json").read_text(encoding="utf-8"))["Data"]["row"]
    keys = [c["key"] for c in rows[0]["columns"]]
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["planning_area"] + keys)
        for r in rows:
            vals = {c["key"]: c["value"] for c in r["columns"]}
            w.writerow([r["rowText"].strip()] + [_num(vals.get(k, "0")) for k in keys])


# Two exits in the December 2026 file carry a station code where the name should be.
STATION_CODES = {"CC9": "PAYA LEBAR", "DT18": "TELOK AYER"}


def station_counts(names: set[str]) -> tuple[int, int]:
    """(stations, stations with an MRT line). An MRT/LRT interchange is listed once per system; count it once."""
    base = {}
    for name in names:
        key = STATION_CODES.get(name, name)
        lrt = key.endswith(" LRT STATION")
        key = key.removesuffix(" LRT STATION").removesuffix(" MRT STATION")
        base[key] = base.get(key, False) or not lrt
    return len(base), sum(base.values())


def access_counts(raw: Path, out: Path) -> None:
    areas = json.loads((raw / "pa2019.geojson").read_text(encoding="utf-8"))["features"]

    def locate(lon, lat):
        for a in areas:
            if geo.point_in_geometry(lon, lat, a["geometry"]):
                return a["properties"]["PLN_AREA_N"]
        return None

    stats = {a["properties"]["PLN_AREA_N"]: {"area_km2": geo.geometry_area_km2(a["geometry"]), "bus_stops": 0,
                                           "stations": set(), "hdb_car_parks": 0} for a in areas}
    for f in json.loads((raw / "busstop.geojson").read_text(encoding="utf-8"))["features"]:
        pa = locate(*f["geometry"]["coordinates"][:2])
        if pa:
            stats[pa]["bus_stops"] += 1
    for f in json.loads((raw / "mrtexit.geojson").read_text(encoding="utf-8"))["features"]:
        pa = locate(*f["geometry"]["coordinates"][:2])
        if pa:
            stats[pa]["stations"].add(f["properties"]["STATION_NA"].strip())
    with (raw / "hdbcp.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            lat, lon = geo.svy21_to_wgs84(float(r["y_coord"]), float(r["x_coord"]))
            pa = locate(lon, lat)
            if pa:
                stats[pa]["hdb_car_parks"] += 1
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["planning_area", "area_km2", "bus_stops", "rail_stations", "mrt_stations", "hdb_car_parks"])
        for pa in sorted(stats):
            s = stats[pa]
            w.writerow([pa.title(), f"{s['area_km2']:.3f}", s["bus_stops"], *station_counts(s["stations"]), s["hdb_car_parks"]])


def main(argv: list[str]) -> int:
    raw = Path(argv[argv.index("--raw-dir") + 1])
    raw.mkdir(parents=True, exist_ok=True)
    prov = fetch(raw)
    for name, tid in SINGSTAT.items():
        table_to_csv(raw, tid, DATA / f"{name}.csv")
    access_counts(raw, DATA / "pa_access_counts.csv")
    # raw files are cached between runs, so the date is that of the newest download, not a constant
    newest = max(f.stat().st_mtime for f in raw.iterdir() if f.is_file())
    prov["retrieved"] = dt.date.fromtimestamp(newest).isoformat()
    (DATA / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
