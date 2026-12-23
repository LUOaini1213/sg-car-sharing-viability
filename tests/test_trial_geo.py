"""Hand-checked scoring, sensitivity and geometry."""
import json

import numpy as np
import pytest

from carshare import geo, run, trial
from scripts import fetch_public_data as fetch

ROOT = run.ROOT
CFG = run.load("trial.yaml")


# ------------------------------------------------------------------ indicators and scoring

def toy_tables():
    mode = {"A": {"Total": 1000, "Public Bus Only": 100, "Rail (MRT/LRT) Only": 200,
                  "Rail (MRT/LRT) & Public Bus Only": 300,
                  "Combination of Rail (MRT/LRT) and/or Public Bus, with Other Modes": 50, "Car Only": 150},
            "Total": {"Total": 1}, "Others": {"Total": 1}}
    size = {"A": {"Total": 500, "5 Persons": 50, "6 or More Persons": 25}, "Total": {"Total": 1}, "Others": {"Total": 1}}
    access = {"A": {"area_km2": 2.0, "rail_stations": 4, "mrt_stations": 1, "bus_stops": 30, "hdb_car_parks": 10},
              "Total": {"area_km2": 1, "rail_stations": 0, "bus_stops": 0, "hdb_car_parks": 0},
              "B": {"area_km2": 1, "rail_stations": 0, "bus_stops": 0, "hdb_car_parks": 0}}
    return mode, size, access


def test_indicators_hand_worked():
    ind = trial.indicators(*toy_tables())
    assert list(ind) == ["A"]                      # Total and Others dropped; B has no household data
    a = ind["A"]
    assert a["transit_commute_share"] == pytest.approx(0.65)     # (100 + 200 + 300 + 50) / 1000
    assert a["car_commute_share"] == pytest.approx(0.15)
    assert a["large_household_share"] == pytest.approx(0.15)     # (50 + 25) / 500
    assert a["households"] == 500
    assert a["rail_station_density"] == pytest.approx(2.0)       # 4 / 2 km2
    mrt_only = trial.indicators(*toy_tables(), stations="mrt_stations")["A"]
    assert mrt_only["rail_station_density"] == pytest.approx(0.5)   # 1 / 2 km2
    assert a["bus_stop_density"] == pytest.approx(15.0)
    assert a["hdb_car_parks_per_1000_households"] == pytest.approx(20.0)   # 10 / 500 x 1000


def test_normalise_hand_worked():
    assert trial.normalise(np.array([1.0, 3.0, 5.0]), "minmax").tolist() == [0.0, 0.5, 1.0]
    assert trial.normalise(np.array([2.0, 2.0]), "minmax").tolist() == [0.0, 0.0]
    assert trial.normalise(np.array([10.0, 30.0, 20.0]), "rank").tolist() == [0.0, 1.0, 0.5]
    # ties share the average rank: ranks 0 and 1 -> 0.5 each, divided by (n - 1) = 2
    assert trial.normalise(np.array([1.0, 1.0, 3.0]), "rank").tolist() == [0.25, 0.25, 1.0]
    # an outlier does not compress the others under rank normalisation
    assert trial.normalise(np.array([1.0, 2.0, 1000.0]), "rank").tolist() == [0.0, 0.5, 1.0]
    with pytest.raises(ValueError):
        trial.normalise(np.array([1.0]), "zscore")


def test_weighted_scores_and_ranks_hand_worked():
    m = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    s = trial.weighted_scores(m, np.array([3.0, 1.0]))          # weights normalise to 0.75 / 0.25
    assert s.tolist() == pytest.approx([0.75, 0.25, 0.5])
    assert trial.ranks_from_scores(s).tolist() == [1, 3, 2]
    assert trial.ranks_from_scores(np.array([0.5, 0.5, 0.9])).tolist() == [2, 3, 1]   # ties keep input order
    # a zero weight removes the indicator
    assert trial.weighted_scores(m, np.array([1.0, 0.0])).tolist() == pytest.approx([1.0, 0.0, 0.5])


def test_weight_sensitivity_dominance():
    # area 0 is best on everything, area 2 worst on everything
    m = np.array([[1.0, 1.0, 1.0], [0.5, 0.2, 0.7], [0.0, 0.0, 0.0], [0.4, 0.6, 0.1]])
    s = trial.weight_sensitivity(m, draws=400, seed=1, top_n=1)
    assert s["top_share"].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert s["rank_p50"][0] == 1 and s["rank_p5"][2] == 4 and s["rank_p95"][2] == 4
    s2 = trial.weight_sensitivity(m, draws=400, seed=1, top_n=2)
    assert s2["top_share"][0] == 1.0 and s2["top_share"][2] == 0.0
    assert s2["top_share"][1] + s2["top_share"][3] == pytest.approx(1.0)
    assert 0 < s2["top_share"][1] < 1                 # the middle two swap with the weights
    again = trial.weight_sensitivity(m, draws=400, seed=1, top_n=2)
    assert again["top_share"].tolist() == s2["top_share"].tolist()


# ------------------------------------------------------------------ the real tables

@pytest.fixture(scope="module")
def result():
    return trial.run(CFG, ROOT / "data")


def test_real_data_indicators_hand_checked(result):
    amk = next(r for r in result["areas"] if r["planning_area"] == "Ang Mo Kio")["indicators"]
    # GHS 2025: 10,800 + 13,700 + 32,300 + 500 = 57,300 of 84,900 employed residents
    assert amk["transit_commute_share"] == pytest.approx(57300 / 84900)
    assert amk["car_commute_share"] == pytest.approx(14900 / 84900)
    # 5,100 + 3,000 of 61,900 households
    assert amk["large_household_share"] == pytest.approx(8100 / 61900)
    assert amk["rail_station_density"] == pytest.approx(4 / 13.943)


def test_real_data_structure(result):
    names = [r["planning_area"] for r in result["areas"]]
    assert result["n_areas"] == len(names) == len(set(names))
    assert "Total" not in names and "Others" not in names
    n = len(names)
    for key in CFG["presets"]:
        assert sorted(r["rank"][key] for r in result["areas"]) == list(range(1, n + 1))
        top = result["presets"][key]["top"]
        assert len(top) == result["top_n"]
        assert [next(r for r in result["areas"] if r["rank"][key] == i)["planning_area"]
                for i in range(1, result["top_n"] + 1)] == top
    assert sum(r["top_share"] for r in result["areas"]) == pytest.approx(result["top_n"], abs=1e-6)
    # an area is "stable" only if it passes in every scoring variant, not just the main one
    passes = {r["planning_area"]: [s >= 0.5 for s in r["top_share_by_variant"].values()] for r in result["areas"]}
    assert all(len(p) == result["n_variants"] == 4 for p in passes.values())
    assert result["robust_shortlist"] == [a for a, p in passes.items() if all(p)] == ["Choa Chu Kang"]
    assert result["shortlist_in_some_variants"] == [a for a, p in passes.items() if any(p) and not all(p)]
    for r in result["areas"]:
        assert r["top_share_by_variant"]["rank_mrt_lrt"] == r["top_share"]      # the main scoring is one of them
        assert r["rank_p5"] <= r["rank_p50"] <= r["rank_p95"]
        assert r["small_sample"] == (r["indicators"]["households"] < CFG["small_sample_households"])
        assert 0 <= r["leave_one_out_top_count"] <= result["n_indicators"]


def test_variants_change_scaling_and_station_definition(result):
    tables = tuple(trial.read_table(ROOT / "data" / f"{n}.csv")
                   for n in ("ghs2025_mode_to_work", "ghs2025_household_size", "pa_access_counts"))
    by_area = {r["planning_area"]: r["top_share_by_variant"] for r in result["areas"]}
    names = list(CFG["indicators"])
    sens = CFG["sensitivity"]
    for key, method, column in (("minmax_mrt_lrt", "minmax", "rail_stations"), ("rank_mrt", "rank", "mrt_stations")):
        areas, m = trial.score_matrix(trial.indicators(*tables, stations=column), names, method)
        share = trial.weight_sensitivity(m, sens["draws"], sens["seed"], CFG["top_n"])["top_share"]
        assert {a: by_area[a][key] for a in areas} == pytest.approx(dict(zip(areas, share)))
    # 13 of Sengkang's 15 stations are LRT stops, so its place depends on counting them
    assert by_area["Sengkang"]["rank_mrt_lrt"] > 0.5 > by_area["Sengkang"]["rank_mrt"]


def test_station_counts_merge_interchanges():
    names = {"CHOA CHU KANG MRT STATION", "CHOA CHU KANG LRT STATION", "SOUTH VIEW LRT STATION", "YEW TEE MRT STATION"}
    assert fetch.station_counts(names) == (3, 2)
    assert fetch.station_counts({"CC9", "PAYA LEBAR MRT STATION", "NE18"}) == (2, 2)
    assert fetch.station_counts(set()) == (0, 0)
    access = trial.read_table(ROOT / "data" / "pa_access_counts.csv")
    assert [(access[a]["rail_stations"], access[a]["mrt_stations"]) for a in
            ("Choa Chu Kang", "Bukit Panjang", "Punggol", "Sengkang", "Bishan")] == [(7, 3), (10, 3), (16, 2), (15, 2), (4, 4)]


def test_retrieved_date_follows_the_raw_files(tmp_path, monkeypatch):
    import datetime as dt
    import os
    raw = tmp_path / "raw"
    raw.mkdir()
    f = raw / "x.json"
    f.write_text("{}", encoding="utf-8")
    stamp = dt.datetime(2027, 3, 4, 12).timestamp()
    os.utime(f, (stamp, stamp))
    monkeypatch.setattr(fetch, "DATA", tmp_path)
    monkeypatch.setattr(fetch, "fetch", lambda raw: {})
    monkeypatch.setattr(fetch, "table_to_csv", lambda *a: None)
    monkeypatch.setattr(fetch, "access_counts", lambda *a: None)
    assert fetch.main(["--raw-dir", str(raw)]) == 0
    assert json.loads((tmp_path / "provenance.json").read_text(encoding="utf-8"))["retrieved"] == "2027-03-04"


def test_car_lite_mapping(result):
    listed = {r["planning_area"] for r in result["car_lite_ranked"]}
    mapped = set(CFG["car_lite_precincts"].values())
    assert listed | set(result["car_lite_areas_without_household_data"]) == mapped
    assert result["car_lite_areas_without_household_data"] == ["Marina South"]
    assert sum(len(r["precincts"]) for r in result["car_lite_ranked"]) + 1 == len(CFG["car_lite_precincts"]) == 16
    medians = [r["rank_p50"] for r in result["car_lite_ranked"]]
    assert medians == sorted(medians)
    woodlands = next(r for r in result["car_lite_ranked"] if r["planning_area"] == "Woodlands")
    assert woodlands["precincts"] == ["Woodlands North", "Woodlands Central"]


def test_zero_weight_indicator_is_ignored(result):
    # adoption-led gives car commuting no weight: changing that column must not change its ranking
    cfg = json.loads(json.dumps(CFG))
    names = list(cfg["indicators"])
    ind = {r["planning_area"]: dict(r["indicators"]) for r in result["areas"]}
    areas, m = trial.score_matrix(ind, names, "rank")
    w = np.array([cfg["presets"]["adoption_led"]["weights"][n] for n in names], dtype=float)
    before = trial.ranks_from_scores(trial.weighted_scores(m, w))
    m2 = m.copy()
    m2[:, names.index("car_commute_share")] = m2[::-1, names.index("car_commute_share")]
    assert trial.ranks_from_scores(trial.weighted_scores(m2, w)).tolist() == before.tolist()
    assert [areas[i] for i in np.argsort(before)][:5] == result["presets"]["adoption_led"]["top"]


# ------------------------------------------------------------------ geometry

SQUARE = {"type": "Polygon", "coordinates": [[[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]],
                                             [[1, 1], [2, 1], [2, 2], [1, 2], [1, 1]]]}
MULTI = {"type": "MultiPolygon", "coordinates": [SQUARE["coordinates"], [[[10, 10], [11, 10], [11, 11], [10, 11], [10, 10]]]]}


def test_point_in_geometry():
    assert geo.point_in_geometry(3, 3, SQUARE)
    assert not geo.point_in_geometry(1.5, 1.5, SQUARE)        # in the hole
    assert not geo.point_in_geometry(5, 3, SQUARE)
    assert not geo.point_in_geometry(-1, 2, SQUARE)
    assert geo.point_in_geometry(10.5, 10.5, MULTI)
    assert geo.point_in_geometry(0.5, 3.5, MULTI)
    assert not geo.point_in_geometry(1.5, 1.5, MULTI)
    assert not geo.point_in_geometry(7, 7, MULTI)
    with pytest.raises(ValueError):
        geo.point_in_geometry(0, 0, {"type": "Point", "coordinates": [0, 0]})
    # concave L-shape: the notch is outside
    ell = [[0, 0], [3, 0], [3, 1], [1, 1], [1, 3], [0, 3]]
    assert geo.point_in_ring(0.5, 2.5, ell) and geo.point_in_ring(2.5, 0.5, ell)
    assert not geo.point_in_ring(2, 2, ell)


def test_area_km2():
    # 0.01 degree square at the equator: 1.1132 km x 1.10574 km = 1.2309 km2
    ring = [[103.80, 0.0], [103.81, 0.0], [103.81, 0.01], [103.80, 0.01], [103.80, 0.0]]
    assert geo.geometry_area_km2({"type": "Polygon", "coordinates": [ring]}) == pytest.approx(1.2309, rel=1e-3)
    hole = [[103.802, 0.002], [103.807, 0.002], [103.807, 0.007], [103.802, 0.007], [103.802, 0.002]]
    with_hole = geo.geometry_area_km2({"type": "Polygon", "coordinates": [ring, hole]})
    assert with_hole == pytest.approx(1.2309 * 0.75, rel=1e-3)      # the hole is a quarter of the square
    assert geo.geometry_area_km2({"type": "MultiPolygon", "coordinates": [[ring], [ring]]}) == pytest.approx(2 * 1.2309, rel=1e-3)


def test_svy21_conversion():
    lat, lon = geo.svy21_to_wgs84(38744.572, 28001.642)             # the projection origin
    assert lat == pytest.approx(1.366666, abs=1e-7) and lon == pytest.approx(103.833333, abs=1e-7)
    # 1,000 m north is 1000 / 110,574 degrees of latitude; 1,000 m east is 1000 / (111,320 cos 1.3667)
    lat_n, lon_n = geo.svy21_to_wgs84(39744.572, 28001.642)
    assert lat_n - lat == pytest.approx(1000 / 110574, rel=1e-3) and lon_n == pytest.approx(lon, abs=1e-9)
    lat_e, lon_e = geo.svy21_to_wgs84(38744.572, 29001.642)
    assert lon_e - lon == pytest.approx(1000 / 111290, rel=1e-3) and lat_e == pytest.approx(lat, abs=1e-6)
    # Albert Centre car park (HDB table x 30314.79, y 31490.49) is at about 1.3011 N, 103.8541 E
    lat_a, lon_a = geo.svy21_to_wgs84(31490.4942, 30314.7936)
    assert lat_a == pytest.approx(1.3011, abs=5e-4) and lon_a == pytest.approx(103.8541, abs=5e-4)


# ------------------------------------------------------------------ data build (offline, synthetic raw files)

def test_table_to_csv_and_access_counts(tmp_path):
    table = {"Data": {"row": [
        {"rowText": "Total", "columns": [{"key": "Total", "value": "300"}, {"key": "Car Only", "value": "100"}]},
        {"rowText": " Alpha ", "columns": [{"key": "Total", "value": "200"}, {"key": "Car Only", "value": "-"}]}]}}
    (tmp_path / "tb_X.json").write_text(json.dumps(table), encoding="utf-8")
    out = tmp_path / "t.csv"
    fetch.table_to_csv(tmp_path, "X", out)
    assert out.read_text(encoding="utf-8").splitlines() == ["planning_area,Total,Car Only", "Total,300,100", "Alpha,200,0"]

    def square(x0, y0, name):
        return {"type": "Feature", "properties": {"PLN_AREA_N": name},
                "geometry": {"type": "Polygon", "coordinates": [[[x0, y0], [x0 + .01, y0], [x0 + .01, y0 + .01], [x0, y0 + .01], [x0, y0]]]}}

    def pt(x, y, **props):
        return {"type": "Feature", "properties": props, "geometry": {"type": "Point", "coordinates": [x, y, 0.0]}}

    lat0, lon0 = geo.svy21_to_wgs84(38744.572, 28001.642)
    (tmp_path / "pa2019.geojson").write_text(json.dumps({"features": [
        square(lon0 - .005, lat0 - .005, "ALPHA BETA"), square(lon0 + .02, lat0, "GAMMA")]}), encoding="utf-8")
    (tmp_path / "busstop.geojson").write_text(json.dumps({"features": [
        pt(lon0, lat0), pt(lon0 + .001, lat0), pt(lon0 + .025, lat0 + .005), pt(lon0 + 1, lat0)]}), encoding="utf-8")
    (tmp_path / "mrtexit.geojson").write_text(json.dumps({"features": [
        pt(lon0, lat0, STATION_NA="ONE MRT STATION"), pt(lon0 + .001, lat0, STATION_NA="ONE MRT STATION"),
        pt(lon0 - .001, lat0, STATION_NA="TWO MRT STATION")]}), encoding="utf-8")
    (tmp_path / "hdbcp.csv").write_text("car_park_no,x_coord,y_coord\nA1,28001.642,38744.572\nA2,28101.642,38744.572\n",
                                        encoding="utf-8")
    acc = tmp_path / "acc.csv"
    fetch.access_counts(tmp_path, acc)
    rows = trial.read_table(acc)
    # two bus stops inside Alpha Beta, one in Gamma, one outside both; two exits of one station count once
    assert rows["Alpha Beta"]["bus_stops"] == 2 and rows["Gamma"]["bus_stops"] == 1
    assert rows["Alpha Beta"]["rail_stations"] == 2 and rows["Gamma"]["rail_stations"] == 0
    assert rows["Alpha Beta"]["hdb_car_parks"] == 2 and rows["Gamma"]["hdb_car_parks"] == 0
    assert rows["Alpha Beta"]["area_km2"] == pytest.approx(1.2306, rel=2e-3)


def test_committed_data_matches_provenance():
    prov = json.loads((ROOT / "data" / "provenance.json").read_text(encoding="utf-8"))
    assert prov["ghs2025_mode_to_work"]["survey"] == "General Household Survey 2025"
    assert prov["pa2019"]["title"].startswith("Master Plan 2019 Planning Area Boundary")
    mode = trial.read_table(ROOT / "data" / "ghs2025_mode_to_work.csv")
    assert mode["Total"]["Total"] == 2356000 and mode["Total"]["Car Only"] == 499000
    access = trial.read_table(ROOT / "data" / "pa_access_counts.csv")
    assert len(access) == 55
    # the boundary file's own attribute gives Bedok as 21,733,967 m2
    assert access["Bedok"]["area_km2"] == pytest.approx(21.734, abs=0.01)
    assert 700 < sum(a["area_km2"] for a in access.values()) < 800


def test_leave_one_out_counts_hand_recomputed(result):
    names = list(CFG["indicators"])
    ind = {r["planning_area"]: r["indicators"] for r in result["areas"]}
    areas, m = trial.score_matrix(ind, names, CFG["normalisation"])
    counts = dict.fromkeys(areas, 0)
    for j in range(len(names)):
        w = np.array([0.0 if k == j else 1.0 for k in range(len(names))])
        for a, rk in zip(areas, trial.ranks_from_scores(trial.weighted_scores(m, w))):
            counts[a] += int(rk <= CFG["top_n"])
    assert {r["planning_area"]: r["leave_one_out_top_count"] for r in result["areas"]} == counts
    # dropping an indicator changes the top five for at least one area
    assert any(0 < c < len(names) for c in counts.values())


def test_svy21_east_offset_precise():
    # nu = a / sqrt(1 - e2 sin^2(lat0)); 1,000 m east = 1000 / (nu cos lat0) radians of longitude
    import math
    a, f = 6378137.0, 1 / 298.257223563
    e2 = 2 * f - f * f
    lat0 = math.radians(1.366666)
    nu = a / math.sqrt(1 - e2 * math.sin(lat0) ** 2)
    expected = math.degrees(1000 / (nu * math.cos(lat0)))
    _, lon0 = geo.svy21_to_wgs84(38744.572, 28001.642)
    _, lon_e = geo.svy21_to_wgs84(38744.572, 29001.642)
    assert lon_e - lon0 == pytest.approx(expected, rel=1e-6)
