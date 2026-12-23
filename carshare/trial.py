"""Rank planning areas as candidate trial sites, with sensitivity to the weights."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

TRANSIT_COLUMNS = ["Public Bus Only", "Rail (MRT/LRT) Only", "Rail (MRT/LRT) & Public Bus Only",
                   "Combination of Rail (MRT/LRT) and/or Public Bus, with Other Modes"]
LARGE_COLUMNS = ["5 Persons", "6 or More Persons"]
NOT_AREAS = {"Total", "Others"}


def read_table(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return {r["planning_area"]: {k: float(v) for k, v in r.items() if k != "planning_area"}
                for r in csv.DictReader(fh)}


def indicators(mode: dict, size: dict, access: dict, stations: str = "rail_stations") -> dict:
    """Indicator values for every planning area present in all three tables."""
    out = {}
    for area in sorted(set(mode) & set(size) & set(access) - NOT_AREAS):
        m, s, a = mode[area], size[area], access[area]
        if m["Total"] <= 0 or s["Total"] <= 0:
            continue
        out[area] = {
            "transit_commute_share": sum(m[c] for c in TRANSIT_COLUMNS) / m["Total"],
            "car_commute_share": m["Car Only"] / m["Total"],
            "large_household_share": sum(s[c] for c in LARGE_COLUMNS) / s["Total"],
            "households": s["Total"],
            "rail_station_density": a[stations] / a["area_km2"],
            "bus_stop_density": a["bus_stops"] / a["area_km2"],
            "hdb_car_parks_per_1000_households": a["hdb_car_parks"] / s["Total"] * 1000.0,
        }
    return out


def normalise(values: np.ndarray, method: str) -> np.ndarray:
    """Scale one indicator to 0..1 across areas (higher raw value = higher score)."""
    v = np.asarray(values, dtype=float)
    if method == "minmax":
        span = v.max() - v.min()
        return np.zeros_like(v) if span == 0 else (v - v.min()) / span
    if method == "rank":
        # average rank for ties, scaled so the lowest is 0 and the highest is 1
        order = v.argsort(kind="stable")
        ranks = np.empty(len(v))
        ranks[order] = np.arange(len(v), dtype=float)
        for val in np.unique(v):
            tie = v == val
            ranks[tie] = ranks[tie].mean()
        return ranks / (len(v) - 1) if len(v) > 1 else np.zeros_like(v)
    raise ValueError(method)


def score_matrix(ind: dict, names: list[str], method: str) -> tuple[list[str], np.ndarray]:
    areas = sorted(ind)
    cols = [normalise(np.array([ind[a][n] for a in areas]), method) for n in names]
    return areas, np.column_stack(cols)


def weighted_scores(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    return matrix @ (w / w.sum())


def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """Rank 1 = highest score; ties broken by position (areas are in alphabetical order)."""
    order = (-scores).argsort(kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def weight_sensitivity(matrix: np.ndarray, draws: int, seed: int, top_n: int) -> dict:
    """Random weights (uniform on the simplex): how often each area lands in the top n."""
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(matrix.shape[1]), size=draws)
    scores = w @ matrix.T                       # draws x areas
    order = (-scores).argsort(axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(draws)[:, None]
    ranks[rows, order] = np.arange(1, matrix.shape[0] + 1)[None, :]
    return {"top_share": (ranks <= top_n).mean(axis=0),
            "rank_p5": np.percentile(ranks, 5, axis=0),
            "rank_p50": np.percentile(ranks, 50, axis=0),
            "rank_p95": np.percentile(ranks, 95, axis=0)}


# Scoring choices that are as defensible as the main one: how indicators are scaled, and whether an
# LRT stop counts as a rail station.
VARIANTS = {"rank_mrt_lrt": ("rank", "rail_stations"), "minmax_mrt_lrt": ("minmax", "rail_stations"),
            "rank_mrt": ("rank", "mrt_stations"), "minmax_mrt": ("minmax", "mrt_stations")}


def variant_top_shares(tables: tuple, names: list[str], draws: int, seed: int, top_n: int) -> dict:
    """Top-n share under the same random weights for each scoring variant: variant -> area -> share."""
    out = {}
    for key, (method, stations) in VARIANTS.items():
        areas, matrix = score_matrix(indicators(*tables, stations=stations), names, method)
        share = weight_sensitivity(matrix, draws, seed, top_n)["top_share"]
        out[key] = {a: float(s) for a, s in zip(areas, share)}
    return out


def run(cfg: dict, data_dir: Path) -> dict:
    mode = read_table(data_dir / "ghs2025_mode_to_work.csv")
    size = read_table(data_dir / "ghs2025_household_size.csv")
    access = read_table(data_dir / "pa_access_counts.csv")
    ind = indicators(mode, size, access)
    names = list(cfg["indicators"])
    areas, matrix = score_matrix(ind, names, cfg["normalisation"])
    top_n = cfg["top_n"]

    preset_ranks, preset_scores = {}, {}
    for key, preset in cfg["presets"].items():
        s = weighted_scores(matrix, np.array([preset["weights"][n] for n in names]))
        preset_scores[key], preset_ranks[key] = s, ranks_from_scores(s)
    sens = weight_sensitivity(matrix, cfg["sensitivity"]["draws"], cfg["sensitivity"]["seed"], top_n)

    variants = variant_top_shares((mode, size, access), names, cfg["sensitivity"]["draws"],
                                  cfg["sensitivity"]["seed"], top_n)

    other = "minmax" if cfg["normalisation"] == "rank" else "rank"
    _, alt = score_matrix(ind, names, other)
    alt_rank = ranks_from_scores(weighted_scores(alt, np.ones(len(names))))

    # leave-one-indicator-out under equal weights
    loo_top = np.zeros(len(areas))
    for j in range(len(names)):
        w = np.ones(len(names))
        w[j] = 0.0
        loo_top += ranks_from_scores(weighted_scores(matrix, w)) <= top_n

    lite = {}
    for precinct, area in cfg["car_lite_precincts"].items():
        lite.setdefault(area, []).append(precinct)

    rows = []
    for i, a in enumerate(areas):
        rows.append({
            "planning_area": a,
            "indicators": ind[a],
            "small_sample": bool(ind[a]["households"] < cfg["small_sample_households"]),
            "car_lite_precincts": lite.get(a, []),
            "score": {k: float(preset_scores[k][i]) for k in cfg["presets"]},
            "rank": {k: int(preset_ranks[k][i]) for k in cfg["presets"]},
            "rank_other_normalisation": int(alt_rank[i]),
            "top_share": float(sens["top_share"][i]),
            "top_share_by_variant": {k: v[a] for k, v in variants.items()},
            "rank_p5": float(sens["rank_p5"][i]),
            "rank_p50": float(sens["rank_p50"][i]),
            "rank_p95": float(sens["rank_p95"][i]),
            "leave_one_out_top_count": int(loo_top[i]),
        })
    rows.sort(key=lambda r: (-r["top_share"], r["rank"]["balanced"]))

    robust = [r["planning_area"] for r in rows if min(r["top_share_by_variant"].values()) >= 0.5]
    some = [r["planning_area"] for r in rows
            if max(r["top_share_by_variant"].values()) >= 0.5 and r["planning_area"] not in robust]
    lite_rows = sorted((r for r in rows if r["car_lite_precincts"]), key=lambda r: (r["rank_p50"], -r["top_share"]))
    unscored = sorted(set(cfg["car_lite_precincts"].values()) - set(areas))
    return {
        "survey": "General Household Survey 2025",
        "n_areas": len(areas),
        "n_indicators": len(names),
        "top_n": top_n,
        "normalisation": cfg["normalisation"],
        "other_normalisation": other,
        "sensitivity_draws": cfg["sensitivity"]["draws"],
        "small_sample_households": cfg["small_sample_households"],
        "presets": {k: {"label": p["label"], "top": [areas[i] for i in (-preset_scores[k]).argsort(kind="stable")[:top_n]]}
                    for k, p in cfg["presets"].items()},
        "n_variants": len(VARIANTS),
        "robust_shortlist": robust,
        "shortlist_in_some_variants": some,
        "car_lite_ranked": [{"planning_area": r["planning_area"], "precincts": r["car_lite_precincts"],
                             "rank_p50": r["rank_p50"], "rank_p5": r["rank_p5"], "rank_p95": r["rank_p95"],
                             "top_share": r["top_share"], "small_sample": r["small_sample"]} for r in lite_rows],
        "car_lite_areas_without_household_data": unscored,
        "n_car_lite_precincts": len(cfg["car_lite_precincts"]),
        "areas": rows,
    }
