"""Run every model and write results/*.json. Usage: python -m carshare.run"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from carshare import economics as eco
from carshare import trial

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "inputs"
RESULTS = ROOT / "results"
PARAM_KEYS = ["omv", "ves_rebate", "price_per_hour", "price_per_km", "platform_fee_per_booking",
              "km_per_rented_hour", "avg_booking_hours", "energy_per_100km", "energy_discount",
              "maintenance_per_km", "cleaning_per_booking", "relocation_per_booking", "payment_fee_rate",
              "lots_per_car", "parking_per_lot_month", "insurance_per_year", "tech_per_year",
              "overhead_per_year", "dealer_margin", "hold_years", "finance_rate"]


def load(name: str) -> dict:
    return yaml.safe_load((INPUTS / name).read_text(encoding="utf-8"))


def tax_table(costs: dict) -> dict:
    t = {k: v["value"] for k, v in costs["tax"].items()}
    t["arf_tiers"] = [(u, r) for u, r in t["arf_tiers"]]
    t["parf_schedule"] = [(a, s) for a, s in t["parf_schedule"]]
    t["eeai_cap"] = t["eeai_cap_2026"]
    return t


def base_params(costs: dict, key: str) -> dict:
    """Flat parameter dict at base values for one operator-owned modality."""
    m = costs["modalities"][key]
    p = {k: float(m[k]["base"]) for k in PARAM_KEYS}
    p["powertrain"] = m["powertrain"]
    p["eeai"] = bool(m["eeai"])
    p["size"] = float(m["engine_cc"]["base"] if m["powertrain"] == "petrol" else m["power_kw"]["base"])
    p["coe"] = float(costs["coe"]["cat_a_latest"]["value"])
    p["energy_price"] = (float(costs["fuel"]["ron95_pump_price"]["value"]) if m["powertrain"] == "petrol"
                         else float(m["energy_price"]["base"]))
    return p


def swept(costs: dict, key: str) -> dict:
    """Assumptions with a low/high range: name -> (low, base, high)."""
    m = costs["modalities"][key]
    return {k: (float(v["low"]), float(v["base"]), float(v["high"]))
            for k, v in m.items() if isinstance(v, dict) and "low" in v}


def monte_carlo(costs: dict, key: str, tax: dict) -> dict:
    mc = costs["monte_carlo"]
    rng = np.random.default_rng(mc["seed"])
    n = mc["draws"]
    p = base_params(costs, key)
    for name, (lo, base, hi) in swept(costs, key).items():
        p[name] = rng.triangular(lo, base, hi, size=n)
    p["coe"] = rng.uniform(costs["coe"]["cat_a_12m_min"]["value"], costs["coe"]["cat_a_12m_max"]["value"], size=n)
    be = eco.breakeven(p, tax)
    hours = be["breakeven_hours"]
    revenue = be["breakeven_revenue_per_car_day"]
    feasible = hours <= eco.HOURS_PER_DAY

    def pct(x, q):
        return float(np.percentile(x, q))

    return {
        "draws": n,
        "breakeven_hours": {f"p{q}": pct(hours, q) for q in (10, 50, 90)},
        "breakeven_utilisation": {f"p{q}": pct(hours, q) / eco.HOURS_PER_DAY for q in (10, 50, 90)},
        "breakeven_revenue_per_car_day": {f"p{q}": pct(revenue, q) for q in (10, 50, 90)},
        "fixed_per_day": {f"p{q}": pct(be["fixed_per_day"], q) for q in (10, 50, 90)},
        "share_needing_over_24h": float(1.0 - feasible.mean()),
        "share_breaking_even_within_hours": {str(h): float((hours <= h).mean())
                                             for h in costs["levers"]["target_hours_per_day"]},
    }


def lever_cases(costs: dict, key: str, tax: dict) -> list[dict]:
    """One change at a time from the base case; the base row is first."""
    park = {k: v["value"] for k, v in costs["parking"].items()}
    lev = costs["levers"]
    cases = [("base", "Base case", {}, {}),
             ("park_tier1_sheltered", "Season parking at the resident Tier 1 sheltered rate",
              {"parking_per_lot_month": park["tier1_sheltered"]}, {}),
             ("park_tier1_surface", "Season parking at the resident Tier 1 surface rate",
              {"parking_per_lot_month": park["tier1_surface"]}, {}),
             ("park_restricted", "Season parking at the Tier 2 restricted-zone sheltered rate",
              {"parking_per_lot_month": park["tier2_restricted_sheltered"]}, {}),
             ("park_free", "Dedicated lots provided free of charge", {"parking_per_lot_month": 0.0}, {}),
             ("coe_12m_min", "COE at its 12-month low",
              {"coe": float(costs["coe"]["cat_a_12m_min"]["value"])}, {}),
             ("coe_dec_2026", "COE at the first December 2026 premium",
              {"coe": float(costs["coe"]["cat_a_2026_12_first"]["value"])}, {}),
             ("coe_relief", "Hypothetical: half the COE premium rebated for shared cars",
              {"coe": float(costs["coe"]["cat_a_latest"]["value"]) * (1.0 - lev["coe_relief_share"])}, {}),
             ("hold_10y", "Keep each car for the full ten-year COE", {"hold_years": 10.0}, {})]
    if key == "one_way":
        cases.append(("lots_dedicated", "Dedicated lots cut spare lots per car",
                      {"lots_per_car": float(lev["one_way_lots_per_car_dedicated"])}, {}))
        cases.append(("rebates_2027", "Registered in 2027: smaller VES rebate, EEAI ended",
                      {"ves_rebate": float(tax["ves_a_rebate_2027"]), "eeai": False}, {}))
        m = costs["modalities"][key]
        minutes = 60.0 * float(m["avg_booking_hours"]["base"])
        paid = 1.0 - float(lev["one_way_free_minutes"]) / minutes
        cases.append(("free_minutes", "First minutes of each booking free, as in the beta tariff",
                      {"price_per_hour": float(m["price_per_hour"]["base"]) * paid}, {}))
    base_p = base_params(costs, key)
    base_hours = float(eco.breakeven(base_p, tax)["breakeven_hours"])
    rows = []
    for cid, label, changes, _ in cases:
        p = dict(base_p)
        p.update(changes)
        be = eco.breakeven(p, tax)
        rows.append({"id": cid, "label": label, "fixed_per_day": float(be["fixed_per_day"]),
                     "breakeven_hours": float(be["breakeven_hours"]),
                     "breakeven_utilisation": float(be["breakeven_utilisation"]),
                     "change_in_hours": float(be["breakeven_hours"]) - base_hours})
    return rows


def tornado(costs: dict, key: str, tax: dict) -> list[dict]:
    base_p = base_params(costs, key)
    rng = dict(swept(costs, key))
    rng["coe"] = (float(costs["coe"]["cat_a_12m_min"]["value"]), base_p["coe"],
                  float(costs["coe"]["cat_a_12m_max"]["value"]))
    rows = []
    for name, (lo, _, hi) in rng.items():
        vals = []
        for v in (lo, hi):
            p = dict(base_p)
            p[name] = v
            vals.append(float(eco.breakeven(p, tax)["breakeven_hours"]))
        rows.append({"param": name, "low_value": lo, "high_value": hi, "hours_at_low": vals[0],
                     "hours_at_high": vals[1], "swing": abs(vals[1] - vals[0])})
    rows.sort(key=lambda r: r["swing"], reverse=True)
    return rows


def modality(costs: dict, key: str, tax: dict) -> dict:
    p = base_params(costs, key)
    be = {k: float(v) for k, v in eco.breakeven(p, tax).items()}
    be["capital_share_of_fixed"] = be["capital_per_year"] / be["fixed_per_year"]
    be["coe_share_of_purchase"] = p["coe"] / be["purchase_cost"]
    be["parking_share_of_fixed"] = be["parking_per_year"] / be["fixed_per_year"]
    subsidy = {str(h): float(eco.subsidy_needed_per_year(p, tax, h)) for h in costs["levers"]["target_hours_per_day"]}
    m = costs["modalities"][key]
    levers = lever_cases(costs, key, tax)
    return {"label": m["label"], "vehicle": m["vehicle"], "base": be, "monte_carlo": monte_carlo(costs, key, tax),
            "levers": levers, "lever_by_id": {r["id"]: r for r in levers}, "subsidy_per_car_year_at_hours": subsidy,
            "tornado": tornado(costs, key, tax)}


def p2p(costs: dict, tax: dict) -> dict:
    q_in = costs["p2p"]
    q = {k: float(v["base"]) for k, v in q_in.items() if isinstance(v, dict)}
    car = base_params(costs, "round_trip")
    car.update({"hold_years": q["owner_hold_years"], "finance_rate": q["owner_finance_rate"], "dealer_margin": 0.0})
    fixed = eco.fixed_cost_per_year(car, tax)
    ownership = float(fixed["capital_per_year"])
    road_tax = float(fixed["road_tax_per_year"])
    base = {k: float(v) for k, v in eco.p2p_owner(q, tax, ownership, road_tax).items()}
    base["ownership_capital_per_year"] = ownership

    mc = costs["monte_carlo"]
    rng = np.random.default_rng(mc["seed"])
    qs = dict(q)
    for name, v in q_in.items():
        if isinstance(v, dict) and "low" in v:
            qs[name] = rng.triangular(v["low"], v["base"], v["high"], size=mc["draws"])
    car_mc = dict(car)
    car_mc["finance_rate"] = qs["owner_finance_rate"]
    car_mc["coe"] = rng.uniform(costs["coe"]["cat_a_12m_min"]["value"], costs["coe"]["cat_a_12m_max"]["value"],
                                size=mc["draws"])
    own_mc = eco.fixed_cost_per_year(car_mc, tax)["capital_per_year"]
    out = eco.p2p_owner(qs, tax, own_mc, road_tax)
    dist = {k: {f"p{p_}": float(np.percentile(out[k], p_)) for p_ in (10, 50, 90)}
            for k in ("days_to_cover_standing", "days_to_cover_full", "share_of_full_cost_at_cap")}
    return {"label": q_in["label"], "base": base, "monte_carlo": dist}


def landscape() -> dict:
    land = load("landscape.yaml")
    src = load("sources.yaml")
    counted = [o["fleet"] for o in land["operators"] if o["fleet"]]
    land["summary"] = {"n_operators": len(land["operators"]),
                       "n_operating": sum(1 for o in land["operators"] if o["status"].startswith("Operating")),
                       "n_with_published_fleet": len(counted), "published_fleet_total": sum(counted),
                       "n_sources": len(src["sources"]),
                       "n_snippet_only": sum(1 for s in src["sources"].values() if s["status"] == "snippet")}
    land["accessed"] = src["accessed"]
    land["sources"] = src["sources"]
    return land


def inputs_echo(costs: dict) -> dict:
    """Published figures quoted in the README and memo, copied so that prose can cite results files."""
    out = {"coe": {k: v["value"] for k, v in costs["coe"].items()},
           "parking": {k: v["value"] for k, v in costs["parking"].items()},
           "fuel": {k: v["value"] for k, v in costs["fuel"].items()},
           "levers": costs["levers"], "monte_carlo_draws": costs["monte_carlo"]["draws"],
           "parf_first_band": costs["tax"]["parf_schedule"]["value"][0][1],
           "parf_cap": costs["tax"]["parf_cap"]["value"],
           "hours_per_day": eco.HOURS_PER_DAY}
    n_assump = n_source = 0
    for block in list(costs["modalities"].values()) + [costs["p2p"]]:
        for v in block.values():
            if isinstance(v, dict) and "kind" in v:
                n_assump += v["kind"] == "assumption"
                n_source += v["kind"] == "source"
    for group in ("tax", "coe", "parking", "fuel"):
        n_source += len(costs[group])
    out["n_assumptions"], out["n_sourced_inputs"] = int(n_assump), int(n_source)
    return out


def _round(x):
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    if isinstance(x, float):
        return x if x in (float("inf"), float("-inf")) else round(x, 6)
    return x


def compute() -> dict:
    costs = load("costs.yaml")
    tax = tax_table(costs)
    unit = {"inputs": inputs_echo(costs),
            "modalities": {k: modality(costs, k, tax) for k in costs["modalities"]},
            "p2p": p2p(costs, tax)}
    meta = {"owner": "Wenjie Luo", "memo_word_limit": 1100}
    return {"unit_economics.json": _round(unit), "trial_ranking.json": _round(trial.run(load("trial.yaml"), ROOT / "data")),
            "landscape.json": _round(landscape()), "meta.json": meta}


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    for name, data in compute().items():
        (RESULTS / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print("wrote", name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
