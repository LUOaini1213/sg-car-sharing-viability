"""Break formulas one at a time and check that the test suite notices each one.

Usage: python scripts/mutate.py --record first|final
The golden test (comparison with committed results) is excluded, so a kill has to come
from a behavioural test. Every file is restored after its mutant has run. Results go to
results/mutation.json under the given key.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "mutation.json"
PYTEST = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "not golden",
          "--deselect", "tests/test_repo.py::test_mutation_record_is_complete"]
ECO, TRIAL, GEO, RUN, DOCS = ("carshare/economics.py", "carshare/trial.py", "carshare/geo.py",
                              "carshare/run.py", "scripts/build_docs.py")

MUTANTS = [
    (ECO, 'total = total + np.clip(top - lower, 0.0, None) * rate', 'total = total + np.clip(top, 0.0, None) * rate'),
    (ECO, 'np.minimum(np.minimum(tax["eeai_rate"] * arf_gross, tax["eeai_cap"]), after_ves)',
     'np.minimum(tax["eeai_rate"] * arf_gross, tax["eeai_cap"])'),
    (ECO, 'duty_paid * (1.0 + tax["gst_rate"])', 'duty_paid * (1.0 + tax["excise_duty_rate"])'),
    (ECO, 'conds = [age <= max_age for max_age, _ in schedule]', 'conds = [age < max_age for max_age, _ in schedule]'),
    (ECO, '* arf_net, tax["parf_cap"])', '* arf_net, 10 * tax["parf_cap"])'),
    (ECO, '* 12.0 / tax["coe_term_months"]', '/ tax["coe_term_months"]'),
    (ECO, 'return rate / (1.0 - (1.0 + rate) ** (-years))', 'return rate / (1.0 - (1.0 + rate) ** (-years + 1))'),
    (ECO, '(purchase - residual / (1.0 + rate) ** years)', '(purchase - residual)'),
    (ECO, 'six_month = (250.0 + 0.375 * (size - 1000.0)) * m', 'six_month = (250.0 + 0.375 * size) * m'),
    (ECO, '* m + tax["ev_road_tax_flat_6m"]', '* m'),
    (ECO, 'return 2.0 * six_month', 'return six_month'),
    (ECO, 'parking = 12.0 * p["parking_per_lot_month"] * p["lots_per_car"]', 'parking = 12.0 * p["parking_per_lot_month"]'),
    (ECO, '+ p["overhead_per_year"] - p.get("subsidy_per_year", 0.0))', '+ p["overhead_per_year"] + p.get("subsidy_per_year", 0.0))'),
    (ECO, '+ p["platform_fee_per_booking"] / p["avg_booking_hours"])', '+ p["platform_fee_per_booking"])'),
    (ECO, '* p["energy_price"] * (1.0 - p["energy_discount"])', '* p["energy_price"] * p["energy_discount"]'),
    (ECO, 'per_booking = p["cleaning_per_booking"] + p["relocation_per_booking"]', 'per_booking = p["cleaning_per_booking"]'),
    (ECO, 'net_revenue = revenue_per_hour_gross(p) / (1.0 + tax["gst_rate"])', 'net_revenue = revenue_per_hour_gross(p)'),
    (ECO, 'net_revenue * (1.0 - p["payment_fee_rate"]) - variable_cost_per_hour(p)',
     'net_revenue - p["payment_fee_rate"] - variable_cost_per_hour(p)'),
    (ECO, 'fixed_day = fixed["fixed_per_year"] / DAYS_PER_YEAR', 'fixed_day = fixed["fixed_per_year"] / 360.0'),
    (ECO, 'np.where(np.asarray(contrib) > 0, fixed_day / contrib, np.inf)', 'np.where(np.asarray(contrib) > 0, fixed_day / contrib, 0.0)'),
    (ECO, '"breakeven_utilisation": hours / HOURS_PER_DAY', '"breakeven_utilisation": hours / 12.0'),
    (ECO, '"breakeven_revenue_per_car_day": hours * revenue_per_hour_gross(p)', '"breakeven_revenue_per_car_day": hours * contrib'),
    (ECO, 'gap = fixed - DAYS_PER_YEAR * target_hours * contribution_per_hour(p, tax)',
     'gap = fixed - target_hours * contribution_per_hour(p, tax)'),
    (ECO, 'q["day_price"] * (1.0 - q["commission_rate"]) - q["incremental_cost_per_rented_day"]',
     'q["day_price"] * (1.0 - q["commission_rate"])'),
    (ECO, '+ (road_tax_per_year + q["owner_insurance_per_year"]) / 12.0', '+ (road_tax_per_year + q["owner_insurance_per_year"])'),
    (ECO, '"share_of_full_cost_at_cap": cap_days * net_per_day / full_month',
     '"share_of_full_cost_at_cap": cap_days * net_per_day / standing_month'),
    (TRIAL, '"car_commute_share": m["Car Only"] / m["Total"]', '"car_commute_share": m["Car Only"] / s["Total"]'),
    (TRIAL, 'a["hdb_car_parks"] / s["Total"] * 1000.0', 'a["hdb_car_parks"] / s["Total"]'),
    (TRIAL, 'LARGE_COLUMNS = ["5 Persons", "6 or More Persons"]', 'LARGE_COLUMNS = ["6 or More Persons"]'),
    (TRIAL, '(v - v.min()) / span', '(v - v.min()) / v.max()'),
    (TRIAL, 'ranks[tie] = ranks[tie].mean()', 'ranks[tie] = ranks[tie].max()'),
    (TRIAL, 'return matrix @ (w / w.sum())', 'return matrix @ w'),
    (TRIAL, 'order = (-scores).argsort(kind="stable")\n    ranks = np.empty(len(scores), dtype=int)',
     'order = scores.argsort(kind="stable")\n    ranks = np.empty(len(scores), dtype=int)'),
    (TRIAL, '"top_share": (ranks <= top_n).mean(axis=0)', '"top_share": (ranks < top_n).mean(axis=0)'),
    (TRIAL, 'min(r["top_share_by_variant"].values()) >= 0.5]', 'r["top_share"] >= 0.5]'),
    (TRIAL, 'w[j] = 0.0', 'w[j] = 1.0'),
    (GEO, 'if (yi > y) != (yj > y) and x < ', 'if (yi > y) == (yj > y) and x < '),
    (GEO, 'not any(point_in_ring(lon, lat, h) for h in rings[1:])', 'not all(point_in_ring(lon, lat, h) for h in rings[1:])'),
    (GEO, 'lon = _LON0 + de / (nu * cos1)', 'lon = _LON0 + de / (nu * cos1 * cos1 * cos1)'),
    (GEO, 'total += _ring_area_km2(rings[0]) - sum(', 'total += _ring_area_km2(rings[0]) + sum('),
    (RUN, '{"parking_per_lot_month": 0.0}, {}),', '{"parking_per_lot_month": 1.0}, {}),'),
    (RUN, '* (1.0 - lev["coe_relief_share"])}', '* lev["coe_relief_share"] * 1.2}'),
    (RUN, 'rows.sort(key=lambda r: r["swing"], reverse=True)', 'rows.sort(key=lambda r: r["swing"], reverse=False)'),
    (RUN, 'float((hours <= h).mean())', 'float((hours >= h).mean())'),
    (RUN, '"dealer_margin": 0.0})', '})'),
    (RUN, 'p[name] = rng.triangular(lo, base, hi, size=n)', 'p[name] = rng.triangular(lo, lo, hi, size=n)'),
    (DOCS, 'return f"{v * 100:.{int(fmt[3:])}f}%"', 'return f"{v * 10:.{int(fmt[3:])}f}%"'),
    (DOCS, 'if current != out:', 'if False:'),
    (TRIAL, '"rank_mrt": ("rank", "mrt_stations")', '"rank_mrt": ("rank", "rail_stations")'),
    (RUN, '["base"]) * paid}', '["base"])}'),
    (ECO, 'DAYS_PER_YEAR / 12.0 * net_per_day', '30.0 * net_per_day'),
    ("scripts/fetch_public_data.py", 'key.removesuffix(" LRT STATION")', 'key'),
]


def run_tests() -> bool:
    return subprocess.run(PYTEST, cwd=ROOT, capture_output=True).returncode == 0


def count_tests() -> int:
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
                         cwd=ROOT, capture_output=True, text=True).stdout
    m = re.search(r"(\d+) tests? collected", out)
    return int(m.group(1)) if m else 0


def main(argv: list[str]) -> int:
    key = argv[argv.index("--record") + 1] if "--record" in argv else "final"
    for rel, old, _ in MUTANTS:
        if (ROOT / rel).read_bytes().decode("utf-8").count(old) != 1:
            print(f"pattern not unique in {rel}: {old[:60]}")
            return 2
    if not run_tests():
        print("suite fails on unmutated code; aborting")
        return 2
    survivors = []
    for i, (rel, old, new) in enumerate(MUTANTS, 1):
        path = ROOT / rel
        src = path.read_bytes()
        try:
            path.write_bytes(src.decode("utf-8").replace(old, new).encode("utf-8"))
            killed = not run_tests()
        finally:
            path.write_bytes(src)
        print(f"mutant {i:2d} {'killed ' if killed else 'SURVIVED'} {rel}: {new.strip()[:70]}")
        if not killed:
            survivors.append({"id": i, "file": rel, "mutation": new.strip()})
    if not run_tests():
        print("suite fails after restoring files; check the working tree")
        return 2
    data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    data["n_mutants"] = len(MUTANTS)
    data["tests_collected"] = count_tests()
    data[key] = {"total": len(MUTANTS), "killed": len(MUTANTS) - len(survivors), "survivors": survivors}
    OUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{key}: killed {len(MUTANTS) - len(survivors)} / {len(MUTANTS)}")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
