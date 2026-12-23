"""Render README.md, docs/policy_memo.md and docs/sources.md from templates and results/*.json.

Placeholders:
  {{file.json:dotted.path|fmt}}  fmt: .Nf  ,.Nf  +.Nf  abs.Nf  pctN  int  str  list
  {{table:name}}                 tables built from results files
Usage: python scripts/build_docs.py [--check]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TARGETS = {
    ROOT / "README.md": ROOT / "docs" / "README.template.md",
    ROOT / "docs" / "policy_memo.md": ROOT / "docs" / "policy_memo.template.md",
    ROOT / "docs" / "sources.md": ROOT / "docs" / "sources.template.md",
}
PLACEHOLDER = re.compile(r"\{\{([^}]+)\}\}")


def load_results() -> dict:
    return {p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*.json"))}


def lookup(data, path: str):
    for part in path.split("."):
        data = data[int(part)] if isinstance(data, list) else data[part]
    return data


def fmt_value(v, fmt: str) -> str:
    if fmt == "list":
        return ", ".join(str(x) for x in v)
    if fmt == "str":
        return str(v)
    if fmt == "int":
        return f"{int(round(v)):,}"
    if fmt.startswith("pct"):
        return f"{v * 100:.{int(fmt[3:])}f}%"
    if fmt.startswith("abs"):
        return format(abs(v), fmt[3:])
    if fmt[:1] in ".,+":
        return format(v, fmt)
    raise ValueError(f"unknown format {fmt}")


def _g(v) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:g}"


def _money(v) -> str:
    return "unverified" if v is None else f"{v:,.2f}"


def _operator_price(o: dict) -> str:
    if "price_per_min_low" in o:
        return f"{_money(o['price_per_min_low'])}-{_money(o['price_per_min_high'])} per minute, tiered by trip length (beta tariff)"
    if "price_per_day_low" in o:
        return f"{_money(o['price_per_day_low'])}-{_money(o['price_per_day_high'])} per day"
    if o.get("price_per_hour_low") is None:
        return "unverified"
    hi = o.get("price_per_hour_high")
    rate = f"{_money(o['price_per_hour_low'])}-{_money(hi)} per hour" if hi else f"from {_money(o['price_per_hour_low'])} per hour"
    if o.get("price_per_km") is not None:
        rate += f" plus {_money(o['price_per_km'])} per km"
    return rate


def table(name: str, res: dict) -> str:
    unit, trial, land = res["unit_economics.json"], res["trial_ranking.json"], res["landscape.json"]
    if name == "operators":
        rows = ["| Operator | Modality | Status | Published fleet | Published price (SGD, incl. GST) | Sources |",
                "|---|---|---|---|---|---|"]
        for o in land["operators"]:
            fleet = "unverified" if o["fleet"] is None else f"{o['fleet']:,}+"
            srcs = ", ".join(dict.fromkeys([o["fleet_source"], o["price_source"]]))
            rows.append(f"| {o['name']} | {o['modality']} | {o['status']} | {fleet} | {_operator_price(o)} | {srcs} |")
        return "\n".join(rows)
    if name == "not_found":
        return "\n".join(f"- {x}" for x in land["not_found"])
    if name == "breakeven":
        rows = ["| Modality | Fixed cost per car-day | Contribution per rented hour | Breakeven rented hours per day (base) | Monte Carlo P10 / P50 / P90 hours | Breakeven revenue per car-day (P50) |",
                "|---|---|---|---|---|---|"]
        for m in unit["modalities"].values():
            b, mc = m["base"], m["monte_carlo"]
            h = mc["breakeven_hours"]
            rows.append(f"| {m['label']} | {b['fixed_per_day']:.0f} | {b['contribution_per_hour']:.2f} | "
                        f"{b['breakeven_hours']:.1f} ({b['breakeven_utilisation'] * 100:.0f}% of the day) | "
                        f"{h['p10']:.1f} / {h['p50']:.1f} / {h['p90']:.1f} | "
                        f"{mc['breakeven_revenue_per_car_day']['p50']:.0f} |")
        return "\n".join(rows)
    if name.startswith("levers_"):
        m = unit["modalities"][name[7:]]
        rows = ["| Change from base | Fixed cost per car-day | Breakeven hours per day | Change in hours |", "|---|---|---|---|"]
        for r in m["levers"]:
            rows.append(f"| {r['label']} | {r['fixed_per_day']:.0f} | {r['breakeven_hours']:.2f} | {r['change_in_hours']:+.2f} |")
        return "\n".join(rows)
    if name == "subsidy":
        hours = [str(h) for h in unit["inputs"]["levers"]["target_hours_per_day"]]
        rows = ["| Modality | " + " | ".join(f"at {h} h/day" for h in hours) + " |", "|---|" + "---|" * len(hours)]
        for m in unit["modalities"].values():
            rows.append(f"| {m['label']} | " + " | ".join(f"{m['subsidy_per_car_year_at_hours'][h]:,.0f}" for h in hours) + " |")
        return "\n".join(rows)
    if name == "within_hours":
        hours = [str(h) for h in unit["inputs"]["levers"]["target_hours_per_day"]]
        rows = ["| Modality | " + " | ".join(f"within {h} h/day" for h in hours) + " |", "|---|" + "---|" * len(hours)]
        for m in unit["modalities"].values():
            s = m["monte_carlo"]["share_breaking_even_within_hours"]
            rows.append(f"| {m['label']} | " + " | ".join(f"{s[h] * 100:.1f}%" for h in hours) + " |")
        return "\n".join(rows)
    if name.startswith("tornado_"):
        m = unit["modalities"][name[8:]]
        rows = ["| Input | Low | High | Breakeven hours at low | at high |", "|---|---|---|---|---|"]
        for r in m["tornado"][:6]:
            rows.append(f"| `{r['param']}` | {_g(r['low_value'])} | {_g(r['high_value'])} | {r['hours_at_low']:.1f} | {r['hours_at_high']:.1f} |")
        return "\n".join(rows)
    if name == "trial_top":
        keys = list(trial["presets"])
        rows = ["| Planning area | " + " | ".join(trial["presets"][k]["label"].split(" (")[0] for k in keys)
                + f" | Top-{trial['top_n']} share under random weights | Rank P5-P95 | Car-lite precinct inside |",
                "|---|" + "---|" * (len(keys) + 3)]
        for r in trial["areas"][:10]:
            flag = " (small sample)" if r["small_sample"] else ""
            rows.append(f"| {r['planning_area']}{flag} | " + " | ".join(str(r["rank"][k]) for k in keys)
                        + f" | {r['top_share'] * 100:.0f}% | {r['rank_p5']:.0f}-{r['rank_p95']:.0f} | "
                        + (", ".join(r["car_lite_precincts"]) or "-") + " |")
        return "\n".join(rows)
    if name == "variants":
        names = {"rank_mrt_lrt": "Percentile ranks, MRT and LRT (main)", "minmax_mrt_lrt": "Min-max, MRT and LRT",
                 "rank_mrt": "Percentile ranks, MRT only", "minmax_mrt": "Min-max, MRT only"}
        rows = ["| Planning area | " + " | ".join(names.values()) + " |", "|---|" + "---|" * len(names)]
        listed = trial["robust_shortlist"] + trial["shortlist_in_some_variants"]
        for r in (r for r in trial["areas"] if r["planning_area"] in listed):
            flag = " (small sample)" if r["small_sample"] else ""
            rows.append(f"| {r['planning_area']}{flag} | "
                        + " | ".join(f"{r['top_share_by_variant'][k] * 100:.0f}%" for k in names) + " |")
        return "\n".join(rows)
    if name == "car_lite":
        rows = [f"| Planning area | Gazetted car-lite precinct(s) | Median rank | Rank P5-P95 | Top-{trial['top_n']} share |",
                "|---|---|---|---|---|"]
        for r in trial["car_lite_ranked"]:
            flag = " (small sample)" if r["small_sample"] else ""
            rows.append(f"| {r['planning_area']}{flag} | {', '.join(r['precincts'])} | {r['rank_p50']:.0f} | "
                        f"{r['rank_p5']:.0f}-{r['rank_p95']:.0f} | {r['top_share'] * 100:.0f}% |")
        return "\n".join(rows)
    if name == "sources":
        rows = ["| ID | Source | Status |", "|---|---|---|"]
        for sid, s in land["sources"].items():
            status = "figure read on the page" if s["status"] == "read" else "search snippet only - unverified"
            rows.append(f"| {sid} | {s['title']}. <{s['url']}> | {status} |")
        return "\n".join(rows)
    raise KeyError(name)


def render(template: Path, res: dict | None = None) -> str:
    res = res or load_results()

    def sub(m):
        spec = m.group(1).strip()
        if spec.startswith("table:"):
            return table(spec[6:], res)
        ref, _, fmt = spec.partition("|")
        fname, _, path = ref.partition(":")
        return fmt_value(lookup(res[fname], path), fmt or "str")

    return PLACEHOLDER.sub(sub, template.read_text(encoding="utf-8"))


def main(argv: list[str]) -> int:
    res = load_results()
    stale = []
    for target, template in TARGETS.items():
        out = render(template, res)
        if "--check" in argv:
            current = target.read_text(encoding="utf-8") if target.exists() else ""
            if current != out:
                stale.append(target.name)
        else:
            target.write_text(out, encoding="utf-8", newline="\n")
            print("wrote", target.name)
    if stale:
        print("stale (run python scripts/build_docs.py):", ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
