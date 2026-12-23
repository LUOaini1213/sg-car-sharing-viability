"""Provenance of every number in the README and memo, input hygiene, CI and repository checks."""
import json
import math
import re
import subprocess
import sys

import pytest
import yaml

from carshare import run
from scripts import build_docs

ROOT = build_docs.ROOT
NUM = re.compile(r"(?<![A-Za-z0-9_.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
CHECKED = [ROOT / "README.md", ROOT / "docs" / "policy_memo.md"]
TEMPLATES = [ROOT / "docs" / "README.template.md", ROOT / "docs" / "policy_memo.template.md"]
DISCLAIMED = {
    "README.md": "not an LTA study",
    "docs/policy_memo.md": "not an LTA paper",
    "docs/fgd_guide.md": "No focus group has been run",
    "docs/pain_point_hypotheses.md": "Hypotheses to test, not results",
    "docs/damage_liability_guideline_outline.md": "not an LTA, CASE or industry document",
}


def _walk(x):
    """Yield every key and leaf of a JSON structure."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield k
            yield from _walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from _walk(v)
    else:
        yield x


def allowed_numbers(results: dict) -> set[str]:
    ok = set()
    for data in results.values():
        for v in _walk(data):
            if isinstance(v, str):
                ok.update(NUM.findall(v))
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                a = abs(v)
                for d in range(0, 3):
                    ok.add(f"{a:.{d}f}")
                    ok.add(f"{a:,.{d}f}")
                    ok.add(f"{a * 100:.{d}f}%")
                ok.add(f"{a:g}")
    return ok


def prose_numbers(text: str) -> list[str]:
    body = re.sub(r"```.*?```", "", text, flags=re.S)        # reproduce commands
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    body = re.sub(r"`[^`\n]*`", "", body)                    # file names and code
    body = re.sub(r"\]\([^)]*\)", "]", body)                 # link targets
    return NUM.findall(body)


@pytest.mark.parametrize("path", CHECKED, ids=lambda p: p.name)
def test_every_number_comes_from_results(path):
    ok = allowed_numbers(build_docs.load_results())
    bad = [n for n in prose_numbers(path.read_text(encoding="utf-8")) if n not in ok]
    assert not bad, f"{path.name}: numbers not in results/*.json: {bad}"


def test_number_check_catches_planted_numbers():
    ok = allowed_numbers(build_docs.load_results())
    text = "Breakeven was 123456.7 hours, revenue $98,765 a day and 87.65% utilisation; see `v9.9` and P10."
    assert [n for n in prose_numbers(text) if n not in ok] == ["123456.7", "98,765", "87.65%"]


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.name)
def test_templates_have_no_literal_numbers(path):
    stripped = re.sub(r"\{\{[^}]+\}\}", "", path.read_text(encoding="utf-8"))
    assert prose_numbers(stripped) == []


def test_generated_documents_are_fresh():
    res = build_docs.load_results()
    for target, template in build_docs.TARGETS.items():
        assert target.read_text(encoding="utf-8") == build_docs.render(template, res), f"{target.name} is stale"


def test_build_docs_check_flags_a_stale_file(tmp_path, monkeypatch):
    fake = tmp_path / "README.md"
    fake.write_text("old", encoding="utf-8")
    monkeypatch.setattr(build_docs, "TARGETS", {fake: ROOT / "docs" / "README.template.md"})
    assert build_docs.main(["--check"]) == 1
    assert build_docs.main([]) == 0
    assert build_docs.main(["--check"]) == 0


def test_format_helpers():
    assert build_docs.fmt_value(0.4861, "pct0") == "49%"
    assert build_docs.fmt_value(0.4861, "pct1") == "48.6%"
    assert build_docs.fmt_value(139001, "int") == "139,001"
    assert build_docs.fmt_value(-0.4737, "+.2f") == "-0.47"
    assert build_docs.fmt_value(-0.4737, "abs.2f") == "0.47"
    assert build_docs.fmt_value(11207.96, ",.0f") == "11,208"
    assert build_docs.fmt_value(["A", "B"], "list") == "A, B"
    assert build_docs.lookup({"a": [{"b": 7}]}, "a.0.b") == 7
    with pytest.raises(ValueError):
        build_docs.fmt_value(1, "weird")
    with pytest.raises(KeyError):
        build_docs.table("nope", build_docs.load_results())


def test_tables_show_unverified_instead_of_guessing():
    res = build_docs.load_results()
    ops = build_docs.table("operators", res)
    shariot = next(line for line in ops.splitlines() if line.startswith("| Shariot"))
    assert shariot.count("unverified") == 2            # fleet and price
    getgo = next(line for line in ops.splitlines() if line.startswith("| GetGo"))
    assert "3,000+" in getgo and "3.00-14.00 per hour plus 0.44 per km" in getgo and "N5, O1" in getgo
    assert "0.44-0.52 per minute" in ops and "63.00-89.00 per day" in ops and "from 0.55 per hour" in ops
    lev = build_docs.table("levers_round_trip", res).splitlines()
    assert lev[2].startswith("| Base case |") and lev[2].endswith("| +0.00 |")
    assert len(build_docs.table("tornado_one_way", res).splitlines()) == 8
    assert build_docs.table("sources", res).count("unverified") == res["landscape.json"]["summary"]["n_snippet_only"]


def test_memo_fits_two_pages():
    words = len(re.findall(r"\S+", (ROOT / "docs" / "policy_memo.md").read_text(encoding="utf-8")))
    limit = json.loads((ROOT / "results" / "meta.json").read_text(encoding="utf-8"))["memo_word_limit"]
    assert 600 <= words <= limit, words
    memo = (ROOT / "docs" / "policy_memo.md").read_text(encoding="utf-8")
    for heading in ("## Vision", "## Objectives", "## Options and trade-offs", "## Roadmap and milestones"):
        assert heading in memo


@pytest.mark.parametrize("rel, phrase", DISCLAIMED.items())
def test_disclaimers_present(rel, phrase):
    head = (ROOT / rel).read_text(encoding="utf-8")[:900]
    assert phrase in head, rel
    assert "desk study" in head.lower()


# ------------------------------------------------------------------ inputs

def test_every_input_is_labelled_and_sources_resolve():
    costs = run.load("costs.yaml")
    sources = run.load("sources.yaml")["sources"]
    seen = 0

    def check(name, v):
        nonlocal seen
        if not (isinstance(v, dict) and "kind" in v):
            return
        seen += 1
        assert v["kind"] in ("source", "assumption"), name
        if v["kind"] == "source":
            assert v["source"] in sources, name
        if "low" in v:
            assert v["low"] <= v["base"] <= v["high"], name
            assert v["kind"] == "assumption", f"{name}: a swept input must be marked as an assumption"

    for group in ("tax", "coe", "parking", "fuel", "p2p"):
        for k, v in costs[group].items():
            check(f"{group}.{k}", v)
    for mk, m in costs["modalities"].items():
        for k, v in m.items():
            check(f"{mk}.{k}", v)
    assert seen > 60
    for s in sources.values():
        assert s["url"].startswith("https://") and s["status"] in ("read", "snippet")


def test_landscape_sources_resolve_and_gaps_are_marked():
    land = run.load("landscape.yaml")
    sources = run.load("sources.yaml")["sources"]
    for o in land["operators"]:
        assert o["fleet_source"] in sources and o["price_source"] in sources, o["name"]
    for block in ("market", "consumer"):
        for k, v in land[block].items():
            assert v["source"] in sources, k
    assert len(land["not_found"]) >= 5
    out = run.landscape()
    assert out["summary"]["n_operators"] == 5 and out["summary"]["n_operating"] == 4
    assert out["summary"]["published_fleet_total"] == 3000 + 1700 + 200
    assert out["summary"]["n_with_published_fleet"] == 3
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", out["accessed"])


def test_inputs_echo_counts():
    echo = run.inputs_echo(run.load("costs.yaml"))
    assert echo["coe"]["cat_a_latest"] == 139001 and echo["coe"]["cat_a_12m_min"] == 102009
    assert echo["parking"]["tier2_rest_sheltered"] == 120
    assert echo["n_assumptions"] > echo["n_sourced_inputs"] > 20
    assert echo["hours_per_day"] == 24


def test_tax_table_and_base_params():
    costs = run.load("costs.yaml")
    tax = run.tax_table(costs)
    assert tax["arf_tiers"][0] == (20000, 1.0) and tax["arf_tiers"][-1] == (None, 3.2)
    assert tax["eeai_cap"] == 7500 and tax["parf_schedule"][0] == (5, 0.30)
    rt, ow = run.base_params(costs, "round_trip"), run.base_params(costs, "one_way")
    assert rt["size"] == 1498 and rt["energy_price"] == 3.60 and rt["eeai"] is False
    assert ow["size"] == 100 and ow["energy_price"] == 0.50 and ow["eeai"] is True
    assert rt["coe"] == ow["coe"] == 139001
    sw = run.swept(costs, "one_way")
    assert sw["lots_per_car"] == (1.2, 2.0, 3.0) and "omv" not in sw


def test_rounding_keeps_structure():
    assert run._round({"a": [1.23456789, (2.0, float("inf"))], "b": "x", "c": 3}) == \
        {"a": [1.234568, [2.0, float("inf")]], "b": "x", "c": 3}


# ------------------------------------------------------------------ results, CI, hygiene

def _close(a, b, path=""):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a == pytest.approx(b, rel=1e-6, abs=1e-6), path
    else:
        assert a == b, path


@pytest.mark.golden
def test_committed_results_match_a_fresh_run():
    fresh = json.loads(json.dumps(run.compute()))
    for name, data in fresh.items():
        _close(json.loads((ROOT / "results" / name).read_text(encoding="utf-8")), data, name)


def test_mutation_record_is_complete():
    m = json.loads((ROOT / "results" / "mutation.json").read_text(encoding="utf-8"))
    assert m["n_mutants"] >= 5
    assert m["final"]["total"] == m["n_mutants"] and m["final"]["killed"] == m["n_mutants"]
    assert m["final"]["survivors"] == []
    assert "first" in m


def test_ci_workflow_runs_tests_and_freshness_check():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    steps = " ".join(s.get("run", "") for s in wf["jobs"]["test"]["steps"])
    assert "pytest" in steps and "build_docs.py --check" in steps and "requirements.txt" in steps


def test_no_secrets_or_raw_downloads_tracked():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    if not files:
        pytest.skip("not a git checkout")
    assert not [f for f in files if f.endswith((".geojson", ".env")) or f.startswith(".venv/")]
    pattern = re.compile(r"(api[_-]?key|AccountKey|secret|token)\s*[:=]\s*['\"]?[A-Za-z0-9+/]{16,}", re.I)
    for f in files:
        if f.endswith((".py", ".yaml", ".yml", ".json", ".md", ".csv", ".txt")):
            assert not pattern.search((ROOT / f).read_text(encoding="utf-8")), f


def test_repository_does_not_point_at_a_job_posting():
    assert set(json.loads((ROOT / "results" / "meta.json").read_text(encoding="utf-8"))) == {"owner", "memo_word_limit"}
    for rel in ("carshare/run.py", "README.md", "docs/policy_memo.md"):
        assert not re.search(r"job (description|posting|advert)|requisition|\"roles\"", (ROOT / rel).read_text(encoding="utf-8"), re.I), rel


def test_package_runs_as_a_module(tmp_path):
    out = subprocess.run([sys.executable, "-c", "from carshare import run; print(sorted(run.compute()))"],
                         cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "unit_economics.json" in out.stdout and "trial_ranking.json" in out.stdout
