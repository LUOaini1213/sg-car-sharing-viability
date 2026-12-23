"""Hand-checked arithmetic for the unit-economics model.

Every expected value below was worked out by hand (shown in the comments), not copied
from the code's output.
"""
import math

import numpy as np
import pytest

from carshare import economics as eco
from carshare import run

TAX = run.tax_table(run.load("costs.yaml"))
COSTS = run.load("costs.yaml")


def toy(**over):
    p = {"omv": 20000.0, "ves_rebate": 0.0, "eeai": False, "coe": 100000.0, "dealer_margin": 0.0,
         "hold_years": 10.0, "finance_rate": 0.05, "powertrain": "petrol", "size": 1600.0,
         "parking_per_lot_month": 100.0, "lots_per_car": 1.0, "insurance_per_year": 3000.0,
         "tech_per_year": 500.0, "overhead_per_year": 4000.0,
         "price_per_hour": 10.0, "price_per_km": 0.5, "km_per_rented_hour": 10.0,
         "platform_fee_per_booking": 2.0, "avg_booking_hours": 4.0,
         "energy_per_100km": 5.0, "energy_price": 2.0, "energy_discount": 0.1, "maintenance_per_km": 0.06,
         "cleaning_per_booking": 4.0, "relocation_per_booking": 0.0, "payment_fee_rate": 0.025}
    p.update(over)
    return p


# ------------------------------------------------------------------ taxes

@pytest.mark.parametrize("omv, expected", [
    (17694, 17694.0),                      # all in the 100% band
    (20000, 20000.0),
    (26206, 20000 + 6206 * 1.4),           # 28,688.4; LTA's table shows 28,689 for this model
    (50000, 20000 + 28000 + 10000 * 1.9),  # 67,000
    (100000, 20000 + 28000 + 38000 + 50000 + 20000 * 3.2),  # 200,000
])
def test_arf_tiers(omv, expected):
    assert float(eco.arf(omv, TAX["arf_tiers"])) == pytest.approx(expected)


def test_net_arf_ev_rebates_floor_at_zero():
    # 28,688.4 - 22,500 = 6,188.4 left; EEAI = min(45% x 28,688.4, 7,500, 6,188.4) = 6,188.4 -> 0
    assert float(eco.net_arf(28688.4, 22500, True, TAX)) == pytest.approx(0.0)
    # 40,000 - 22,500 = 17,500; EEAI = min(18,000, 7,500, 17,500) = 7,500 -> 10,000
    assert float(eco.net_arf(40000, 22500, True, TAX)) == pytest.approx(10000.0)
    # 12,000 - 0 = 12,000; EEAI = min(5,400, 7,500, 12,000) = 5,400 -> 6,600 (rate binds)
    assert float(eco.net_arf(12000, 0, True, TAX)) == pytest.approx(6600.0)
    # without EEAI only the VES rebate applies
    assert float(eco.net_arf(40000, 22500, False, TAX)) == pytest.approx(17500.0)
    assert float(eco.net_arf(10000, 22500, False, TAX)) == 0.0


def test_purchase_cost_hand_worked():
    # 17,694 x 1.20 = 21,232.8; x 1.09 = 23,143.752; + 350 + 17,694 + 139,001 + 5,000
    assert float(eco.purchase_cost(17694, 139001, 5000, 17694, TAX)) == pytest.approx(185188.752)


@pytest.mark.parametrize("age, share", [(1, 0.30), (5, 0.30), (5.01, 0.25), (6, 0.25), (7, 0.20),
                                        (8, 0.15), (9, 0.10), (10, 0.05), (10.5, 0.0)])
def test_parf_schedule(age, share):
    assert float(eco.parf_share(age, TAX["parf_schedule"])) == pytest.approx(share)


def test_residual_value_hand_worked():
    # 8 years: PARF 15% x 17,694 = 2,654.1; COE 139,001 x (1 - 96/120) = 27,800.2
    assert float(eco.residual_value(17694, 139001, 8, TAX)) == pytest.approx(30454.3)
    # cap: 30% x 200,000 = 60,000 -> 30,000; COE half unused = 50,000
    assert float(eco.residual_value(200000, 100000, 5, TAX)) == pytest.approx(80000.0)
    # after the COE term nothing is left
    assert float(eco.residual_value(17694, 139001, 10.5, TAX)) == 0.0


def test_capital_recovery_and_annual_cost():
    assert eco.capital_recovery_factor(0.10, 1) == pytest.approx(1.10)
    # 1.05^8 = 1.477455; CRF = 0.05 / (1 - 1/1.477455) = 0.154722
    assert eco.capital_recovery_factor(0.05, 8) == pytest.approx(0.154722, rel=1e-5)
    assert eco.annual_capital_cost(1000, 0, 0.10, 1) == pytest.approx(1100.0)
    assert eco.annual_capital_cost(1000, 1100, 0.10, 1) == pytest.approx(0.0, abs=1e-9)
    # residual is discounted: 1,000 now, 500 back after 2 years at 10% -> (1000 - 413.223) x 0.576190
    assert eco.annual_capital_cost(1000, 500, 0.10, 2) == pytest.approx(338.095, rel=1e-5)


def test_road_tax_hand_worked():
    # (250 + 0.375 x 498) x 0.782 = 341.5385 per six months
    assert eco.road_tax_annual("petrol", 1498, TAX) == pytest.approx(683.077)
    # (250 + 0.375 x 600) x 0.782 = 371.45
    assert eco.road_tax_annual("petrol", 1600, TAX) == pytest.approx(742.90)
    # (250 + 3.75 x 70) x 0.782 = 400.775, + 350 flat = 750.775
    assert eco.road_tax_annual("ev", 100, TAX) == pytest.approx(1501.55)
    for bad in (("petrol", 1000), ("petrol", 2000), ("ev", 30), ("ev", 300), ("diesel", 1500)):
        with pytest.raises(ValueError):
            eco.road_tax_annual(*bad, TAX)


# ------------------------------------------------------------------ revenue and breakeven

def test_contribution_per_hour_hand_worked():
    p = toy()
    # gross 10 + 0.5 x 10 + 2 / 4 = 15.5
    assert eco.revenue_per_hour_gross(p) == pytest.approx(15.5)
    # energy 5/100 x 2.0 x 0.9 = 0.09 per km; + 0.06 = 0.15; x 10 km = 1.5; cleaning 4 / 4 = 1.0
    assert eco.variable_cost_per_hour(p) == pytest.approx(2.5)
    # 15.5 / 1.09 = 14.220183; x 0.975 = 13.864679; - 2.5
    assert eco.contribution_per_hour(p, TAX) == pytest.approx(11.364679, rel=1e-6)


def test_relocation_and_booking_length_enter_variable_cost():
    assert eco.variable_cost_per_hour(toy(relocation_per_booking=6.0)) == pytest.approx(2.5 + 6.0 / 4.0)
    assert eco.variable_cost_per_hour(toy(avg_booking_hours=2.0)) == pytest.approx(1.5 + 4.0 / 2.0)


def test_fixed_cost_toy_hand_worked():
    # OMV 20,000: ARF 20,000; price = 20,000 x 1.2 x 1.09 + 350 + 20,000 + 100,000 = 146,510
    # 10-year hold: PARF 5% x 20,000 = 1,000, COE rebate 0; PV = 1,000 / 1.05^10 = 613.913
    # CRF(5%, 10) = 0.129505; capital = (146,510 - 613.913) x 0.129505 = 18,894.2
    # road tax 742.9; parking 1,200; insurance 3,000; tech 500; overhead 4,000
    f = eco.fixed_cost_per_year(toy(), TAX)
    assert float(f["purchase_cost"]) == pytest.approx(146510.0)
    assert float(f["residual_value"]) == pytest.approx(1000.0)
    assert float(f["capital_per_year"]) == pytest.approx(18894.2, rel=2e-5)
    assert float(f["parking_per_year"]) == pytest.approx(1200.0)
    assert float(f["fixed_per_year"]) == pytest.approx(18894.2 + 742.9 + 1200 + 3000 + 500 + 4000, rel=2e-5)


def test_breakeven_toy_hand_worked():
    # fixed 28,337.1 a year = 77.636 a day; contribution 11.364679 -> 6.8313 hours; x 15.5 = 105.89 revenue
    be = eco.breakeven(toy(), TAX)
    assert float(be["fixed_per_day"]) == pytest.approx(77.636, rel=1e-4)
    assert float(be["breakeven_hours"]) == pytest.approx(6.8313, rel=1e-4)
    assert float(be["breakeven_utilisation"]) == pytest.approx(6.8313 / 24, rel=1e-4)
    assert float(be["breakeven_revenue_per_car_day"]) == pytest.approx(105.89, rel=1e-4)


def test_base_round_trip_matches_hand_calculation():
    # purchase 185,188.752; residual 30,454.3 -> PV 20,612.67; capital (164,576.08) x 0.154722 = 25,463.5
    # + road tax 683.08 + parking 1,440 + insurance 3,500 + tech 600 + overhead 4,000 = 35,686.6 a year
    # gross 8 + 0.44 x 10 + 1.2/4 = 12.7 -> /1.09 x 0.975 = 11.3601
    # variable: (4.5/100 x 3.6 x 0.85 + 0.06) x 10 + 4/4 = 2.977 -> contribution 8.383
    # hours = 35,686.6 / 365 / 8.383 = 11.66
    be = eco.breakeven(run.base_params(COSTS, "round_trip"), TAX)
    assert float(be["fixed_per_year"]) == pytest.approx(35686.6, rel=1e-5)
    assert float(be["contribution_per_hour"]) == pytest.approx(8.383, rel=1e-4)
    assert float(be["breakeven_hours"]) == pytest.approx(11.66, abs=0.01)


def test_base_one_way_matches_hand_calculation():
    # purchase: 26,206 x 1.2 x 1.09 = 34,277.448; + 350 + ARF 0 + 139,001 + 5,000 = 178,628.448
    # residual: PARF on zero ARF = 0; COE 27,800.2 -> PV 18,816.27; capital 159,812.18 x 0.154722 = 24,726.5
    # + road tax 1,501.55 + parking 12 x 120 x 2 = 2,880 + 4,000 + 900 + 4,000 = 38,008.0
    # gross 28.8 + 0.99/0.6 = 30.45 -> /1.09 x 0.975 = 27.2374
    # variable: (16/100 x 0.5 + 0.04) x 20 + (1.5 + 3)/0.6 = 2.4 + 7.5 = 9.9 -> contribution 17.337
    be = eco.breakeven(run.base_params(COSTS, "one_way"), TAX)
    assert float(be["arf_net"]) == pytest.approx(0.0)
    assert float(be["fixed_per_year"]) == pytest.approx(38008.0, rel=1e-5)
    assert float(be["contribution_per_hour"]) == pytest.approx(17.337, rel=1e-4)
    assert float(be["breakeven_hours"]) == pytest.approx(6.006, abs=0.005)


def test_breakeven_identity_and_directions():
    p = toy()
    be = eco.breakeven(p, TAX)
    assert 365 * float(be["breakeven_hours"]) * float(be["contribution_per_hour"]) == pytest.approx(float(be["fixed_per_year"]))
    base = float(be["breakeven_hours"])
    assert float(eco.breakeven(toy(parking_per_lot_month=200.0), TAX)["breakeven_hours"]) > base
    assert float(eco.breakeven(toy(price_per_hour=12.0), TAX)["breakeven_hours"]) < base
    assert float(eco.breakeven(toy(coe=50000.0), TAX)["breakeven_hours"]) < base
    assert float(eco.breakeven(toy(payment_fee_rate=0.05), TAX)["breakeven_hours"]) > base
    # two lots per car doubles the parking bill
    assert float(eco.fixed_cost_per_year(toy(lots_per_car=2.0), TAX)["parking_per_year"]) == pytest.approx(2400.0)


def test_breakeven_is_infinite_when_each_hour_loses_money():
    be = eco.breakeven(toy(price_per_hour=0.5, price_per_km=0.0, platform_fee_per_booking=0.0), TAX)
    assert math.isinf(float(be["breakeven_hours"]))


def test_subsidy_reduces_fixed_cost_and_grant_closes_the_gap():
    f0 = float(eco.fixed_cost_per_year(toy(), TAX)["fixed_per_year"])
    assert float(eco.fixed_cost_per_year(toy(subsidy_per_year=5000.0), TAX)["fixed_per_year"]) == pytest.approx(f0 - 5000)
    c = eco.contribution_per_hour(toy(), TAX)
    assert float(eco.subsidy_needed_per_year(toy(), TAX, 0)) == pytest.approx(f0)
    assert float(eco.subsidy_needed_per_year(toy(), TAX, 4)) == pytest.approx(f0 - 365 * 4 * c)
    assert float(eco.subsidy_needed_per_year(toy(), TAX, 20)) == 0.0
    grant = float(eco.subsidy_needed_per_year(toy(), TAX, 4))
    assert float(eco.breakeven(toy(subsidy_per_year=grant), TAX)["breakeven_hours"]) == pytest.approx(4.0)


def test_arrays_give_the_same_answer_as_scalars():
    p = toy()
    p["coe"] = np.array([50000.0, 100000.0])
    p["hold_years"] = np.array([6.0, 10.0])
    hours = eco.breakeven(p, TAX)["breakeven_hours"]
    for i, (coe, hold) in enumerate([(50000.0, 6.0), (100000.0, 10.0)]):
        assert hours[i] == pytest.approx(float(eco.breakeven(toy(coe=coe, hold_years=hold), TAX)["breakeven_hours"]))


# ------------------------------------------------------------------ peer-to-peer

def test_p2p_owner_hand_worked():
    q = {"day_price": 80.0, "commission_rate": 0.25, "incremental_cost_per_rented_day": 10.0,
         "owner_parking_per_month": 110.0, "owner_insurance_per_year": 1800.0,
         "weekend_days_per_year": 104.0, "public_holidays_per_year": 11.0}
    out = eco.p2p_owner(q, TAX, ownership_cost_per_year=12000.0, road_tax_per_year=600.0)
    assert out["owner_net_per_rented_day"] == pytest.approx(50.0)          # 80 x 0.75 - 10
    assert out["platform_take_per_rented_day"] == pytest.approx(20.0)
    assert out["standing_cost_per_month"] == pytest.approx(310.0)          # 110 + (600 + 1,800) / 12
    assert out["full_cost_per_month"] == pytest.approx(1310.0)             # + 12,000 / 12
    assert out["days_to_cover_standing"] == pytest.approx(6.2)
    assert out["days_to_cover_full"] == pytest.approx(26.2)
    assert out["weekend_rule_cap_days_per_month"] == pytest.approx(115 / 12)
    assert out["share_of_full_cost_at_cap"] == pytest.approx(115 / 12 * 50 / 1310)
    assert out["share_of_full_cost_every_day"] == pytest.approx(365 / 12 * 50 / 1310)


# ------------------------------------------------------------------ pipeline pieces

def test_monte_carlo_is_reproducible_and_ordered():
    a = run.monte_carlo(COSTS, "round_trip", TAX)
    b = run.monte_carlo(COSTS, "round_trip", TAX)
    assert a == b
    h = a["breakeven_hours"]
    assert h["p10"] < h["p50"] < h["p90"]
    assert a["breakeven_utilisation"]["p50"] == pytest.approx(h["p50"] / 24)
    s = a["share_breaking_even_within_hours"]
    assert 0 <= s["4"] <= s["6"] <= s["8"] <= s["10"] <= 1
    # the base case sits inside the simulated range
    base = float(eco.breakeven(run.base_params(COSTS, "round_trip"), TAX)["breakeven_hours"])
    assert h["p10"] < base < h["p90"]


def test_monte_carlo_draws_stay_inside_declared_ranges():
    # with every range collapsed to its base value and COE fixed, the simulation equals the base case
    costs = run.load("costs.yaml")
    for v in costs["modalities"]["one_way"].values():
        if isinstance(v, dict) and "low" in v:
            v["low"], v["high"] = v["base"] - 1e-9, v["base"] + 1e-9
    costs["coe"]["cat_a_12m_min"]["value"] = costs["coe"]["cat_a_12m_max"]["value"] = costs["coe"]["cat_a_latest"]["value"]
    costs["monte_carlo"]["draws"] = 50
    mc = run.monte_carlo(costs, "one_way", TAX)
    base = float(eco.breakeven(run.base_params(costs, "one_way"), TAX)["breakeven_hours"])
    assert mc["breakeven_hours"]["p10"] == pytest.approx(base, rel=1e-6)
    assert mc["breakeven_hours"]["p90"] == pytest.approx(base, rel=1e-6)


def test_levers_move_the_right_way():
    rows = {r["id"]: r for r in run.lever_cases(COSTS, "round_trip", TAX)}
    assert rows["base"]["change_in_hours"] == 0.0
    assert rows["park_free"]["breakeven_hours"] < rows["park_tier1_surface"]["breakeven_hours"] \
        < rows["park_tier1_sheltered"]["breakeven_hours"] < rows["base"]["breakeven_hours"] \
        < rows["park_restricted"]["breakeven_hours"]
    assert rows["coe_relief"]["breakeven_hours"] < rows["coe_12m_min"]["breakeven_hours"] < rows["base"]["breakeven_hours"]
    # free parking removes exactly the parking bill: 12 x 120 / 365 = 3.945 a day
    assert rows["base"]["fixed_per_day"] - rows["park_free"]["fixed_per_day"] == pytest.approx(1440 / 365)
    assert rows["park_free"]["change_in_hours"] == pytest.approx(
        rows["park_free"]["breakeven_hours"] - rows["base"]["breakeven_hours"])
    # December 2026 premium: between the twelve-month low and the November record
    assert rows["coe_12m_min"]["breakeven_hours"] < rows["coe_dec_2026"]["breakeven_hours"] < rows["base"]["breakeven_hours"]
    ow = {r["id"]: r for r in run.lever_cases(COSTS, "one_way", TAX)}
    assert ow["lots_dedicated"]["breakeven_hours"] < ow["base"]["breakeven_hours"] < ow["rebates_2027"]["breakeven_hours"]
    # five free minutes of a 36-minute booking: 28.80 x 31 / 36 = 24.80 an hour
    free = run.base_params(COSTS, "one_way")
    free["price_per_hour"] = 24.8
    assert ow["free_minutes"]["breakeven_hours"] == pytest.approx(float(eco.breakeven(free, TAX)["breakeven_hours"]))
    # 2027: ARF 28,688.4 - 20,000 = 8,688.4 payable, no EEAI
    p = run.base_params(COSTS, "one_way")
    p.update({"ves_rebate": 20000.0, "eeai": False})
    assert float(eco.fixed_cost_per_year(p, TAX)["arf_net"]) == pytest.approx(8688.4)


def test_tornado_sorted_and_matches_direct_evaluation():
    rows = run.tornado(COSTS, "round_trip", TAX)
    swings = [r["swing"] for r in rows]
    assert swings == sorted(swings, reverse=True)
    r = next(x for x in rows if x["param"] == "price_per_hour")
    p = run.base_params(COSTS, "round_trip")
    p["price_per_hour"] = 5.0
    assert r["hours_at_low"] == pytest.approx(float(eco.breakeven(p, TAX)["breakeven_hours"]))
    assert r["hours_at_low"] > r["hours_at_high"]
    assert r["swing"] == pytest.approx(r["hours_at_low"] - r["hours_at_high"])


def test_p2p_pipeline_uses_private_owner_terms():
    out = run.p2p(COSTS, TAX)["base"]
    # 75 x 0.75 - 10 = 46.25; standing = 110 + (683.077 + 1,700) / 12 = 308.59
    assert out["owner_net_per_rented_day"] == pytest.approx(46.25)
    assert out["standing_cost_per_month"] == pytest.approx(308.59, abs=0.01)
    # owner: no dealer margin, 10 years at 3%: price 180,188.752; residual 5% x 17,694 = 884.7
    # PV 884.7 / 1.343916 = 658.30; CRF(3%, 10) = 0.117231 -> 21,046.4 a year
    assert out["ownership_capital_per_year"] == pytest.approx(21046.4, rel=1e-5)
    assert out["days_to_cover_full"] > 30


def test_monte_carlo_uses_the_base_as_the_triangular_mode():
    # only price_per_hour varies, symmetric 5 / 8 / 11: the median draw is 8, and breakeven hours fall
    # monotonically with price, so the median breakeven equals the breakeven at the base price
    costs = run.load("costs.yaml")
    for k, v in costs["modalities"]["round_trip"].items():
        if isinstance(v, dict) and "low" in v and k != "price_per_hour":
            v["low"], v["high"] = v["base"] - 1e-9, v["base"] + 1e-9
    costs["coe"]["cat_a_12m_min"]["value"] = costs["coe"]["cat_a_12m_max"]["value"] = costs["coe"]["cat_a_latest"]["value"]
    costs["monte_carlo"]["draws"] = 20000
    mc = run.monte_carlo(costs, "round_trip", TAX)
    base = float(eco.breakeven(run.base_params(costs, "round_trip"), TAX)["breakeven_hours"])
    assert mc["breakeven_hours"]["p50"] == pytest.approx(base, rel=0.01)


def test_coe_relief_lever_is_half_the_premium():
    rows = {r["id"]: r for r in run.lever_cases(COSTS, "round_trip", TAX)}
    p = run.base_params(COSTS, "round_trip")
    p["coe"] = 139001 * 0.5
    assert rows["coe_relief"]["breakeven_hours"] == pytest.approx(float(eco.breakeven(p, TAX)["breakeven_hours"]))
