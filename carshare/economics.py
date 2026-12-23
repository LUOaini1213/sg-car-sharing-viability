"""Per-car unit economics and breakeven for car-sharing modalities.

All functions accept floats or numpy arrays, so the Monte Carlo reuses the same
arithmetic as the base case. Money is SGD; published prices include GST.
"""
from __future__ import annotations

import numpy as np

HOURS_PER_DAY = 24.0
DAYS_PER_YEAR = 365.0


def arf(omv, tiers):
    """Additional Registration Fee: marginal rates on OMV bands."""
    omv = np.asarray(omv, dtype=float)
    total = np.zeros_like(omv)
    lower = 0.0
    for upper, rate in tiers:
        top = omv if upper is None else np.minimum(omv, upper)
        total = total + np.clip(top - lower, 0.0, None) * rate
        if upper is None:
            break
        lower = upper
    return total


def net_arf(arf_gross, ves_rebate, eeai_on, tax):
    """ARF payable after the VES rebate and (for EVs) the EEAI rebate; never below zero."""
    after_ves = np.clip(np.asarray(arf_gross, dtype=float) - ves_rebate, 0.0, None)
    if not eeai_on:
        return after_ves
    eeai = np.minimum(np.minimum(tax["eeai_rate"] * arf_gross, tax["eeai_cap"]), after_ves)
    return after_ves - eeai


def purchase_cost(omv, coe, dealer_margin, arf_net, tax):
    """Cost to put one new car on the road: OMV, excise duty, GST, fees, ARF, COE, margin."""
    duty_paid = omv * (1.0 + tax["excise_duty_rate"])
    return duty_paid * (1.0 + tax["gst_rate"]) + tax["registration_fee"] + arf_net + coe + dealer_margin


def parf_share(age_years, schedule):
    """Share of ARF rebated on deregistration at a given age (zero beyond the last band)."""
    age = np.asarray(age_years, dtype=float)
    conds = [age <= max_age for max_age, _ in schedule]
    return np.select(conds, [s for _, s in schedule], default=0.0)


def residual_value(arf_net, coe, hold_years, tax):
    """Deregistration value: capped PARF rebate plus COE rebate for the unused months."""
    parf = np.minimum(parf_share(hold_years, tax["parf_schedule"]) * arf_net, tax["parf_cap"])
    unused = np.clip(1.0 - np.asarray(hold_years, dtype=float) * 12.0 / tax["coe_term_months"], 0.0, None)
    return parf + coe * unused


def capital_recovery_factor(rate, years):
    return rate / (1.0 - (1.0 + rate) ** (-years))


def annual_capital_cost(purchase, residual, rate, years):
    """Level annual cost of owning the car: (price - PV of residual) x capital recovery factor."""
    return (purchase - residual / (1.0 + rate) ** years) * capital_recovery_factor(rate, years)


def road_tax_annual(powertrain, size, tax):
    """Annual road tax. Only the bands read on the LTA page are implemented."""
    m = tax["road_tax_multiplier"]
    if powertrain == "petrol":
        if not 1000 < size <= 1600:
            raise ValueError("petrol road tax implemented for 1,000 < cc <= 1,600 only")
        six_month = (250.0 + 0.375 * (size - 1000.0)) * m
    elif powertrain == "ev":
        if not 30 < size <= 230:
            raise ValueError("EV road tax implemented for 30 < kW <= 230 only")
        six_month = (250.0 + 3.75 * (size - 30.0)) * m + tax["ev_road_tax_flat_6m"]
    else:
        raise ValueError(powertrain)
    return 2.0 * six_month


def fixed_cost_per_year(p, tax):
    """Annual cost that does not vary with use, and its parts."""
    gross = arf(p["omv"], tax["arf_tiers"])
    net = net_arf(gross, p["ves_rebate"], p["eeai"], tax)
    price = purchase_cost(p["omv"], p["coe"], p["dealer_margin"], net, tax)
    resid = residual_value(net, p["coe"], p["hold_years"], tax)
    capital = annual_capital_cost(price, resid, p["finance_rate"], p["hold_years"])
    road_tax = road_tax_annual(p["powertrain"], p["size"], tax)
    parking = 12.0 * p["parking_per_lot_month"] * p["lots_per_car"]
    total = (capital + road_tax + parking + p["insurance_per_year"] + p["tech_per_year"]
             + p["overhead_per_year"] - p.get("subsidy_per_year", 0.0))
    return {"arf_gross": gross, "arf_net": net, "purchase_cost": price, "residual_value": resid,
            "capital_per_year": capital, "road_tax_per_year": road_tax, "parking_per_year": parking,
            "fixed_per_year": total}


def revenue_per_hour_gross(p):
    """Customer payment per rented hour, GST included."""
    return (p["price_per_hour"] + p["price_per_km"] * p["km_per_rented_hour"]
            + p["platform_fee_per_booking"] / p["avg_booking_hours"])


def variable_cost_per_hour(p):
    energy_per_km = p["energy_per_100km"] / 100.0 * p["energy_price"] * (1.0 - p["energy_discount"])
    per_km = energy_per_km + p["maintenance_per_km"]
    per_booking = p["cleaning_per_booking"] + p["relocation_per_booking"]
    return per_km * p["km_per_rented_hour"] + per_booking / p["avg_booking_hours"]


def contribution_per_hour(p, tax):
    """Net-of-GST revenue per rented hour, less payment fees and variable cost."""
    net_revenue = revenue_per_hour_gross(p) / (1.0 + tax["gst_rate"])
    return net_revenue * (1.0 - p["payment_fee_rate"]) - variable_cost_per_hour(p)


def breakeven(p, tax):
    """Rented hours per car-day at which contribution covers fixed cost."""
    fixed = fixed_cost_per_year(p, tax)
    contrib = contribution_per_hour(p, tax)
    fixed_day = fixed["fixed_per_year"] / DAYS_PER_YEAR
    with np.errstate(divide="ignore", invalid="ignore"):
        hours = np.where(np.asarray(contrib) > 0, fixed_day / contrib, np.inf)
    hours = np.where(np.asarray(fixed_day) <= 0, 0.0, hours)
    out = dict(fixed)
    out.update({"fixed_per_day": fixed_day, "revenue_per_hour_gross": revenue_per_hour_gross(p),
                "variable_cost_per_hour": variable_cost_per_hour(p), "contribution_per_hour": contrib,
                "breakeven_hours": hours, "breakeven_utilisation": hours / HOURS_PER_DAY,
                "breakeven_revenue_per_car_day": hours * revenue_per_hour_gross(p)})
    return out


def subsidy_needed_per_year(p, tax, target_hours):
    """Annual per-car grant that closes the gap at a given rented-hours level."""
    fixed = fixed_cost_per_year(p, tax)["fixed_per_year"]
    gap = fixed - DAYS_PER_YEAR * target_hours * contribution_per_hour(p, tax)
    return np.clip(gap, 0.0, None)


# ---------------------------------------------------------------- peer-to-peer (owner's view)

def p2p_owner(q, tax, ownership_cost_per_year, road_tax_per_year):
    """Rented days per month an owner needs to cover standing costs and full ownership cost."""
    net_per_day = q["day_price"] * (1.0 - q["commission_rate"]) - q["incremental_cost_per_rented_day"]
    standing_month = q["owner_parking_per_month"] + (road_tax_per_year + q["owner_insurance_per_year"]) / 12.0
    full_month = standing_month + ownership_cost_per_year / 12.0
    cap_days = (q["weekend_days_per_year"] + q["public_holidays_per_year"]) / 12.0
    return {"owner_net_per_rented_day": net_per_day, "standing_cost_per_month": standing_month,
            "full_cost_per_month": full_month,
            "days_to_cover_standing": standing_month / net_per_day,
            "days_to_cover_full": full_month / net_per_day,
            "weekend_rule_cap_days_per_month": cap_days,
            "share_of_full_cost_at_cap": cap_days * net_per_day / full_month,
            "share_of_full_cost_every_day": DAYS_PER_YEAR / 12.0 * net_per_day / full_month,
            "platform_take_per_rented_day": q["day_price"] * q["commission_rate"]}
