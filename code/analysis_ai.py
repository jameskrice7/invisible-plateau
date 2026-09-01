"""
analysis_ai.py -- the direction and effect of AI in energy research.

Section 6 of the paper.

  (A) Global diffusion of AI methods into clean and fossil energy research,
      1996-2024, and the "clean-directedness" gap between them.  Directed
      technical change (Acemoglu et al. 2012) predicts that innovation follows
      market size unless policy intervenes; we test whether AI is an exception.

  (B) Country-year panels.  Does national AI research intensity in clean energy
      predict faster cost declines, faster deployment, or falling grid carbon
      intensity?  Specifications use country and year fixed effects with
      standard errors clustered by country, plus a shift-share instrument that
      interacts pre-2006 exposure (a country's share of world clean-energy
      research before the deep-learning era) with the global AI compute
      frontier.

  (C) The AI electricity break-even.  AI's own data-centre demand offsets part
      of any acceleration it delivers.  We compute how large the cost-decline
      effect must be for AI to pay for its own electricity.

Outputs: output/tables/t10_*.csv ... t13_*.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import config as CFG

pd.options.mode.chained_assignment = None


# ===========================================================================
# (A) global diffusion and direction
# ===========================================================================
def global_direction() -> tuple[pd.DataFrame, pd.DataFrame]:
    g = pd.read_csv(CFG.PROC / "ai_global.csv")
    g["t"] = g.year - g.year.min()
    g["post2012"] = (g.year >= CFG.AI_ERA_START).astype(int)

    rows = []
    for name, col in [("clean", "ai_clean"), ("clean (narrow AI query)", "ai_clean_narrow"),
                      ("clean, ex. forecasting topic", "ai_clean_nomech"),
                      ("fossil", "ai_fossil")]:
        # the narrow (deep-learning-only) query is exactly zero in some early
        # years, so the log-linear trend is fitted on years with positive counts
        s = g[["t", "post2012", col]][g[col] > 0]
        y = np.log(s[col].values)
        m = sm.OLS(y, sm.add_constant(np.column_stack([s.t, s.post2012 * s.t]))).fit(
            cov_type="HAC", cov_kwds={"maxlags": 3})
        rows.append({"series": name, "n_years": len(s),
                     "level_1996": g[col].iloc[0], "level_2024": g[col].iloc[-1],
                     "ratio": g[col].iloc[-1] / g[col].iloc[0]
                     if g[col].iloc[0] > 0 else np.nan,
                     "trend_pre2012": m.params[1], "trend_break": m.params[2],
                     "t_break": m.tvalues[2], "p_break": m.pvalues[2]})
    diffusion = pd.DataFrame(rows)

    # Is AI clean-directed?  Test the gap.
    g["gap"] = g.ai_clean - g.ai_fossil
    g["lgap"] = np.log(g.ai_clean) - np.log(g.ai_fossil)
    m = sm.OLS(g.gap.values, sm.add_constant(g.t.values)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3})
    direction = pd.DataFrame([{
        "mean_gap": g.gap.mean(),
        "gap_1996": g.gap.iloc[0], "gap_2024": g.gap.iloc[-1],
        "n_years_gap_negative": int((g.gap < 0).sum()), "n_years": len(g),
        "gap_trend": m.params[1], "t": m.tvalues[1], "p": m.pvalues[1],
        "mean_log_ratio": g.lgap.mean(),
        "t_log_ratio": sm.OLS(g.lgap.values, np.ones(len(g))).fit(
            cov_type="HAC", cov_kwds={"maxlags": 3}).tvalues[0],
    }])
    return diffusion, direction


# ===========================================================================
# (B) country panels
# ===========================================================================
def _panel_fe(df, y, x, controls=(), label=""):
    """Two-way fixed effects OLS with country-clustered standard errors."""
    d = df.dropna(subset=[y, x] + list(controls)).copy()
    if d.iso3.nunique() < 5 or len(d) < 40:
        return None
    rhs = " + ".join([x] + list(controls))
    f = f"{y} ~ {rhs} + C(iso3) + C(year)"
    m = smf.ols(f, data=d).fit(cov_type="cluster",
                               cov_kwds={"groups": d.iso3})
    return {"spec": label, "outcome": y, "regressor": x,
            "n": int(m.nobs), "countries": d.iso3.nunique(),
            "coef": m.params[x], "se": m.bse[x], "t": m.tvalues[x],
            "p": m.pvalues[x], "r2": m.rsquared}


def _panel_iv(df, y, x, z, controls=(), label=""):
    """Two-stage least squares with two-way fixed effects, done manually so the
    first stage can be reported."""
    d = df.dropna(subset=[y, x, z] + list(controls)).copy()
    if d.iso3.nunique() < 5 or len(d) < 40:
        return None
    ctrl = (" + " + " + ".join(controls)) if controls else ""
    first = smf.ols(f"{x} ~ {z}{ctrl} + C(iso3) + C(year)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d.iso3})
    d["_xhat"] = first.fittedvalues
    second = smf.ols(f"{y} ~ _xhat{ctrl} + C(iso3) + C(year)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d.iso3})
    return {"spec": label, "outcome": y, "regressor": x, "instrument": z,
            "n": int(second.nobs), "countries": d.iso3.nunique(),
            "first_stage_coef": first.params[z], "first_stage_t": first.tvalues[z],
            "first_stage_F": first.tvalues[z] ** 2,
            "coef": second.params["_xhat"], "se": second.bse["_xhat"],
            "t": second.tvalues["_xhat"], "p": second.pvalues["_xhat"]}


def country_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_csv(CFG.PROC / "country_panel.csv")
    p = p.sort_values(["iso3", "year"])
    g = p.groupby("iso3")
    p["ai_clean_l1"] = g.ai_clean.shift(1)
    p["ai_clean_l3"] = g.ai_clean.shift(3)
    p["ln_clean_all_l1"] = g.ln_clean_all.shift(1)
    p["d_ln_wind_gw"] = g.ln_wind_gw.diff()
    p["ln_gdp_l1"] = g.ln_gdp.shift(1)

    ols, iv = [], []
    specs = [
        ("d_ln_lcoe_wind", "Onshore wind LCOE growth"),
        ("d_ln_lcoe_solar", "Solar LCOE growth"),
        ("d_ln_solar_gw", "Solar capacity growth"),
        ("d_ln_wind_gw", "Wind capacity growth"),
        ("d_co2_per_kwh", "Change in grid carbon intensity"),
    ]
    for y, lab in specs:
        for x, xlab in [("ai_clean_l1", "AI intensity (t-1)"),
                        ("ai_clean_l3", "AI intensity (t-3)")]:
            r = _panel_fe(p, y, x, controls=("ln_gdp_l1", "ln_clean_all_l1"),
                          label=f"{lab} | {xlab}")
            if r:
                ols.append(r)
        r = _panel_iv(p, y, "ai_clean_l1", "shift_share",
                      controls=("ln_gdp_l1", "ln_clean_all_l1"),
                      label=f"{lab} | IV")
        if r:
            iv.append(r)
    return pd.DataFrame(ols), pd.DataFrame(iv)


# ===========================================================================
# (C) AI's electricity break-even
# ===========================================================================
def ai_energy_breakeven() -> pd.DataFrame:
    """How much faster must clean costs fall for AI to pay for its own power?

    AI's data-centre demand adds electricity consumption D (TWh/yr).  On a grid
    with carbon intensity I (tCO2/TWh) that is an emissions debit.  Against it,
    suppose AI raises the annual rate of clean cost decline by dg, which brings
    forward clean deployment and displaces fossil generation.  We compute the
    displaced generation required to offset the debit, and express it as the
    share of projected clean generation growth that must be attributable to AI.
    """
    energy = pd.read_csv(CFG.RAW / "owid_energy_data.csv")
    w = energy[energy.country == "World"]
    ci = pd.read_csv(CFG.RAW / "owid_carbon_intensity.csv")
    ci_w = ci[ci.entity == "World"].sort_values("year")

    intensity_2024 = float(ci_w[ci_w.year == 2024].co2_intensity__gco2_kwh.iloc[0])
    low_carbon_2024 = float(w[w.year == 2024].low_carbon_electricity.iloc[0])
    demand_2024 = float(w[w.year == 2024].electricity_demand.iloc[0])

    rows = []
    for year, dc in [(2024, CFG.DC_TWH_2024), (2030, CFG.DC_TWH_2030)]:
        # emissions debit if marginal data-centre power has grid average intensity
        debit_gt = dc * intensity_2024 * 1e-6      # TWh * gCO2/kWh -> MtCO2 -> Gt
        # generation that must be displaced from coal / gas to offset it
        offset_coal = debit_gt / CFG.GT_PER_TWH_COAL
        offset_gas = debit_gt / CFG.GT_PER_TWH_GAS
        rows.append({
            "year": year, "datacentre_twh": dc,
            "grid_intensity_gco2_kwh": intensity_2024,
            "emissions_debit_gtco2": debit_gt,
            "twh_coal_to_offset": offset_coal,
            "twh_gas_to_offset": offset_gas,
            "share_of_world_demand_pct": 100 * dc / demand_2024,
            "share_of_low_carbon_gen_pct": 100 * offset_coal / low_carbon_2024,
        })
    return pd.DataFrame(rows)


# ===========================================================================
def main() -> None:
    print("=" * 74)
    print("The direction and effect of AI in energy research")
    print("=" * 74)

    print("\n[10] Global diffusion of AI methods into energy research")
    diff, direction = global_direction()
    diff.to_csv(CFG.TAB / "t10_ai_diffusion.csv", index=False)
    direction.to_csv(CFG.TAB / "t10_ai_direction.csv", index=False)
    print(diff.round(5).to_string(index=False))
    print("\n  Is AI clean-directed?")
    print(direction.round(5).to_string(index=False))

    print("\n[11] Country panel, two-way FE")
    ols, iv = country_panels()
    ols.to_csv(CFG.TAB / "t11_panel_ols.csv", index=False)
    iv.to_csv(CFG.TAB / "t11_panel_iv.csv", index=False)
    print(ols.round(4).to_string(index=False))
    print("\n[12] Country panel, shift-share IV")
    print(iv.round(4).to_string(index=False))

    print("\n[13] AI electricity break-even")
    be = ai_energy_breakeven()
    be.to_csv(CFG.TAB / "t13_ai_energy.csv", index=False)
    print(be.round(3).to_string(index=False))

    print("\nTables written to", CFG.TAB)


if __name__ == "__main__":
    main()
