"""
projection_policy.py -- projecting the plateau and its policy content.

Section 7 of the paper.

  (A) Plateau projections.  For each technology we project cost to 2060 under
      the models estimated in Section 3, and report the *identified set* rather
      than a point forecast: the range of terminal costs consistent with the
      data at the 5% level, given that the floor parameter is only set
      identified (Section 4).  The plateau date is the year in which the annual
      rate of cost decline first falls below 1%.

  (B) The fossil crossover.  We compare projected clean costs with the cost of
      the fossil alternative, and identify the critical terminal cost c* below
      which decarbonising the power sector is privately optimal for a country
      acting alone.

  (C) The coordination threshold.  If clean generation is cheaper than fossil
      generation at the margin, decarbonising the power sector ceases to be a
      public-goods problem: no international transfer or sanction is needed to
      sustain it.  We compute, for each country in the IRENA cost sample, the
      gap between its national clean LCOE and the fossil benchmark, and the
      share of world electricity demand for which the crossover has already
      occurred.

  (D) Carbon-price equivalence.  The carbon price that would have been required
      to induce the observed cost decline, and the price implied by the
      remaining gap.

Outputs: output/tables/t14_*.csv ... t17_*.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import least_squares

import config as CFG
from analysis_learning import fit_two_component, fit_floor, two_component, hac_ols

# IRENA (2024) reports the 2023 global weighted-average cost range for newly
# commissioned fossil-fired generation. We use the midpoint as the benchmark
# and carry the range through as a sensitivity.
FOSSIL_LCOE_LO, FOSSIL_LCOE_HI = 0.045, 0.191      # 2023 USD/kWh
FOSSIL_LCOE_MID = 0.5 * (FOSSIL_LCOE_LO + FOSSIL_LCOE_HI)

# Integration cost added to variable renewables at high penetration. Range from
# the systems literature; carried as a sensitivity band.
INTEGRATION_LO, INTEGRATION_HI = 0.010, 0.040      # 2023 USD/kWh


# ===========================================================================
# (A) plateau projections
# ===========================================================================
def _fit_floor_fixed(lq, lc, phi):
    """Fit the floor model c = phi + exp(lc0 - beta*lq) holding phi fixed."""
    def resid(th):
        return np.log(phi + np.exp(th[0] - th[1] * lq)) - lc
    best, bc = None, np.inf
    for beta0 in (0.05, 0.2, 0.5, 1.0):
        try:
            r = least_squares(resid, [lc.max(), beta0],
                              bounds=([-50, 0.0], [50, 3.0]), max_nfev=4000)
        except Exception:
            continue
        if r.cost < bc:
            best, bc = r, r.cost
    return best.x, float(2 * bc)


def identified_floor_set(lq, lc, n_grid: int = 60):
    """The set of cost floors the data cannot reject at the 5% level.

    The floor phi is only set identified (Section 4): the data are consistent
    with a wide range of terminal costs.  We therefore report the identified
    set rather than a point estimate.  For each candidate phi on a grid running
    from zero to just below the last observed cost, we fit the remaining two
    parameters and test the restriction against the unconstrained floor model.
    """
    cmin = float(np.exp(lc).min())
    _, ssr_u = fit_floor(lq, lc, cmin)
    n, k = len(lc), 3
    grid = np.linspace(0.0, 0.995 * cmin, n_grid)
    rows = []
    for phi in grid:
        th, ssr_r = _fit_floor_fixed(lq, lc, phi)
        F = (ssr_r - ssr_u) / 1 / (ssr_u / (n - k))
        rows.append({"phi": phi, "beta": th[1], "lc0": th[0], "ssr": ssr_r,
                     "F": max(F, 0.0),
                     "p": 1 - stats.f.cdf(max(F, 0.0), 1, n - k)})
    d = pd.DataFrame(rows)
    admissible = d[d.p > 0.05]
    return d, admissible


def deployment_path(g, to_year: int, decay: float = 0.03):
    """Forward path for log cumulative deployment.

    Deployment growth has decelerated in every technology we study (Section 4),
    so we let the log growth rate decay geometrically rather than holding it
    fixed; holding it fixed would overstate future experience accumulation and
    therefore overstate future cost declines under Wright's law.
    """
    recent = g.tail(11)
    m0 = float(sm.OLS(recent.ln_q.values,
                      sm.add_constant(recent.year.values - recent.year.min())
                      ).fit().params[1])
    years = np.arange(int(g.year.iloc[-1]) + 1, to_year + 1)
    lq, rate = [], m0
    cur = float(g.ln_q.iloc[-1])
    for _ in years:
        cur += rate
        lq.append(cur)
        rate *= (1 - decay)
    return years, np.array(lq), m0


def plateau_table(tc: pd.DataFrame, to_year: int = 2060) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Project each technology under the admissible floors.

    Projections are anchored at the last observed cost rather than at the
    fitted value, so that the 2024 starting point of every path is the actual
    2024 cost.  Only the projected *rate* of change comes from the model.
    """
    rows, sets = [], []
    for tech in ("solar_module", "onshore_wind", "offshore_wind"):
        g = (tc[tc.technology == tech].dropna(subset=["ln_c", "ln_q"])
             .sort_values("year").reset_index(drop=True))
        lq, lc = g.ln_q.values, g.ln_c.values
        c_last, lq_last = float(np.exp(lc[-1])), float(lq[-1])
        years, lqf, m0 = deployment_path(g, to_year)

        d_set, adm = identified_floor_set(lq, lc)
        sets.append(d_set.assign(technology=tech, label=g.label.iloc[0],
                                 cost_2024=c_last))

        # candidate paths: Wright, and the smallest / largest admissible floors
        mW = sm.OLS(lc, sm.add_constant(lq)).fit()
        bW = float(-mW.params[1])
        cands = [("Wright (no floor)", 0.0, bW)]
        if len(adm):
            for tag, r in [("lowest admissible floor", adm.iloc[0]),
                           ("highest admissible floor", adm.iloc[-1])]:
                cands.append((tag, float(r.phi), float(r.beta)))

        for name, phi, beta in cands:
            if phi <= 0:
                path = c_last * np.exp(-beta * (lqf - lq_last))
            else:
                # anchor the decaying part at the last observation
                a = max(c_last - phi, 1e-12)
                path = phi + a * np.exp(-beta * (lqf - lq_last))
            dec = -np.diff(np.log(np.concatenate([[c_last], path])))
            idx = np.where(dec < CFG.PLATEAU_THRESHOLD)[0]
            rows.append({
                "technology": tech, "label": g.label.iloc[0], "model": name,
                "floor_phi": phi, "beta": beta,
                "cost_2024": c_last,
                "cost_2035": float(path[years == 2035][0]),
                "cost_2050": float(path[years == 2050][0]),
                "cost_2060": float(path[-1]),
                "pct_of_2024_in_2050": 100 * float(path[years == 2050][0]) / c_last,
                "plateau_year": int(years[idx[0]]) if len(idx) else np.nan,
                "deploy_growth_now": m0,
            })
    return pd.DataFrame(rows), pd.concat(sets, ignore_index=True)


# ===========================================================================
# (B)-(C) crossover and the coordination threshold
# ===========================================================================
def crossover() -> tuple[pd.DataFrame, pd.DataFrame]:
    lcoe = pd.read_csv(CFG.RAW / "owid_lcoe_by_technology.csv")
    energy = pd.read_csv(CFG.RAW / "owid_energy_data.csv")

    latest = (lcoe[lcoe.code.notna() & (lcoe.entity != "World")]
              .sort_values("year").groupby("entity").tail(1))
    dem = (energy.rename(columns={"iso_code": "iso3"})
           [["iso3", "year", "electricity_demand"]].dropna())
    dem = dem[dem.year == 2024][["iso3", "electricity_demand"]]
    world_demand = float(energy[(energy.country == "World") &
                                (energy.year == 2024)].electricity_demand.iloc[0])

    d = latest.rename(columns={"code": "iso3"}).merge(dem, on="iso3", how="left")
    d["cheapest_clean"] = d[["solar_photovoltaic", "onshore_wind"]].min(axis=1)
    d = d.dropna(subset=["cheapest_clean"])

    rows = []
    for integ in (0.0, INTEGRATION_LO, INTEGRATION_HI):
        for fossil in (FOSSIL_LCOE_LO, FOSSIL_LCOE_MID, FOSSIL_LCOE_HI):
            below = d.cheapest_clean + integ < fossil
            share = (d.loc[below, "electricity_demand"].sum() / world_demand * 100)
            rows.append({"integration_cost": integ, "fossil_benchmark": fossil,
                         "n_countries": int(below.sum()),
                         "n_total": len(d),
                         "pct_countries": 100 * below.mean(),
                         "pct_world_demand": share})
    return pd.DataFrame(rows), d[["entity", "iso3", "year", "solar_photovoltaic",
                                  "onshore_wind", "cheapest_clean",
                                  "electricity_demand"]]


# ===========================================================================
# (D) carbon-price equivalence
# ===========================================================================
def carbon_price_equivalence(tc: pd.DataFrame) -> pd.DataFrame:
    """The carbon price that would close the remaining clean-fossil cost gap.

    A gap of dC USD/kWh is closed by a carbon price tau (USD/tCO2) when
    tau * I = dC, with I the emissions intensity of the displaced generation
    (tCO2/kWh).  Reported for coal and gas displacement.
    """
    lcoe = pd.read_csv(CFG.RAW / "owid_lcoe_by_technology.csv")
    w = lcoe[lcoe.entity == "World"].sort_values("year")
    latest = w[w.year == w.year.max()].iloc[0]

    rows = []
    for tech, col in [("Solar PV", "solar_photovoltaic"),
                      ("Onshore wind", "onshore_wind"),
                      ("Offshore wind", "offshore_wind")]:
        c = float(latest[col])
        for integ_name, integ in [("none", 0.0),
                                  ("low", INTEGRATION_LO),
                                  ("high", INTEGRATION_HI)]:
            # the mid benchmark is the global average of new fossil build; the
            # low benchmark is the cheapest new fossil, which is the demanding
            # comparison and the one that binds in gas-rich systems
            for fb_name, fb in [("mid", FOSSIL_LCOE_MID), ("low", FOSSIL_LCOE_LO)]:
                gap = (c + integ) - fb
                rows.append({
                    "technology": tech, "clean_lcoe_2024": c,
                    "integration": integ_name, "integration_cost": integ,
                    "fossil_case": fb_name, "fossil_benchmark": fb,
                    "gap_usd_per_kwh": gap,
                    "carbon_price_coal": gap / (820e-6) if gap > 0 else 0.0,
                    "carbon_price_gas": gap / (490e-6) if gap > 0 else 0.0,
                })
    return pd.DataFrame(rows)


# ===========================================================================
def main() -> None:
    print("=" * 74)
    print("Projecting the plateau and its policy content")
    print("=" * 74)
    tc = pd.read_csv(CFG.PROC / "tech_costs.csv")

    print("\n[14] Plateau projections to 2060")
    pt, fsets = plateau_table(tc)
    pt.to_csv(CFG.TAB / "t14_plateau_projection.csv", index=False)
    fsets.to_csv(CFG.PROC / "floor_identified_sets.csv", index=False)
    print(pt.round(4).to_string(index=False))
    print("\n  Identified set for the cost floor (share of 2024 cost):")
    for tech, g in fsets.groupby("technology"):
        adm = g[g.p > 0.05]
        c24 = g.cost_2024.iloc[0]
        if len(adm):
            print(f"    {tech:14s} phi in [{adm.phi.min():.4f}, {adm.phi.max():.4f}] "
                  f"= [{100*adm.phi.min()/c24:.0f}%, {100*adm.phi.max()/c24:.0f}%] "
                  f"of the 2024 cost")

    print("\n[15] Crossover: where is clean already cheaper than fossil?")
    cx, detail = crossover()
    cx.to_csv(CFG.TAB / "t15_crossover.csv", index=False)
    detail.to_csv(CFG.PROC / "country_crossover_detail.csv", index=False)
    print(cx.round(3).to_string(index=False))

    print("\n[16] Carbon-price equivalence of the remaining gap")
    cp = carbon_price_equivalence(tc)
    cp.to_csv(CFG.TAB / "t16_carbon_price.csv", index=False)
    print(cp.round(3).to_string(index=False))

    print("\nTables written to", CFG.TAB)


if __name__ == "__main__":
    main()
