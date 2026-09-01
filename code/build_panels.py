"""
build_panels.py -- turn the raw downloads into the analysis datasets.

Outputs (data/processed/):
  solar_long.csv          Solar PV module price and cumulative capacity, 1975-2024
  tech_costs.csv          Cost and cumulative deployment by technology and year
  ai_global.csv           Global AI research intensity and the compute frontier
  country_panel.csv       Country-year panel: costs, deployment, AI intensity,
                          macro controls, emissions intensity
  solar_components.csv    Solar LCOE decomposed into module and residual parts

Run:  python code/build_panels.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C

pd.options.mode.chained_assignment = None


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def crf(rate: float, life: int) -> float:
    """Capital recovery factor: annualises an up-front capital cost."""
    return rate * (1 + rate) ** life / ((1 + rate) ** life - 1)


def _load(name: str) -> pd.DataFrame:
    return pd.read_csv(C.RAW / name)


# ISO2 -> ISO3 crosswalk. OpenAlex reports author countries as ISO2; every other
# source in the package is keyed on ISO3. Covers all countries that appear in
# the IRENA national LCOE data plus the largest research producers.
ISO2_TO_ISO3 = {
    "AR": "ARG", "AU": "AUS", "AT": "AUT", "BE": "BEL", "BR": "BRA", "BG": "BGR",
    "CA": "CAN", "CL": "CHL", "CN": "CHN", "CO": "COL", "CR": "CRI", "HR": "HRV",
    "CY": "CYP", "CZ": "CZE", "DK": "DNK", "DO": "DOM", "EC": "ECU", "EG": "EGY",
    "EE": "EST", "ET": "ETH", "FI": "FIN", "FR": "FRA", "DE": "DEU", "GR": "GRC",
    "HU": "HUN", "IS": "ISL", "IN": "IND", "ID": "IDN", "IR": "IRN", "IQ": "IRQ",
    "IE": "IRL", "IL": "ISR", "IT": "ITA", "JP": "JPN", "JO": "JOR", "KZ": "KAZ",
    "KE": "KEN", "KR": "KOR", "KW": "KWT", "LV": "LVA", "LT": "LTU", "LU": "LUX",
    "MY": "MYS", "MX": "MEX", "MA": "MAR", "NL": "NLD", "NZ": "NZL", "NG": "NGA",
    "NO": "NOR", "OM": "OMN", "PK": "PAK", "PA": "PAN", "PE": "PER", "PH": "PHL",
    "PL": "POL", "PT": "PRT", "QA": "QAT", "RO": "ROU", "RU": "RUS", "SA": "SAU",
    "RS": "SRB", "SG": "SGP", "SK": "SVK", "SI": "SVN", "ZA": "ZAF", "ES": "ESP",
    "LK": "LKA", "SE": "SWE", "CH": "CHE", "TW": "TWN", "TH": "THA", "TN": "TUN",
    "TR": "TUR", "UA": "UKR", "AE": "ARE", "GB": "GBR", "US": "USA", "UY": "URY",
    "UZ": "UZB", "VE": "VEN", "VN": "VNM",
}


# ---------------------------------------------------------------------------
# 1. Solar PV: the long experience curve, 1975-2024
# ---------------------------------------------------------------------------
def build_solar_long() -> pd.DataFrame:
    df = _load("owid_solar_price_capacity.csv")
    df = df[df.entity == "World"][["year", "cost", "cumulative_capacity"]].dropna()
    df = df.rename(columns={"cost": "price_usd_per_w",
                            "cumulative_capacity": "cum_capacity_mw"})
    df = df.sort_values("year").reset_index(drop=True)
    df["ln_c"] = np.log(df.price_usd_per_w)
    df["ln_q"] = np.log(df.cum_capacity_mw)
    df.to_csv(C.PROC / "solar_long.csv", index=False)
    print(f"  solar_long.csv           {len(df):>4} obs  {df.year.min()}-{df.year.max()}  "
          f"price ${df.price_usd_per_w.iloc[0]:.1f}/W -> ${df.price_usd_per_w.iloc[-1]:.3f}/W")
    return df


# ---------------------------------------------------------------------------
# 2. Technology-level cost and deployment panel
# ---------------------------------------------------------------------------
def _reconstruct_wind_capacity(cap_wind: pd.DataFrame) -> pd.DataFrame:
    """Extend cumulative wind capacity back before 2000 using generation.

    IRENA capacity data start in 2000 but IRENA/IRENA-adjacent LCOE data for
    onshore wind start in 1984.  Global wind *generation* is available from the
    Energy Institute series back to the 1980s.  Cumulative capacity and annual
    generation are linked by the average capacity factor,

        G_t (TWh) = Q_t (GW) * CF * 8760 / 1000,

    so Q_t = G_t * 1000 / (CF * 8760).  We estimate a single CF on the
    2000-2024 overlap, where both series are observed, and use it to back-cast.
    The fitted CF and the overlap R^2 are reported so the reader can judge the
    quality of the reconstruction.
    """
    energy = _load("owid_energy_data.csv")
    gen = energy[energy.country == "World"][["year", "wind_electricity"]].dropna()
    gen = gen[gen.wind_electricity > 0]

    merged = gen.merge(cap_wind, on="year", how="inner")
    # implied capacity factor on the overlap (through the origin)
    num = (merged.wind_electricity * merged.capacity_gw).sum()
    den = (merged.capacity_gw ** 2).sum()
    twh_per_gw = num / den                       # TWh per GW per year
    cf = twh_per_gw * 1000 / 8760
    pred = merged.capacity_gw * twh_per_gw
    ss_res = ((merged.wind_electricity - pred) ** 2).sum()
    ss_tot = ((merged.wind_electricity - merged.wind_electricity.mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot
    print(f"    wind back-cast: implied CF = {cf:.3f}, overlap R^2 = {r2:.3f}, "
          f"n = {len(merged)}")

    back = gen[gen.year < cap_wind.year.min()].copy()
    back["capacity_gw"] = back.wind_electricity / twh_per_gw
    back["source"] = "back-cast from generation"
    obs = cap_wind.copy()
    obs["source"] = "IRENA observed"
    out = (pd.concat([back[["year", "capacity_gw", "source"]], obs], ignore_index=True)
           .sort_values("year").reset_index(drop=True))
    return out


def build_tech_costs() -> pd.DataFrame:
    lcoe = _load("owid_lcoe_by_technology.csv")
    lcoe = lcoe[lcoe.entity == "World"]
    cap = _load("owid_capacity_by_technology.csv")

    rows = []
    for tech, (lcoe_col, cap_entity, label) in C.TECHNOLOGIES.items():
        cost = (lcoe[["year", lcoe_col]].dropna()
                .rename(columns={lcoe_col: "cost"}))
        q = (cap[cap.entity == cap_entity][["year", "capacity"]]
             .rename(columns={"capacity": "capacity_gw"}).dropna())

        if tech == "onshore_wind":
            q = _reconstruct_wind_capacity(q)[["year", "capacity_gw"]]

        d = cost.merge(q, on="year", how="inner")
        d["technology"] = tech
        d["label"] = label
        d["cost_unit"] = "2023 USD/kWh"
        rows.append(d)

    # Solar PV modules (price per watt) and lithium-ion cells (price per kWh)
    # enter as separate "technologies" because their long series identify the
    # fast-learning component of system cost.
    sol = build_solar_long()
    rows.append(pd.DataFrame({
        "year": sol.year, "cost": sol.price_usd_per_w,
        "capacity_gw": sol.cum_capacity_mw / 1000.0,
        "technology": "solar_module", "label": "Solar PV module",
        "cost_unit": "2023 USD/W"}))

    bat = _load("owid_battery_prices.csv")
    bat = bat[bat.entity == "World"][["year", "price"]].dropna()
    # cumulative Li-ion cell production is proxied by cumulative EV-battery and
    # storage deployment; OWID does not publish it, so the battery series is
    # used in time-indexed specifications only (capacity left missing).
    rows.append(pd.DataFrame({
        "year": bat.year, "cost": bat.price, "capacity_gw": np.nan,
        "technology": "battery", "label": "Li-ion battery cell",
        "cost_unit": "2023 USD/kWh"}))

    out = pd.concat(rows, ignore_index=True).sort_values(["technology", "year"])
    out["ln_c"] = np.log(out.cost)
    out["ln_q"] = np.log(out.capacity_gw)
    out.to_csv(C.PROC / "tech_costs.csv", index=False)

    print("  tech_costs.csv")
    for t, g in out.groupby("technology"):
        gq = g.dropna(subset=["ln_q"])
        print(f"      {t:14s} {len(g):>3} obs {g.year.min()}-{g.year.max()}"
              f"   (with capacity: {len(gq):>3})")
    return out


# ---------------------------------------------------------------------------
# 3. Solar cost decomposition: module vs everything else
# ---------------------------------------------------------------------------
def build_solar_components() -> pd.DataFrame:
    """Split the solar LCOE into a module part and a residual part.

    The levelized cost of a capital-intensive generator is

        L = (I * CRF + O) / Y,

    with I the installed cost (USD/kW), CRF the capital recovery factor, O the
    annual O&M cost (USD/kW/yr) and Y the annual yield (kWh/kW/yr).  Splitting
    the installed cost into the module M and everything else J gives

        L = M*CRF/Y  +  (J*CRF + O)/Y  ==  L_module + L_residual.

    The module term is observed directly: M is the module price series, and CRF
    and Y are set to IRENA's global weighted-average assumptions.  The residual
    is then L - L_module.  Because CRF and Y are calibrated rather than
    estimated, the *level* of the split depends on those constants; the
    robustness section re-runs the decomposition across a grid of them and the
    qualitative conclusion (a fast module component and a slower residual) is
    unchanged.
    """
    lcoe = _load("owid_lcoe_by_technology.csv")
    lcoe = lcoe[lcoe.entity == "World"][["year", "solar_photovoltaic"]].dropna()
    lcoe = lcoe.rename(columns={"solar_photovoltaic": "lcoe"})

    sol = pd.read_csv(C.PROC / "solar_long.csv")
    d = lcoe.merge(sol[["year", "price_usd_per_w", "cum_capacity_mw"]], on="year")

    # IRENA global weighted-average assumptions
    WACC, LIFE, CF = 0.075, 25, 0.165
    k = crf(WACC, LIFE)
    yield_kwh = CF * 8760                       # kWh per kW per year

    d["module_usd_per_kw"] = d.price_usd_per_w * 1000.0
    d["lcoe_module"] = d.module_usd_per_kw * k / yield_kwh
    d["lcoe_residual"] = d.lcoe - d.lcoe_module
    d["module_share"] = d.lcoe_module / d.lcoe
    d["capacity_gw"] = d.cum_capacity_mw / 1000.0
    d["crf"] = k
    d["capacity_factor"] = CF
    d["wacc"] = WACC

    d.to_csv(C.PROC / "solar_components.csv", index=False)
    print(f"  solar_components.csv     {len(d):>4} obs  {d.year.min()}-{d.year.max()}"
          f"   module share {d.module_share.iloc[0]:.2f} -> {d.module_share.iloc[-1]:.2f}")
    if (d.lcoe_residual <= 0).any():
        print("      WARNING: non-positive residual in "
              f"{(d.lcoe_residual <= 0).sum()} year(s); calibration too aggressive")
    return d


# ---------------------------------------------------------------------------
# 4. Global AI intensity and the compute frontier
# ---------------------------------------------------------------------------
def build_ai_global() -> pd.DataFrame:
    oa = _load("openalex_country_year.csv")
    g = (oa.groupby("year")[["clean_all", "clean_ai", "clean_ai_narrow",
                             "clean_nomech_all", "clean_nomech_ai",
                             "fossil_all", "fossil_ai", "all_works"]]
         .sum().reset_index())

    g["ai_clean"] = g.clean_ai / g.clean_all
    g["ai_clean_narrow"] = g.clean_ai_narrow / g.clean_all
    g["ai_clean_nomech"] = g.clean_nomech_ai / g.clean_nomech_all
    g["ai_fossil"] = g.fossil_ai / g.fossil_all
    g["ai_gap"] = g.ai_clean - g.ai_fossil          # clean-directedness of AI

    # ---- compute frontier from Epoch AI -----------------------------------
    ep = _load("epoch_notable_ai_models.csv")
    ep = ep[["Publication date", "Training compute (FLOP)", "Domain"]].dropna()
    ep["year"] = pd.to_datetime(ep["Publication date"], errors="coerce").dt.year
    ep = ep.dropna(subset=["year"])
    ep["year"] = ep.year.astype(int)
    ep["flop"] = pd.to_numeric(ep["Training compute (FLOP)"], errors="coerce")
    ep = ep.dropna(subset=["flop"])

    frontier = (ep.groupby("year")["flop"].max().rename("frontier_flop")
                .reset_index())
    frontier["ln_frontier"] = np.log(frontier.frontier_flop)
    # running maximum: the frontier cannot fall
    frontier["ln_frontier"] = frontier.ln_frontier.cummax()
    frontier["n_models"] = ep.groupby("year")["flop"].size().values

    g = g.merge(frontier[["year", "frontier_flop", "ln_frontier", "n_models"]],
                on="year", how="left")
    g["ln_frontier"] = g.ln_frontier.ffill()

    g.to_csv(C.PROC / "ai_global.csv", index=False)
    print(f"  ai_global.csv            {len(g):>4} obs  {g.year.min()}-{g.year.max()}"
          f"   AI share clean {g.ai_clean.iloc[0]:.4f} -> {g.ai_clean.iloc[-1]:.4f}")
    return g


# ---------------------------------------------------------------------------
# 5. Country-year panel
# ---------------------------------------------------------------------------
def build_country_panel() -> pd.DataFrame:
    # ---- OpenAlex, mapped to ISO3 -----------------------------------------
    oa = _load("openalex_country_year.csv")
    oa["iso3"] = oa.iso2.map(ISO2_TO_ISO3)
    oa = oa.dropna(subset=["iso3"])
    oa["ai_clean"] = oa.clean_ai / oa.clean_all.replace(0, np.nan)
    oa["ai_fossil"] = oa.fossil_ai / oa.fossil_all.replace(0, np.nan)
    oa["ln_clean_all"] = np.log1p(oa.clean_all)
    oa["ln_clean_ai"] = np.log1p(oa.clean_ai)

    # ---- national LCOE (IRENA via OWID) ------------------------------------
    lcoe = _load("owid_lcoe_by_technology.csv")
    lcoe = lcoe[lcoe.code.notna() & (lcoe.entity != "World")]
    lcoe = lcoe.rename(columns={"code": "iso3",
                                "solar_photovoltaic": "lcoe_solar",
                                "onshore_wind": "lcoe_wind"})
    lcoe = lcoe[["iso3", "entity", "year", "lcoe_solar", "lcoe_wind"]]

    # ---- deployment --------------------------------------------------------
    scap = (_load("owid_solar_capacity_country.csv")
            .rename(columns={"code": "iso3", "solar_photovoltaic_gw": "solar_gw"})
            [["iso3", "year", "solar_gw"]].dropna(subset=["iso3"]))
    wcap = (_load("owid_wind_capacity_country.csv")
            .rename(columns={"code": "iso3", "wind__total_gw": "wind_gw"})
            [["iso3", "year", "wind_gw"]].dropna(subset=["iso3"]))

    # ---- emissions intensity and renewable share ---------------------------
    ci = (_load("owid_carbon_intensity.csv")
          .rename(columns={"code": "iso3", "co2_intensity__gco2_kwh": "co2_per_kwh"})
          [["iso3", "year", "co2_per_kwh"]].dropna(subset=["iso3"]))
    rs = (_load("owid_renewable_share.csv")
          .rename(columns={"code": "iso3",
                           "renewable_share_of_electricity__pct": "ren_share"})
          [["iso3", "year", "ren_share"]].dropna(subset=["iso3"]))

    # ---- macro controls ----------------------------------------------------
    wb = _load("worldbank_indicators.csv")
    wb = wb.pivot_table(index=["iso3", "year"], columns="indicator",
                        values="value").reset_index()
    wb = wb.rename(columns={"NY.GDP.MKTP.PP.KD": "gdp_ppp",
                            "SP.POP.TOTL": "population",
                            "GB.XPD.RSDV.GD.ZS": "rd_gdp_pct",
                            "NY.GDP.PCAP.PP.KD": "gdp_pc",
                            "EG.USE.PCAP.KG.OE": "energy_pc"})

    # ---- electricity demand ------------------------------------------------
    energy = _load("owid_energy_data.csv")
    energy = (energy.rename(columns={"iso_code": "iso3"})
              [["iso3", "year", "electricity_demand", "solar_share_elec",
                "wind_share_elec", "low_carbon_share_elec", "fossil_share_elec"]]
              .dropna(subset=["iso3"]))

    # ---- assemble ----------------------------------------------------------
    p = oa[["iso3", "year", "clean_all", "clean_ai", "fossil_all", "fossil_ai",
            "all_works", "ai_clean", "ai_fossil", "ln_clean_all", "ln_clean_ai"]]
    for extra in (lcoe, scap, wcap, ci, rs, wb, energy):
        p = p.merge(extra, on=["iso3", "year"], how="left")

    p = p[(p.year >= C.YEAR_MIN) & (p.year <= C.YEAR_MAX)]
    p = p.sort_values(["iso3", "year"]).reset_index(drop=True)

    # ---- derived variables -------------------------------------------------
    p["ln_gdp"] = np.log(p.gdp_ppp)
    p["ln_pop"] = np.log(p.population)
    p["ln_lcoe_solar"] = np.log(p.lcoe_solar)
    p["ln_lcoe_wind"] = np.log(p.lcoe_wind)
    p["ln_solar_gw"] = np.log(p.solar_gw.replace(0, np.nan))
    p["ln_wind_gw"] = np.log(p.wind_gw.replace(0, np.nan))
    g = p.groupby("iso3")
    p["d_ln_lcoe_solar"] = g.ln_lcoe_solar.diff()
    p["d_ln_lcoe_wind"] = g.ln_lcoe_wind.diff()
    p["d_ln_solar_gw"] = g.ln_solar_gw.diff()
    p["d_co2_per_kwh"] = g.co2_per_kwh.diff()

    # ---- shift-share instrument -------------------------------------------
    # Pre-period exposure: a country's share of world clean-energy research in
    # 1996-2005, fixed before the deep-learning era begins.  The shift is the
    # global AI compute frontier.  The interaction is the instrument for a
    # country's contemporaneous AI research intensity.
    pre = p[(p.year >= C.PRE_PERIOD[0]) & (p.year <= C.PRE_PERIOD[1])]
    expo = (pre.groupby("iso3").clean_all.sum()
            / pre.clean_all.sum()).rename("exposure").reset_index()
    p = p.merge(expo, on="iso3", how="left")

    ai_g = pd.read_csv(C.PROC / "ai_global.csv")[["year", "ln_frontier", "ai_clean"]]
    ai_g = ai_g.rename(columns={"ai_clean": "ai_clean_world"})
    p = p.merge(ai_g, on="year", how="left")
    p["shift_share"] = p.exposure * p.ln_frontier
    p["shift_share_alt"] = p.exposure * p.ai_clean_world

    p.to_csv(C.PROC / "country_panel.csv", index=False)
    nn = p.dropna(subset=["ai_clean", "ln_lcoe_solar"])
    print(f"  country_panel.csv        {len(p):>4} obs, {p.iso3.nunique()} countries, "
          f"{p.year.min()}-{p.year.max()}")
    print(f"      with AI intensity and solar LCOE: {len(nn)} obs, "
          f"{nn.iso3.nunique()} countries")
    return p


# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 74)
    print("Building analysis panels")
    print("=" * 74)
    build_solar_long()
    build_tech_costs()
    build_solar_components()
    build_ai_global()
    build_country_panel()
    print("\nProcessed files written to", C.PROC)


if __name__ == "__main__":
    main()
