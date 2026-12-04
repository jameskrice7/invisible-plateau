"""
analysis_robustness.py -- the robustness and corroborating evidence appendices.

Everything reported in the appendices of the paper is computed here. The
exercises are grouped as they appear in the paper:

  A. Measurement            alternative AI definitions; alternative experience
                            measures; sensitivity to the composition of the
                            country sample.
  B. Specification          rolling-window length; curvature controlling for
                            calendar time; sub-sample stability; leave-one-out
                            influence; and -- the most consequential check --
                            whether the experience-curve regressions are
                            spurious, tested by Engle-Granger cointegration on
                            two trending I(1) series.
  C. Simulation/projection  Monte Carlo power under alternative noise levels
                            and sample sizes; plateau-threshold sensitivity;
                            deployment-decay sensitivity; the calibration grid
                            underlying the solar cost decomposition.
  D. Corroboration          national learning rates for onshore wind; the
                            battery series; the full crossover grid.

Outputs: output/tables/a*.csv
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
from statsmodels.tsa.stattools import adfuller

import config as CFG
from analysis_learning import (hac_ols, learning_rate, fit_two_component,
                               fit_floor, two_component)

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(CFG.SEED + 7)

MAIN = ["solar_module", "onshore_wind", "offshore_wind"]


def _series(tc, tech):
    g = (tc[tc.technology == tech].dropna(subset=["ln_c", "ln_q"])
         .sort_values("year").reset_index(drop=True))
    return g


# ===========================================================================
# A. MEASUREMENT
# ===========================================================================
def a1_ai_definitions() -> pd.DataFrame:
    """Clean and fossil AI intensity under three method definitions."""
    g = pd.read_csv(CFG.PROC / "ai_global.csv")
    rows = []
    defs = [("Baseline (9 ML phrases)", "clean_ai", "clean_all"),
            ("Narrow (deep-learning era only)", "clean_ai_narrow", "clean_all"),
            ("Excluding AI-subfield topic", "clean_nomech_ai", "clean_nomech_all")]
    for name, num, den in defs:
        s = g[num] / g[den]
        rows.append({"definition": name, "corpus": "clean",
                     "share_1996": s.iloc[0], "share_2024": s.iloc[-1],
                     "ratio": s.iloc[-1] / s.iloc[0] if s.iloc[0] > 0 else np.nan})
    f = g.fossil_ai / g.fossil_all
    rows.append({"definition": "Baseline (9 ML phrases)", "corpus": "fossil",
                 "share_1996": f.iloc[0], "share_2024": f.iloc[-1],
                 "ratio": f.iloc[-1] / f.iloc[0]})
    d = pd.DataFrame(rows)

    # clean-minus-fossil gap under each clean definition
    gaps = []
    for name, num, den in defs:
        gap = (g[num] / g[den]) - f
        m = sm.OLS(gap.values, np.ones(len(gap))).fit(
            cov_type="HAC", cov_kwds={"maxlags": 3})
        gaps.append({"definition": name, "mean_gap_pp": 100 * gap.mean(),
                     "t": m.tvalues[0], "p": m.pvalues[0],
                     "years_negative": int((gap < 0).sum()), "n_years": len(gap)})
    return d, pd.DataFrame(gaps)


def a2_ai_sample_composition() -> pd.DataFrame:
    """Is the clean-minus-fossil gap driven by a few large producers?"""
    oa = pd.read_csv(CFG.RAW / "openalex_country_year.csv")
    rows = []
    top = (oa.groupby("iso2").clean_all.sum()
           .sort_values(ascending=False).head(5).index.tolist())
    variants = [("All countries", oa)]
    for iso in top:
        variants.append((f"Excluding {iso}", oa[oa.iso2 != iso]))
    variants.append(("Excluding all top 5", oa[~oa.iso2.isin(top)]))

    for name, d in variants:
        g = d.groupby("year")[["clean_all", "clean_ai",
                               "fossil_all", "fossil_ai"]].sum()
        gap = (g.clean_ai / g.clean_all) - (g.fossil_ai / g.fossil_all)
        m = sm.OLS(gap.values, np.ones(len(gap))).fit(
            cov_type="HAC", cov_kwds={"maxlags": 3})
        rows.append({"sample": name,
                     "clean_2024": g.clean_ai.iloc[-1] / g.clean_all.iloc[-1],
                     "fossil_2024": g.fossil_ai.iloc[-1] / g.fossil_all.iloc[-1],
                     "mean_gap_pp": 100 * gap.mean(),
                     "t": m.tvalues[0], "years_negative": int((gap < 0).sum())})
    return pd.DataFrame(rows), top


def a3_alternative_experience(tc) -> pd.DataFrame:
    """Cumulative generation as an alternative to cumulative capacity.

    Cumulative installed capacity is the conventional experience measure, but
    cumulative output is at least as defensible: learning-by-doing in operation
    and maintenance accrues with production, not with installation. The two
    measures differ whenever capacity factors change.
    """
    energy = pd.read_csv(CFG.RAW / "owid_energy_data.csv")
    w = energy[energy.country == "World"][["year", "solar_electricity",
                                           "wind_electricity"]]
    rows = []
    for tech, col in [("solar_module", "solar_electricity"),
                      ("onshore_wind", "wind_electricity")]:
        g = _series(tc, tech)
        gen = w[["year", col]].dropna()
        gen = gen[gen[col] > 0].sort_values("year")
        gen["cum_gen"] = gen[col].cumsum()
        d = g.merge(gen[["year", "cum_gen"]], on="year", how="inner")
        if len(d) < 12:
            continue
        m_cap = hac_ols(d.ln_c.values, d.ln_q.values)
        m_gen = hac_ols(d.ln_c.values, np.log(d.cum_gen.values))
        rows.append({
            "technology": tech, "label": g.label.iloc[0], "n": len(d),
            "years": f"{d.year.min()}-{d.year.max()}",
            "b_capacity": -m_cap.params[1], "se_capacity": m_cap.bse[1],
            "r2_capacity": m_cap.rsquared,
            "b_generation": -m_gen.params[1], "se_generation": m_gen.bse[1],
            "r2_generation": m_gen.rsquared,
            "corr_measures": np.corrcoef(d.ln_q, np.log(d.cum_gen))[0, 1],
        })
    return pd.DataFrame(rows)


def a4_wind_observed_capacity(tc) -> pd.DataFrame:
    """Onshore wind without the pre-2000 capacity back-cast.

    Cumulative capacity before 2000 is reconstructed from generation with a
    constant capacity factor (Section 3).  Capacity factors rose over the
    period, so the back-cast is a source of measurement error concentrated in
    the early windows.  Re-estimate on the observed 2000-2024 IRENA capacity.
    """
    g = _series(tc, "onshore_wind")
    rows = []
    for name, s in [("1984-2024 (with back-cast)", g),
                    ("2000-2024 (observed capacity)", g[g.year >= 2000])]:
        m = hac_ols(s.ln_c.values, s.ln_q.values)
        mt = hac_ols(s.ln_c.values, (s.year.values - s.year.min()).astype(float))
        recs = []
        for i in range(len(s) - 15 + 1):
            w = s.iloc[i:i + 15]
            recs.append(-sm.OLS(w.ln_c.values, sm.add_constant(w.ln_q.values))
                        .fit().params[1])
        rows.append({"sample": name, "n": len(s), "b_wright": -m.params[1],
                     "se": m.bse[1], "r2_wright": m.rsquared,
                     "r2_time": mt.rsquared,
                     "corr_lnq_t": np.corrcoef(s.ln_q, s.year)[0, 1],
                     "roll15_first": recs[0] if recs else np.nan,
                     "roll15_last": recs[-1] if recs else np.nan})
    return pd.DataFrame(rows)


# ===========================================================================
# B. SPECIFICATION
# ===========================================================================
def b1_window_length(tc) -> pd.DataFrame:
    """Does the rising-elasticity result depend on the rolling window length?"""
    rows = []
    for window in (10, 15, 20):
        for tech in MAIN:
            g = _series(tc, tech)
            if len(g) < window + 5:
                continue
            recs = []
            for i in range(len(g) - window + 1):
                wdw = g.iloc[i:i + window]
                m = sm.OLS(wdw.ln_c.values,
                           sm.add_constant(wdw.ln_q.values)).fit()
                recs.append({"b": -m.params[1], "mlq": wdw.ln_q.mean()})
            r = pd.DataFrame(recs)
            mm = hac_ols(r.b.values, r.mlq.values)
            rows.append({"window": window, "technology": tech,
                         "label": g.label.iloc[0], "n_windows": len(r),
                         "slope": mm.params[1], "se": mm.bse[1],
                         "t": mm.tvalues[1], "p": mm.pvalues[1],
                         "b_first": r.b.iloc[0], "b_last": r.b.iloc[-1]})
    return pd.DataFrame(rows)


def b2_curvature_with_trend(tc) -> pd.DataFrame:
    """Curvature test, with and without a calendar-time control."""
    rows = []
    for tech, g in tc.groupby("technology"):
        g = g.dropna(subset=["ln_c", "ln_q"]).sort_values("year")
        if len(g) < 12:
            continue
        lq = g.ln_q.values - g.ln_q.mean()
        t = (g.year.values - g.year.min()).astype(float)
        m1 = hac_ols(g.ln_c.values, np.column_stack([lq, lq ** 2]))
        m2 = hac_ols(g.ln_c.values, np.column_stack([lq, lq ** 2, t]))
        rows.append({"technology": tech, "label": g.label.iloc[0], "n": len(g),
                     "gamma_no_trend": m1.params[2], "p_no_trend": m1.pvalues[2],
                     "gamma_with_trend": m2.params[2],
                     "p_with_trend": m2.pvalues[2],
                     "sign_flips": np.sign(m1.params[2]) != np.sign(m2.params[2])})
    return pd.DataFrame(rows)


def b3_subsample(tc, split=2010) -> pd.DataFrame:
    """Wright's law estimated separately on early and late sub-samples."""
    rows = []
    for tech in MAIN:
        g = _series(tc, tech)
        early, late = g[g.year < split], g[g.year >= split]
        if len(early) < 8 or len(late) < 8:
            rows.append({"technology": tech, "label": g.label.iloc[0],
                         "n_early": len(early), "n_late": len(late),
                         "b_early": np.nan, "b_late": np.nan,
                         "chow_F": np.nan, "chow_p": np.nan})
            continue
        me = hac_ols(early.ln_c.values, early.ln_q.values)
        ml = hac_ols(late.ln_c.values, late.ln_q.values)
        # Chow test for a break in the experience curve at `split`
        full = sm.OLS(g.ln_c.values, sm.add_constant(g.ln_q.values)).fit()
        ssr_r = float((full.resid ** 2).sum())
        ssr_u = float((sm.OLS(early.ln_c.values,
                              sm.add_constant(early.ln_q.values)).fit().resid ** 2).sum()
                      + (sm.OLS(late.ln_c.values,
                                sm.add_constant(late.ln_q.values)).fit().resid ** 2).sum())
        k, n = 2, len(g)
        F = ((ssr_r - ssr_u) / k) / (ssr_u / (n - 2 * k))
        rows.append({"technology": tech, "label": g.label.iloc[0],
                     "n_early": len(early), "n_late": len(late),
                     "b_early": -me.params[1], "se_early": me.bse[1],
                     "b_late": -ml.params[1], "se_late": ml.bse[1],
                     "chow_F": F,
                     "chow_p": 1 - stats.f.cdf(max(F, 0), k, n - 2 * k)})
    return pd.DataFrame(rows)


def b4_influence(tc) -> pd.DataFrame:
    """Leave-one-out and event-window influence on the learning elasticity."""
    rows = []
    for tech in MAIN:
        g = _series(tc, tech)
        lq, lc, yr = g.ln_q.values, g.ln_c.values, g.year.values
        b_full = -sm.OLS(lc, sm.add_constant(lq)).fit().params[1]
        loo = []
        for i in range(len(g)):
            k = np.arange(len(g)) != i
            loo.append(-sm.OLS(lc[k], sm.add_constant(lq[k])).fit().params[1])
        loo = np.array(loo)
        j = int(np.argmax(np.abs(loo - b_full)))
        # drop the 2008-2012 polysilicon price spike / financial crisis window
        k2 = ~((yr >= 2008) & (yr <= 2012))
        b_ex = (-sm.OLS(lc[k2], sm.add_constant(lq[k2])).fit().params[1]
                if k2.sum() > 5 else np.nan)
        rows.append({"technology": tech, "label": g.label.iloc[0], "n": len(g),
                     "b_full": b_full,
                     "b_loo_min": loo.min(), "b_loo_max": loo.max(),
                     "max_abs_change": np.abs(loo - b_full).max(),
                     "most_influential_year": int(yr[j]),
                     "b_excl_2008_2012": b_ex,
                     "n_excl": int(k2.sum())})
    return pd.DataFrame(rows)


def b5_spurious(tc) -> pd.DataFrame:
    """Are the experience-curve regressions spurious?

    Log cost and log cumulative deployment are both strongly trending and
    plausibly I(1). Regressing one trending series on another produces a high
    R-squared and a spuriously precise slope unless the two are cointegrated.
    We report augmented Dickey-Fuller tests on each series in levels and first
    differences, an Engle-Granger test (ADF on the regression residual), and a
    Breusch-Godfrey test for residual serial correlation. Unit-root tests have
    low power in samples of this length, so these are indicative rather than
    decisive; that caveat is itself part of the point.
    """
    rows = []
    for tech, g in tc.groupby("technology"):
        g = g.dropna(subset=["ln_c", "ln_q"]).sort_values("year")
        if len(g) < 15:
            continue
        lc, lq = g.ln_c.values, g.ln_q.values

        def adf_p(x, reg="c"):
            try:
                return adfuller(x, regression=reg, autolag="AIC")[1]
            except Exception:
                return np.nan

        m = sm.OLS(lc, sm.add_constant(lq)).fit()
        resid = m.resid
        try:
            bg = acorr_breusch_godfrey(m, nlags=min(4, len(g) // 5))
            bg_p = bg[1]
        except Exception:
            bg_p = np.nan
        dw = float(np.sum(np.diff(resid) ** 2) / np.sum(resid ** 2))

        rows.append({
            "technology": tech, "label": g.label.iloc[0], "n": len(g),
            "adf_p_lnc_level": adf_p(lc, "ct"),
            "adf_p_lnq_level": adf_p(lq, "ct"),
            "adf_p_lnc_diff": adf_p(np.diff(lc), "c"),
            "adf_p_lnq_diff": adf_p(np.diff(lq), "c"),
            "eg_resid_adf_p": adf_p(resid, "n"),
            "durbin_watson": dw,
            "bg_p": bg_p,
            "r2": m.rsquared,
        })
    return pd.DataFrame(rows)


# ===========================================================================
# C. SIMULATION AND PROJECTION
# ===========================================================================
def _simulate(lq, b1, floor_frac, c0, sigma, rng):
    x = lq - lq[0]
    e = np.exp(-b1 * x[-1])
    c_end = c0 * e / (1 - floor_frac * (1 - e))
    phi = floor_frac * c_end
    return np.log(phi + (c0 - phi) * np.exp(-b1 * x)) + rng.normal(0, sigma, len(x))


def c1_power_noise(tc, n_sim=200) -> pd.DataFrame:
    """Power to detect a floor under alternative noise levels."""
    rows = []
    for tech in ("solar_module", "onshore_wind"):
        g = _series(tc, tech)
        lq, lc = g.ln_q.values, g.ln_c.values
        n = len(lq)
        m = sm.OLS(lc, sm.add_constant(lq)).fit()
        sigma0 = float(np.std(m.resid, ddof=2))
        b1, c0 = float(-m.params[1]), float(np.exp(lc[0]))
        for mult in (0.5, 1.0, 2.0):
            for ff in (0.25, 0.50):
                det = ok = 0
                seed = _simulate(lq, b1, ff, c0, 0.0, RNG)
                th0, _ = fit_two_component(lq, seed)
                for _ in range(n_sim):
                    y = _simulate(lq, b1, ff, c0, sigma0 * mult, RNG)
                    try:
                        _, ssr2 = fit_two_component(lq, y, x0=th0)
                        ssr1 = float((sm.OLS(y, sm.add_constant(lq))
                                      .fit().resid ** 2).sum())
                    except Exception:
                        continue
                    ok += 1
                    F = (ssr1 - ssr2) / 2 / (ssr2 / (n - 4))
                    if 1 - stats.f.cdf(max(F, 0), 2, n - 4) < 0.05:
                        det += 1
                rows.append({"technology": tech, "label": g.label.iloc[0],
                             "noise_multiple": mult, "sigma": sigma0 * mult,
                             "floor_frac": ff, "n_sim": ok,
                             "power": det / max(ok, 1)})
                print(f"      {tech:14s} sigma x{mult:<4} floor={ff:.2f} "
                      f"power={det/max(ok,1):.3f}", flush=True)
    return pd.DataFrame(rows)


def c2_plateau_threshold(tc) -> pd.DataFrame:
    """Plateau dates under alternative definitions of 'plateau'."""
    from projection_policy import deployment_path, identified_floor_set
    rows = []
    for tech in MAIN:
        g = _series(tc, tech)
        lq, lc = g.ln_q.values, g.ln_c.values
        c_last, lq_last = float(np.exp(lc[-1])), float(lq[-1])
        years, lqf, _ = deployment_path(g, 2100)
        _, adm = identified_floor_set(lq, lc)
        mW = sm.OLS(lc, sm.add_constant(lq)).fit()
        cands = [("no floor", 0.0, float(-mW.params[1]))]
        if len(adm):
            r = adm.iloc[-1]
            cands.append(("highest floor", float(r.phi), float(r.beta)))
        for name, phi, beta in cands:
            path = (c_last * np.exp(-beta * (lqf - lq_last)) if phi <= 0
                    else phi + max(c_last - phi, 1e-12)
                    * np.exp(-beta * (lqf - lq_last)))
            dec = -np.diff(np.log(np.concatenate([[c_last], path])))
            row = {"technology": tech, "label": g.label.iloc[0], "model": name}
            for thr in (0.005, 0.01, 0.02):
                idx = np.where(dec < thr)[0]
                row[f"plateau_{thr}"] = int(years[idx[0]]) if len(idx) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def c3_decay_sensitivity(tc) -> pd.DataFrame:
    """Projections under alternative deployment-growth decay rates."""
    from projection_policy import identified_floor_set
    rows = []
    for tech in MAIN:
        g = _series(tc, tech)
        lq, lc = g.ln_q.values, g.ln_c.values
        c_last, lq_last = float(np.exp(lc[-1])), float(lq[-1])
        recent = g.tail(11)
        m0 = float(sm.OLS(recent.ln_q.values,
                          sm.add_constant(recent.year.values - recent.year.min())
                          ).fit().params[1])
        _, adm = identified_floor_set(lq, lc)
        mW = sm.OLS(lc, sm.add_constant(lq)).fit()
        bW = float(-mW.params[1])
        phi_hi = float(adm.iloc[-1].phi) if len(adm) else 0.0
        beta_hi = float(adm.iloc[-1].beta) if len(adm) else bW
        for decay in (0.0, 0.03, 0.06):
            years = np.arange(int(g.year.iloc[-1]) + 1, 2051)
            cur, rate, path_q = lq_last, m0, []
            for _ in years:
                cur += rate
                path_q.append(cur)
                rate *= (1 - decay)
            path_q = np.array(path_q)
            lo = c_last * np.exp(-bW * (path_q - lq_last))
            hi = phi_hi + max(c_last - phi_hi, 1e-12) * np.exp(
                -beta_hi * (path_q - lq_last))
            rows.append({"technology": tech, "label": g.label.iloc[0],
                         "decay": decay,
                         "cost_2050_nofloor": lo[-1],
                         "cost_2050_highfloor": hi[-1],
                         "pct_2024_nofloor": 100 * lo[-1] / c_last,
                         "pct_2024_highfloor": 100 * hi[-1] / c_last,
                         "band_width_pp": 100 * (hi[-1] - lo[-1]) / c_last})
    return pd.DataFrame(rows)


def c4_solar_calibration() -> pd.DataFrame:
    """The solar module/residual split across the calibration grid."""
    lcoe = pd.read_csv(CFG.RAW / "owid_lcoe_by_technology.csv")
    lcoe = lcoe[lcoe.entity == "World"][["year", "solar_photovoltaic"]].dropna()
    sol = pd.read_csv(CFG.PROC / "solar_long.csv")
    d = lcoe.rename(columns={"solar_photovoltaic": "lcoe"}).merge(
        sol[["year", "price_usd_per_w", "cum_capacity_mw"]], on="year")
    lq = np.log(d.cum_capacity_mw.values / 1000.0)

    rows = []
    for wacc in (0.05, 0.075, 0.10):
        for cf in (0.14, 0.165, 0.19):
            k = wacc * (1 + wacc) ** 25 / ((1 + wacc) ** 25 - 1)
            yld = cf * 8760
            mod = d.price_usd_per_w.values * 1000.0 * k / yld
            res = d.lcoe.values - mod
            if (res <= 0).any():
                rows.append({"wacc": wacc, "capacity_factor": cf,
                             "module_share_2024": np.nan, "b_module": np.nan,
                             "b_residual": np.nan, "residual_faster": np.nan,
                             "note": "negative residual"})
                continue
            bm = -sm.OLS(np.log(mod), sm.add_constant(lq)).fit().params[1]
            br = -sm.OLS(np.log(res), sm.add_constant(lq)).fit().params[1]
            rows.append({"wacc": wacc, "capacity_factor": cf,
                         "module_share_2024": mod[-1] / d.lcoe.values[-1],
                         "b_module": bm, "b_residual": br,
                         "residual_faster": bool(br > bm), "note": ""})
    return pd.DataFrame(rows)


# ===========================================================================
# D. CORROBORATION
# ===========================================================================
def d1_national_learning() -> pd.DataFrame:
    """Country-level experience curves for onshore wind.

    A single global learning rate conceals wide national heterogeneity. We
    estimate Wright's law separately for every country with at least ten
    country-years of both onshore wind LCOE and cumulative wind capacity.
    """
    p = pd.read_csv(CFG.PROC / "country_panel.csv")
    d = p.dropna(subset=["ln_lcoe_wind", "ln_wind_gw"])
    rows = []
    for iso, g in d.groupby("iso3"):
        g = g.sort_values("year")
        if len(g) < 10 or g.ln_wind_gw.std() < 1e-6:
            continue
        m = sm.OLS(g.ln_lcoe_wind.values,
                   sm.add_constant(g.ln_wind_gw.values)).fit()
        rows.append({"iso3": iso, "n": len(g),
                     "years": f"{int(g.year.min())}-{int(g.year.max())}",
                     "b": -m.params[1], "se": m.bse[1], "r2": m.rsquared,
                     "lcoe_last": g.lcoe_wind.iloc[-1]})
    out = pd.DataFrame(rows).sort_values("b", ascending=False)
    return out


def d2_battery(tc) -> pd.DataFrame:
    """The battery series, which has no public cumulative-production measure."""
    b = tc[tc.technology == "battery"].dropna(subset=["ln_c"]).sort_values("year")
    t = (b.year.values - b.year.min()).astype(float)
    m = hac_ols(b.ln_c.values, t)
    # rolling decline rates
    recs = []
    for i in range(len(b) - 14):
        w = b.iloc[i:i + 15]
        tt = (w.year.values - w.year.min()).astype(float)
        recs.append({"mid_year": int(w.year.median()),
                     "decline_pct_yr": 100 * (1 - np.exp(
                         sm.OLS(w.ln_c.values, sm.add_constant(tt)).fit().params[1]))})
    roll = pd.DataFrame(recs)
    return pd.DataFrame([{
        "n": len(b), "years": f"{b.year.min()}-{b.year.max()}",
        "price_first": np.exp(b.ln_c.iloc[0]), "price_last": np.exp(b.ln_c.iloc[-1]),
        "fold_decline": np.exp(b.ln_c.iloc[0] - b.ln_c.iloc[-1]),
        "annual_decline_pct": 100 * (1 - np.exp(m.params[1])),
        "se": m.bse[1], "r2": m.rsquared,
        "roll_first": roll.decline_pct_yr.iloc[0] if len(roll) else np.nan,
        "roll_last": roll.decline_pct_yr.iloc[-1] if len(roll) else np.nan,
    }]), roll


# ===========================================================================
def main() -> None:
    print("=" * 74)
    print("Robustness and corroborating evidence (appendices)")
    print("=" * 74)
    tc = pd.read_csv(CFG.PROC / "tech_costs.csv")
    T = CFG.TAB

    print("\n[A1] Alternative AI definitions")
    d, gaps = a1_ai_definitions()
    d.to_csv(T / "a1_ai_definitions.csv", index=False)
    gaps.to_csv(T / "a1_ai_gap.csv", index=False)
    print(d.round(5).to_string(index=False))
    print(gaps.round(4).to_string(index=False))

    print("\n[A2] AI gap and sample composition")
    comp, top = a2_ai_sample_composition()
    comp.to_csv(T / "a2_ai_composition.csv", index=False)
    print("  top producers:", top)
    print(comp.round(4).to_string(index=False))

    print("\n[A3] Alternative experience measure (cumulative generation)")
    alt = a3_alternative_experience(tc)
    alt.to_csv(T / "a3_alt_experience.csv", index=False)
    print(alt.round(4).to_string(index=False))

    print("\n[A4] Onshore wind on observed capacity only")
    a4 = a4_wind_observed_capacity(tc)
    a4.to_csv(T / "a4_wind_observed.csv", index=False)
    print(a4.round(4).to_string(index=False))

    print("\n[B1] Rolling window length")
    b1 = b1_window_length(tc)
    b1.to_csv(T / "b1_window_length.csv", index=False)
    print(b1.round(4).to_string(index=False))

    print("\n[B2] Curvature with a calendar-time control")
    b2 = b2_curvature_with_trend(tc)
    b2.to_csv(T / "b2_curvature_trend.csv", index=False)
    print(b2.round(4).to_string(index=False))

    print("\n[B3] Sub-sample stability (split 2010)")
    b3 = b3_subsample(tc)
    b3.to_csv(T / "b3_subsample.csv", index=False)
    print(b3.round(4).to_string(index=False))

    print("\n[B4] Leave-one-out influence")
    b4 = b4_influence(tc)
    b4.to_csv(T / "b4_influence.csv", index=False)
    print(b4.round(4).to_string(index=False))

    print("\n[B5] Spurious regression diagnostics")
    b5 = b5_spurious(tc)
    b5.to_csv(T / "b5_spurious.csv", index=False)
    print(b5.round(4).to_string(index=False))

    print("\n[C1] Power under alternative noise levels")
    c1 = c1_power_noise(tc)
    c1.to_csv(T / "c1_power_noise.csv", index=False)

    print("\n[C2] Plateau threshold sensitivity")
    c2 = c2_plateau_threshold(tc)
    c2.to_csv(T / "c2_plateau_threshold.csv", index=False)
    print(c2.to_string(index=False))

    print("\n[C3] Deployment decay sensitivity")
    c3 = c3_decay_sensitivity(tc)
    c3.to_csv(T / "c3_decay.csv", index=False)
    print(c3.round(4).to_string(index=False))

    print("\n[C4] Solar decomposition calibration grid")
    c4 = c4_solar_calibration()
    c4.to_csv(T / "c4_solar_calibration.csv", index=False)
    print(c4.round(4).to_string(index=False))

    print("\n[D1] National learning rates, onshore wind")
    d1 = d1_national_learning()
    d1.to_csv(T / "d1_national_learning.csv", index=False)
    print(f"  {len(d1)} countries; b from {d1.b.min():.3f} to {d1.b.max():.3f}, "
          f"median {d1.b.median():.3f}, IQR "
          f"[{d1.b.quantile(.25):.3f}, {d1.b.quantile(.75):.3f}], "
          f"{(d1.b < 0).sum()} negative")
    print(d1.head(8).round(3).to_string(index=False))

    print("\n[D2] Battery prices")
    d2, roll = d2_battery(tc)
    d2.to_csv(T / "d2_battery.csv", index=False)
    roll.to_csv(T / "d2_battery_rolling.csv", index=False)
    print(d2.round(4).to_string(index=False))

    print("\nAppendix tables written to", T)


if __name__ == "__main__":
    main()
