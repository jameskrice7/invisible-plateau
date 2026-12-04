"""
analysis_identification.py -- can the plateau be seen in the data at all?

Section 4 of the paper.  Three exercises:

  (A) A horse race between Wright's law (cost falls with cumulative experience)
      and Moore's law (cost falls with calendar time), in sample and out of
      sample.  Because log cumulative deployment is close to linear in time,
      the two are near-observationally equivalent.

  (B) An arithmetic decomposition of the estimated learning elasticity.  If
      log cost falls at rate g per year and log deployment grows at rate m per
      year, then the OLS experience-curve slope is approximately b = g/m.  The
      elasticity therefore *rises* mechanically whenever deployment growth
      decelerates, even with no change in the underlying rate of technical
      progress.  This is what the rolling-window estimates pick up.

  (C) Monte Carlo power analysis.  We simulate technologies that genuinely do
      have a cost floor and ask how often the tests in Section 3 detect it,
      given the sample sizes, deployment paths and noise levels of the real
      series.  We then ask how much additional deployment would be required
      before a floor of a given size becomes detectable.  This delivers the
      paper's central quantitative statement about the plateau.

Outputs: output/tables/t6_*.csv, t7_*.csv, t8_*.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import config as C
from analysis_learning import (fit_two_component, fit_floor, hac_ols,
                               two_component, learning_rate)

RNG = np.random.default_rng(C.SEED + 1)


# ===========================================================================
# (A) Wright vs Moore
# ===========================================================================
def horse_race(tc: pd.DataFrame, min_train: int = 15,
               horizons=(1, 3, 5, 10)) -> tuple[pd.DataFrame, pd.DataFrame]:
    ins, oos = [], []
    for tech, g in tc.groupby("technology"):
        g = g.dropna(subset=["ln_c", "ln_q"]).sort_values("year").reset_index(drop=True)
        if len(g) < 15:
            continue
        lq, lc = g.ln_q.values, g.ln_c.values
        t = g.year.values - g.year.min()
        n = len(g)

        mW = hac_ols(lc, lq)
        mM = hac_ols(lc, t)
        mB = hac_ols(lc, np.column_stack([lq, t]))

        def bic(m, k):
            ssr = float(((m.resid) ** 2).sum())
            return n * np.log(ssr / n) + k * np.log(n)

        ins.append({
            "technology": tech, "label": g.label.iloc[0], "n": n,
            "b_wright": -mW.params[1], "se_wright": mW.bse[1], "r2_wright": mW.rsquared,
            "g_moore": -mM.params[1], "se_moore": mM.bse[1], "r2_moore": mM.rsquared,
            "b_both": -mB.params[1], "se_b_both": mB.bse[1], "t_b_both": mB.tvalues[1],
            "g_both": -mB.params[2], "se_g_both": mB.bse[2], "t_g_both": mB.tvalues[2],
            "r2_both": mB.rsquared,
            "bic_wright": bic(mW, 2), "bic_moore": bic(mM, 2), "bic_both": bic(mB, 3),
            "corr_lnq_t": np.corrcoef(lq, t)[0, 1],
            # variance inflation for the two-regressor model
            "vif": 1 / (1 - np.corrcoef(lq, t)[0, 1] ** 2),
        })

        # ---- out of sample ------------------------------------------------
        for t0 in range(min_train, n - 1):
            mWt = sm.OLS(lc[:t0], sm.add_constant(lq[:t0])).fit()
            mMt = sm.OLS(lc[:t0], sm.add_constant(t[:t0])).fit()
            for h in horizons:
                j = t0 + h - 1
                if j >= n:
                    continue
                oos.append({
                    "technology": tech, "label": g.label.iloc[0], "h": h,
                    "target_year": int(g.year[j]),
                    "err_wright": mWt.params[0] + mWt.params[1] * lq[j] - lc[j],
                    "err_moore": mMt.params[0] + mMt.params[1] * t[j] - lc[j],
                })
    oos = pd.DataFrame(oos)
    summ = (oos.groupby(["technology", "label", "h"])
            .apply(lambda d: pd.Series({
                "n": len(d),
                "rmse_wright": np.sqrt((d.err_wright ** 2).mean()),
                "rmse_moore": np.sqrt((d.err_moore ** 2).mean()),
            }), include_groups=False).reset_index())
    summ["ratio"] = summ.rmse_moore / summ.rmse_wright
    return pd.DataFrame(ins), summ


# ===========================================================================
# (B) b = g / m
# ===========================================================================
def elasticity_arithmetic(tc: pd.DataFrame, window: int = 15) -> pd.DataFrame:
    rows = []
    for tech, g in tc.groupby("technology"):
        g = g.dropna(subset=["ln_c", "ln_q"]).sort_values("year").reset_index(drop=True)
        if len(g) < window + 5:
            continue
        for i in range(len(g) - window + 1):
            w = g.iloc[i:i + window]
            t = w.year.values - w.year.min()
            gy = -sm.OLS(w.ln_c.values, sm.add_constant(t)).fit().params[1]   # cost decline / yr
            my = sm.OLS(w.ln_q.values, sm.add_constant(t)).fit().params[1]    # deployment growth / yr
            b = -sm.OLS(w.ln_c.values, sm.add_constant(w.ln_q.values)).fit().params[1]
            rows.append({"technology": tech, "label": w.label.iloc[0],
                         "mid_year": int(w.year.median()),
                         "g_cost_decline": gy, "m_deploy_growth": my,
                         "b_hat": b, "g_over_m": gy / my if my != 0 else np.nan})
    d = pd.DataFrame(rows)
    # how well does g/m track b_hat?
    fit = []
    for tech, gg in d.groupby("technology"):
        ok = gg.dropna(subset=["b_hat", "g_over_m"])
        if len(ok) > 4:
            r = np.corrcoef(ok.b_hat, ok.g_over_m)[0, 1]
            mm = hac_ols(ok.m_deploy_growth.values,
                         (ok.mid_year.values - ok.mid_year.mean()).astype(float))
            fit.append({"technology": tech, "label": gg.label.iloc[0],
                        "corr_b_gm": r,
                        "deploy_growth_trend": mm.params[1], "t": mm.tvalues[1],
                        "p": mm.pvalues[1],
                        "m_first": ok.m_deploy_growth.iloc[0],
                        "m_last": ok.m_deploy_growth.iloc[-1]})
    return d, pd.DataFrame(fit)


# ===========================================================================
# (C) Monte Carlo: power to detect a floor
# ===========================================================================
def simulate_series(lq, b1, floor_frac, c0, sigma, rng):
    """Cost path with a genuine floor: c = phi + (c0 - phi) * exp(-b1 * (lq-lq0)).

    floor_frac is the floor expressed as a fraction of the LAST observed cost
    on the noiseless path, so it is directly interpretable: 0.5 means the
    technology is already half way to its floor by the end of the sample.
    """
    x = lq - lq[0]
    # solve for phi such that phi = floor_frac * c(end)
    # c(end) = phi + (c0-phi) e^{-b1 x_end}  =>  phi = f*c_end
    e = np.exp(-b1 * x[-1])
    # c_end = phi + (c0 - phi) e ; phi = f c_end  ->  c_end (1 - f(1-e)) = c0 e
    c_end = c0 * e / (1 - floor_frac * (1 - e))
    phi = floor_frac * c_end
    c = phi + (c0 - phi) * np.exp(-b1 * x)
    return np.log(c) + rng.normal(0, sigma, len(x))


def _power_cell(args):
    """One (technology, floor) cell of the power experiment.

    Each cell has its own seed so cells can run in parallel and the results do
    not depend on execution order.  Every replication uses the full multi-start
    fit, which is the conservative choice (it can only find a better
    two-component fit and so raise power).
    """
    tech, label, lq, b1, c0, sigma, floor_frac, n_sim, seed = args
    rng = np.random.default_rng(seed)
    n = len(lq)
    det_lr = det_bic = det_curv = ok = 0
    lqc = lq - lq.mean()
    for _ in range(n_sim):
        y = simulate_series(lq, b1, floor_frac, c0, sigma, rng)
        try:
            _, ssr2 = fit_two_component(lq, y)
            ssr1 = float(((sm.OLS(y, sm.add_constant(lq)).fit().resid) ** 2).sum())
        except Exception:
            continue
        ssr2 = min(ssr2, ssr1)
        ok += 1
        # F test, Wright nested in two-component
        F = (ssr1 - ssr2) / 2 / (ssr2 / (n - 4))
        if 1 - stats.f.cdf(max(F, 0), 2, n - 4) < 0.05:
            det_lr += 1
        if n * np.log(ssr2 / n) + 4 * np.log(n) < n * np.log(ssr1 / n) + 2 * np.log(n):
            det_bic += 1
        mq = sm.OLS(y, sm.add_constant(np.column_stack([lqc, lqc ** 2]))).fit()
        if mq.params[2] > 0 and mq.pvalues[2] < 0.05:
            det_curv += 1
    return {"technology": tech, "label": label, "n_obs": n,
            "floor_frac": floor_frac, "n_sim": ok,
            "power_LR": det_lr / max(ok, 1),
            "power_BIC": det_bic / max(ok, 1),
            "power_curvature": det_curv / max(ok, 1)}


def _calib(tc, tech):
    g = (tc[tc.technology == tech].dropna(subset=["ln_c", "ln_q"])
         .sort_values("year").reset_index(drop=True))
    lq, lc = g.ln_q.values, g.ln_c.values
    m = sm.OLS(lc, sm.add_constant(lq)).fit()
    return g, lq, float(-m.params[1]), float(np.exp(lc[0])), float(np.std(m.resid, ddof=2))


def power_analysis(tc: pd.DataFrame, n_sim: int = 400) -> pd.DataFrame:
    """For each real technology's deployment path, how often is a real floor found?"""
    from multiprocessing import Pool
    jobs = []
    for k, tech in enumerate(("solar_module", "onshore_wind")):
        g, lq, b1, c0, sigma = _calib(tc, tech)
        for i, ff in enumerate((0.0, 0.25, 0.50, 0.75, 0.90)):
            jobs.append((tech, g.label.iloc[0], lq, b1, c0, sigma, ff, n_sim,
                         C.SEED + 10 * k + i))
    with Pool(min(10, len(jobs))) as pool:
        rows = pool.map(_power_cell, jobs)
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    return out


def _horizon_cell(args):
    tech, label, lq, b1, c0, sigma, mgr, extra_dbl, floor_frac, n_sim, seed = args
    rng = np.random.default_rng(seed)
    step = np.log(2) * extra_dbl
    n_extra = max(1, int(round(step / mgr))) if extra_dbl > 0 else 0
    lq_ext = (np.concatenate([lq, lq[-1] + mgr * np.arange(1, n_extra + 1)])
              if extra_dbl > 0 else lq)
    n = len(lq_ext)
    det = ok = 0
    # one multi-start fit on a noiseless path seeds every replication
    y_seed = simulate_series(lq_ext, b1, floor_frac, c0, 0.0, rng)
    th_seed, _ = fit_two_component(lq_ext, y_seed)
    for _ in range(n_sim):
        y = simulate_series(lq_ext, b1, floor_frac, c0, sigma, rng)
        try:
            _, ssr2 = fit_two_component(lq_ext, y, x0=th_seed)
            ssr1 = float(((sm.OLS(y, sm.add_constant(lq_ext)).fit().resid) ** 2).sum())
        except Exception:
            continue
        ssr2 = min(ssr2, ssr1)
        ok += 1
        F = (ssr1 - ssr2) / 2 / (ssr2 / (n - 4))
        if 1 - stats.f.cdf(max(F, 0), 2, n - 4) < 0.05:
            det += 1
    return {"technology": tech, "label": label, "extra_doublings": extra_dbl,
            "n_obs": n, "extra_years": n_extra, "power": det / max(ok, 1)}


def detection_horizon(tc: pd.DataFrame, floor_frac: float = 0.5,
                      n_sim: int = 250, target_power: float = 0.80) -> pd.DataFrame:
    """How many further doublings of deployment are needed to see a floor?

    We extend each technology's deployment path forward by a growing number of
    doublings, at its recent growth rate, simulate cost paths with a genuine
    floor, and record the detection rate (iid errors, nominal critical values,
    which makes this an optimistic bound: see analysis_inference.py).
    """
    from multiprocessing import Pool
    jobs = []
    for k, tech in enumerate(("solar_module", "onshore_wind")):
        g, lq, b1, c0, sigma = _calib(tc, tech)
        recent = g.tail(11)
        mgr = sm.OLS(recent.ln_q.values,
                     sm.add_constant(recent.year.values - recent.year.min())
                     ).fit().params[1]
        for i, extra in enumerate((0, 1, 2, 3, 4, 6, 8, 10, 12)):
            jobs.append((tech, g.label.iloc[0], lq, b1, c0, sigma, mgr, extra,
                         floor_frac, n_sim, C.SEED + 500 + 20 * k + i))
    with Pool(min(10, len(jobs))) as pool:
        rows = pool.map(_horizon_cell, jobs)
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    return out


# ===========================================================================
def main() -> None:
    print("=" * 74)
    print("Identification: can the plateau be seen?")
    print("=" * 74)
    tc = pd.read_csv(C.PROC / "tech_costs.csv")

    print("\n[6] Wright vs Moore horse race")
    ins, oos = horse_race(tc)
    ins.to_csv(C.TAB / "t6_horserace_insample.csv", index=False)
    oos.to_csv(C.TAB / "t6_horserace_oos.csv", index=False)
    print(ins[["label", "n", "b_wright", "r2_wright", "g_moore", "r2_moore",
               "t_b_both", "t_g_both", "corr_lnq_t", "vif"]].round(3).to_string(index=False))
    print("\n  out-of-sample RMSE ratio (Moore / Wright); >1 favours Wright")
    print(oos.pivot_table(index=["label"], columns="h", values="ratio")
          .round(3).to_string())

    print("\n[7] The elasticity is a ratio of trends: b = g / m")
    d, fit = elasticity_arithmetic(tc)
    d.to_csv(C.TAB / "t7_elasticity_windows.csv", index=False)
    fit.to_csv(C.TAB / "t7_elasticity_test.csv", index=False)
    print(fit.round(4).to_string(index=False))

    print("\n[8] Monte Carlo power to detect a genuine floor")
    pw = power_analysis(tc)
    pw.to_csv(C.TAB / "t8_power.csv", index=False)

    print("\n[9] Detection horizon (floor at 50% of terminal cost)")
    dh = detection_horizon(tc)
    dh.to_csv(C.TAB / "t9_detection_horizon.csv", index=False)

    print("\nTables written to", C.TAB)


if __name__ == "__main__":
    main()
