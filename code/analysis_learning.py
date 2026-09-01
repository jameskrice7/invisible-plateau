"""
analysis_learning.py -- experience curves, compositional saturation, plateaus.

Implements the empirical counterpart to Section 3 of the paper.

  (1) Wright's law benchmarks, with HAC standard errors.
  (2) A curvature test: adding (ln Q)^2 to the log-log regression.  Under
      Wright's law the quadratic term is zero; under compositional saturation
      it is positive.
  (3) The two-factor (experience + calendar time) specification and the
      collinearity diagnostics that motivate Nordhaus's (2014) identification
      critique.
  (4) Rolling-window learning rates, which test Proposition 1 directly: the
      local learning elasticity should decline over time at a rate equal to the
      share-weighted variance of component learning rates.
  (5) The structural two-component model
          c(Q) = a1 * Q^(-b1) + a2 * Q^(-b2),   b1 > b2 >= 0,
      estimated by nonlinear least squares in logs, with moving-block bootstrap
      confidence intervals and profile-likelihood intervals for b2 (the
      asymptotic learning rate, which pins down the plateau).
  (6) A floor model c(Q) = phi + (c0 - phi) Q^(-beta) for comparison.
  (7) Out-of-sample backtests.  Baumgartner et al. (2024) show that saturating
      models are often accepted on in-sample fit alone and then fail out of
      sample, so every specification here is scored on expanding-window
      forecasts as well as on in-sample criteria.

Outputs: output/tables/*.csv and data/processed/learning_results.json
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import least_squares

import config as C

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(C.SEED)


# ===========================================================================
# helpers
# ===========================================================================
def hac_ols(y, X, lags: int | None = None):
    """OLS with Newey-West HAC standard errors."""
    X = sm.add_constant(X, has_constant="add")
    n = len(y)
    if lags is None:
        lags = max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def learning_rate(b: float) -> float:
    """Progress ratio: fractional cost fall per doubling of experience."""
    return 1 - 2.0 ** (-b)


# ---------------------------------------------------------------------------
# structural models
# ---------------------------------------------------------------------------
def two_component(theta, lq):
    """log c = log[ exp(la1 - b1*lq) + exp(la2 - b2*lq) ], parameters in logs."""
    la1, b1, la2, b2 = theta
    m = np.maximum(la1 - b1 * lq, la2 - b2 * lq)
    return m + np.log(np.exp(la1 - b1 * lq - m) + np.exp(la2 - b2 * lq - m))


def fit_two_component(lq, lc, b2_fixed: float | None = None, x0=None):
    """NLS fit of the two-component model in log space.

    Multiplicative (log-normal) errors are the standard assumption for cost
    series, so residuals are taken in logs.  Components are ordered after the
    fit so that component 1 is the fast learner.

    A full multi-start grid is used for the point estimate because the
    objective is not globally convex.  Bootstrap and backtest replications pass
    ``x0`` to warm-start from the point estimate, which is both far cheaper and
    standard practice: the replication samples are local perturbations of the
    original, so the relevant optimum is the nearby one.
    """
    def resid(th):
        if b2_fixed is not None:
            th = np.array([th[0], th[1], th[2], b2_fixed])
        return two_component(th, lq) - lc

    lo = ([-50, 0.0, -50] if b2_fixed is not None else [-50, 0.0, -50, 0.0])
    hi = ([50, 3.0, 50] if b2_fixed is not None else [50, 3.0, 50, 3.0])

    if x0 is not None:
        starts = [list(x0[:3]) if b2_fixed is not None else list(x0)]
    else:
        starts = []
        for la1 in np.linspace(lc.max(), lc.max() + 3, 4):
            for b1 in (0.1, 0.3, 0.6, 1.0):
                if b2_fixed is not None:
                    starts.append([la1, b1, la1 - 1.0])
                else:
                    for b2 in (0.0, 0.05, 0.2):
                        starts.append([la1, b1, la1 - 1.0, b2])

    best, best_cost = None, np.inf
    for s in starts:
        s = np.clip(s, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
        try:
            r = least_squares(resid, s, bounds=(lo, hi), max_nfev=4000)
        except Exception:
            continue
        if r.cost < best_cost:
            best, best_cost = r, r.cost
    if best is None:
        raise RuntimeError("two-component fit failed")
    th = best.x if b2_fixed is None else np.array([*best.x, b2_fixed])
    if th[1] < th[3]:
        th = np.array([th[2], th[3], th[0], th[1]])
    return th, float(2 * best_cost)          # theta, SSR


def floor_model(theta, lq):
    """log c = log[ phi + exp(lc0 - beta*lq) ]  (an explicit cost floor)."""
    phi, lc0, beta = theta
    return np.log(phi + np.exp(lc0 - beta * lq))


def fit_floor(lq, lc, cmin, x0=None):
    def resid(th):
        return floor_model(th, lq) - lc
    lo, hi = [0.0, -50, 0.0], [0.999 * cmin, 50, 3.0]
    if x0 is not None:
        starts = [list(x0)]
    else:
        starts = [[phi0, lc.max(), beta0]
                  for phi0 in (1e-6, 0.05 * cmin, 0.3 * cmin, 0.7 * cmin)
                  for beta0 in (0.1, 0.3, 0.6)]
    best, best_cost = None, np.inf
    for s in starts:
        s = np.clip(s, np.array(lo) + 1e-12, np.array(hi) - 1e-12)
        try:
            r = least_squares(resid, s, bounds=(lo, hi), max_nfev=4000)
        except Exception:
            continue
        if r.cost < best_cost:
            best, best_cost = r, r.cost
    if best is None:
        raise RuntimeError("floor fit failed")
    return best.x, float(2 * best_cost)


# ---------------------------------------------------------------------------
# inference
# ---------------------------------------------------------------------------
def moving_block_bootstrap(lq, lc, fitfun, n_boot=None, block=5):
    """Moving-block bootstrap over residuals: preserves serial dependence."""
    n_boot = n_boot or C.N_BOOTSTRAP
    th0, _ = fitfun(lq, lc)
    fitted = two_component(th0, lq) if len(th0) == 4 else floor_model(th0, lq)
    resid = lc - fitted
    n = len(lc)
    nblocks = int(np.ceil(n / block))
    out = []
    for _ in range(n_boot):
        starts = RNG.integers(0, max(1, n - block + 1), nblocks)
        e = np.concatenate([resid[s:s + block] for s in starts])[:n]
        try:
            th, _ = fitfun(lq, fitted + e, x0=th0)     # warm start
            out.append(th)
        except Exception:
            continue
    return th0, np.array(out)


def profile_b2(lq, lc, grid=None):
    """Profile-likelihood interval for b2, the asymptotic learning rate.

    b2 governs the terminal state, and is exactly the parameter that is weakly
    identified when the data have not yet approached the plateau.  A profile
    interval is reported instead of a delta-method standard error because the
    profile is strongly asymmetric and often has an open upper end.
    """
    th_full, ssr_full = fit_two_component(lq, lc)
    n, k = len(lc), 4
    grid = grid if grid is not None else np.linspace(0.0, 1.2, 61)
    rows = []
    for b2 in grid:
        _, ssr = fit_two_component(lq, lc, b2_fixed=b2, x0=th_full)
        # F test of the one restriction b2 = b2*
        F = (ssr - ssr_full) / 1 / (ssr_full / (n - k))
        rows.append({"b2": b2, "ssr": ssr, "F": F,
                     "p": 1 - stats.f.cdf(max(F, 0), 1, n - k)})
    d = pd.DataFrame(rows)
    keep = d[d.p > 0.05].b2
    return d, (float(keep.min()), float(keep.max())) if len(keep) else (np.nan, np.nan)


# ===========================================================================
# 1-3. regression-based diagnostics
# ===========================================================================
def wright_and_curvature(tech_costs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tech, g in tech_costs.groupby("technology"):
        g = g.dropna(subset=["ln_c", "ln_q"]).sort_values("year")
        if len(g) < 12:
            continue
        lq, lc, t = g.ln_q.values, g.ln_c.values, g.year.values - g.year.min()
        lqc = lq - lq.mean()                       # centre for interpretability

        m1 = hac_ols(lc, lqc)                                   # Wright
        m2 = hac_ols(lc, np.column_stack([lqc, lqc ** 2]))      # + curvature
        m3 = hac_ols(lc, np.column_stack([lqc, t]))             # two-factor

        rows.append({
            "technology": tech,
            "label": g.label.iloc[0],
            "n": len(g),
            "years": f"{g.year.min()}-{g.year.max()}",
            "ln_q_range": lq.max() - lq.min(),
            # Wright
            "b_wright": -m1.params[1],
            "se_b_wright": m1.bse[1],
            "lr_wright": learning_rate(-m1.params[1]),
            "r2_wright": m1.rsquared,
            # curvature
            "b_quad_lin": -m2.params[1],
            "gamma": m2.params[2],
            "se_gamma": m2.bse[2],
            "t_gamma": m2.tvalues[2],
            "p_gamma": m2.pvalues[2],
            "r2_quad": m2.rsquared,
            # two-factor
            "b_2f": -m3.params[1],
            "se_b_2f": m3.bse[1],
            "delta_2f": -m3.params[2],
            "se_delta_2f": m3.bse[2],
            "corr_lnq_t": np.corrcoef(lq, t)[0, 1],
        })
    return pd.DataFrame(rows)


# ===========================================================================
# 4. rolling learning rates  (direct test of Proposition 1)
# ===========================================================================
def rolling_learning(tech_costs: pd.DataFrame, window: int = 15) -> pd.DataFrame:
    rows = []
    for tech, g in tech_costs.groupby("technology"):
        g = g.dropna(subset=["ln_c", "ln_q"]).sort_values("year")
        if len(g) < window + 5:
            continue
        for i in range(len(g) - window + 1):
            w = g.iloc[i:i + window]
            m = hac_ols(w.ln_c.values, w.ln_q.values)
            rows.append({"technology": tech, "label": w.label.iloc[0],
                         "mid_year": int(w.year.median()),
                         "start": int(w.year.min()), "end": int(w.year.max()),
                         "b": -m.params[1], "se": m.bse[1],
                         "lr": learning_rate(-m.params[1]),
                         "mean_ln_q": w.ln_q.mean()})
    roll = pd.DataFrame(rows)

    # Proposition 1: d beta / d ln Q = -Var_s(b) < 0.  Regress the rolling
    # elasticity on mean log experience within technology.
    tests = []
    for tech, g in roll.groupby("technology"):
        if len(g) < 6:
            continue
        m = hac_ols(g.b.values, g.mean_ln_q.values)
        tests.append({"technology": tech, "label": g.label.iloc[0],
                      "n_windows": len(g),
                      "slope": m.params[1], "se": m.bse[1],
                      "t": m.tvalues[1], "p": m.pvalues[1],
                      "b_first": g.b.iloc[0], "b_last": g.b.iloc[-1]})
    return roll, pd.DataFrame(tests)


# ===========================================================================
# 5-6. structural estimation
# ===========================================================================
def structural(tech_costs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows, detail = [], {}
    for tech, g in tech_costs.groupby("technology"):
        g = g.dropna(subset=["ln_c", "ln_q"]).sort_values("year")
        if len(g) < 20:                    # need range to identify two components
            continue
        lq, lc = g.ln_q.values, g.ln_c.values
        n = len(lc)

        th2, ssr2 = fit_two_component(lq, lc)
        thf, ssrf = fit_floor(lq, lc, np.exp(lc).min())
        m1 = hac_ols(lc, lq)
        ssr1 = float(((lc - m1.fittedvalues) ** 2).sum())

        # restricted model with b2 = 0 (a genuine stagnant component => floor)
        _, ssr2_b0 = fit_two_component(lq, lc, b2_fixed=0.0)
        F_b0 = (ssr2_b0 - ssr2) / 1 / (ssr2 / (n - 4))
        p_b0 = 1 - stats.f.cdf(max(F_b0, 0), 1, n - 4)

        # Wright (2 params) vs two-component (4 params)
        F_w = (ssr1 - ssr2) / 2 / (ssr2 / (n - 4))
        p_w = 1 - stats.f.cdf(max(F_w, 0), 2, n - 4)

        def aic(ssr, k):
            return n * np.log(ssr / n) + 2 * k
        def bic(ssr, k):
            return n * np.log(ssr / n) + k * np.log(n)

        _, boot = moving_block_bootstrap(lq, lc, fit_two_component)
        prof, ci_b2 = profile_b2(lq, lc)
        detail[tech] = {"profile": prof.to_dict("list")}

        rows.append({
            "technology": tech, "label": g.label.iloc[0], "n": n,
            "b1": th2[1], "b2": th2[3],
            "b1_lo": np.percentile(boot[:, 1], 2.5) if len(boot) else np.nan,
            "b1_hi": np.percentile(boot[:, 1], 97.5) if len(boot) else np.nan,
            "b2_lo": np.percentile(boot[:, 3], 2.5) if len(boot) else np.nan,
            "b2_hi": np.percentile(boot[:, 3], 97.5) if len(boot) else np.nan,
            "b2_prof_lo": ci_b2[0], "b2_prof_hi": ci_b2[1],
            "lr1": learning_rate(th2[1]), "lr2": learning_rate(th2[3]),
            "F_b2_eq_0": F_b0, "p_b2_eq_0": p_b0,
            "F_vs_wright": F_w, "p_vs_wright": p_w,
            "aic_wright": aic(ssr1, 2), "aic_2comp": aic(ssr2, 4),
            "aic_floor": aic(ssrf, 3),
            "bic_wright": bic(ssr1, 2), "bic_2comp": bic(ssr2, 4),
            "bic_floor": bic(ssrf, 3),
            "floor_phi": thf[0], "floor_beta": thf[2],
            "rmse_wright": np.sqrt(ssr1 / n), "rmse_2comp": np.sqrt(ssr2 / n),
        })
    return pd.DataFrame(rows), detail


# ===========================================================================
# 7. out-of-sample backtests
# ===========================================================================
def backtest(tech_costs: pd.DataFrame, min_train: int = 15,
             horizons=(1, 3, 5, 10)) -> pd.DataFrame:
    """Expanding-window forecasts, scored in log points."""
    rows = []
    for tech, g in tech_costs.groupby("technology"):
        g = g.dropna(subset=["ln_c", "ln_q"]).sort_values("year").reset_index(drop=True)
        if len(g) < min_train + max(horizons):
            continue
        lq, lc = g.ln_q.values, g.ln_c.values
        # one full multi-start fit per technology; each expanding window then
        # warm-starts from the previous window's solution
        th2, _ = fit_two_component(lq[:min_train], lc[:min_train])
        thf, _ = fit_floor(lq[:min_train], lc[:min_train],
                           np.exp(lc[:min_train]).min())
        for t0 in range(min_train, len(g) - 1):
            tr_q, tr_c = lq[:t0], lc[:t0]
            m = hac_ols(tr_c, tr_q)
            th2, _ = fit_two_component(tr_q, tr_c, x0=th2)
            thf, _ = fit_floor(tr_q, tr_c, np.exp(tr_c).min(),
                               x0=np.clip(thf, 0, None))
            for h in horizons:
                j = t0 + h - 1
                if j >= len(g):
                    continue
                rows.append({
                    "technology": tech, "label": g.label.iloc[0],
                    "origin_year": int(g.year[t0 - 1]),
                    "target_year": int(g.year[j]), "h": h,
                    "err_wright": (m.params[0] + m.params[1] * lq[j]) - lc[j],
                    "err_2comp": two_component(th2, lq[j]) - lc[j],
                    "err_floor": floor_model(thf, lq[j]) - lc[j],
                })
    bt = pd.DataFrame(rows)
    if bt.empty:
        return bt, pd.DataFrame()
    summ = (bt.assign(**{f"sq_{m}": bt[f"err_{m}"] ** 2
                         for m in ("wright", "2comp", "floor")})
            .groupby(["technology", "label", "h"])
            .agg(n=("err_wright", "size"),
                 rmse_wright=("sq_wright", lambda s: np.sqrt(s.mean())),
                 rmse_2comp=("sq_2comp", lambda s: np.sqrt(s.mean())),
                 rmse_floor=("sq_floor", lambda s: np.sqrt(s.mean())),
                 bias_wright=("err_wright", "mean"),
                 bias_2comp=("err_2comp", "mean"),
                 bias_floor=("err_floor", "mean"))
            .reset_index())
    # Diebold-Mariano style paired test, two-component vs Wright
    dm = []
    for (tech, lab, h), g in bt.groupby(["technology", "label", "h"]):
        d = g.err_2comp ** 2 - g.err_wright ** 2
        if len(d) > 4 and d.std() > 0:
            m = hac_ols(d.values, np.zeros(len(d)))   # mean with HAC se
            dm.append({"technology": tech, "label": lab, "h": h,
                       "dm_mean": d.mean(), "dm_t": m.tvalues[0],
                       "dm_p": m.pvalues[0]})
    return summ.merge(pd.DataFrame(dm), on=["technology", "label", "h"], how="left"), bt


# ===========================================================================
# 8. solar component decomposition
# ===========================================================================
def solar_decomposition() -> pd.DataFrame:
    d = pd.read_csv(C.PROC / "solar_components.csv")
    d["ln_q"] = np.log(d.capacity_gw)
    rows = []
    for name, col in [("module", "lcoe_module"), ("residual", "lcoe_residual"),
                      ("total", "lcoe")]:
        s = d[d[col] > 0]
        m = hac_ols(np.log(s[col].values), s.ln_q.values)
        rows.append({"component": name, "n": len(s),
                     "b": -m.params[1], "se": m.bse[1],
                     "lr": learning_rate(-m.params[1]), "r2": m.rsquared,
                     "share_start": d.module_share.iloc[0] if name == "module" else np.nan,
                     "share_end": d.module_share.iloc[-1] if name == "module" else np.nan})

    # the same split on the long module series, which has far more range
    sol = pd.read_csv(C.PROC / "solar_long.csv")
    m = hac_ols(sol.ln_c.values, sol.ln_q.values)
    rows.append({"component": "module (long, 1975-2024)", "n": len(sol),
                 "b": -m.params[1], "se": m.bse[1],
                 "lr": learning_rate(-m.params[1]), "r2": m.rsquared,
                 "share_start": np.nan, "share_end": np.nan})
    return pd.DataFrame(rows)


# ===========================================================================
def main() -> None:
    print("=" * 74)
    print("Experience curves, compositional saturation, plateaus")
    print("=" * 74)
    tc = pd.read_csv(C.PROC / "tech_costs.csv")

    print("\n[1] Wright's law, curvature and two-factor diagnostics")
    w = wright_and_curvature(tc)
    w.to_csv(C.TAB / "t1_wright_curvature.csv", index=False)
    print(w[["label", "n", "b_wright", "lr_wright", "gamma", "t_gamma",
             "p_gamma", "corr_lnq_t"]].round(4).to_string(index=False))

    print("\n[2] Rolling-window learning rates (Proposition 1)")
    roll, rtest = rolling_learning(tc)
    roll.to_csv(C.TAB / "t2_rolling_windows.csv", index=False)
    rtest.to_csv(C.TAB / "t2_rolling_test.csv", index=False)
    print(rtest.round(4).to_string(index=False))

    print("\n[3] Structural two-component and floor models")
    st, detail = structural(tc)
    st.to_csv(C.TAB / "t3_structural.csv", index=False)
    print(st[["label", "n", "b1", "b2", "b2_prof_lo", "b2_prof_hi",
              "p_b2_eq_0", "p_vs_wright", "bic_wright", "bic_2comp"]]
          .round(4).to_string(index=False))

    print("\n[4] Out-of-sample backtests")
    bt_summ, bt_raw = backtest(tc)
    if not bt_summ.empty:
        bt_summ.to_csv(C.TAB / "t4_backtest.csv", index=False)
        bt_raw.to_csv(C.PROC / "backtest_raw.csv", index=False)
        print(bt_summ[["label", "h", "n", "rmse_wright", "rmse_2comp",
                       "rmse_floor", "dm_p"]].round(4).to_string(index=False))

    print("\n[5] Solar cost decomposition")
    sd = solar_decomposition()
    sd.to_csv(C.TAB / "t5_solar_decomposition.csv", index=False)
    print(sd.round(4).to_string(index=False))

    with open(C.PROC / "learning_results.json", "w") as f:
        json.dump({"profiles": detail}, f, indent=1)
    print("\nTables written to", C.TAB)


if __name__ == "__main__":
    main()
