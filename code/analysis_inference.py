"""
analysis_inference.py -- inference that respects the serial dependence in the data.

The experience-curve residuals are extremely persistent (Durbin-Watson 0.10 to
0.31 for the three headline series; Appendix B).  Every test in the original
pipeline that relies on an F or chi-squared reference distribution with
independent errors is therefore mis-sized.  This module re-does the inference
on which the paper's central claims rest, under an explicit AR(1) error model:

  (I1) Residual persistence: AR(1) coefficient and innovation s.d. of the
       Wright residuals.
  (I2) Rising elasticities: a parametric bootstrap of the rolling-window trend
       statistic under the null of a CONSTANT elasticity with AR(1) errors.
       Overlapping windows make the naive HAC t-statistic far too large.
  (I3) Decomposition of the change in the rolling elasticity into the part due
       to the cost-decline trend g and the part due to the deployment-growth
       trend m, using ln b = ln g - ln m (Proposition 3).
  (I4) Monte Carlo power to detect a floor, with iid and AR(1) errors, reported
       both at nominal critical values and SIZE-ADJUSTED (critical values taken
       from the simulated null with the same error process).  Size adjustment
       matters because the nested F test is mis-sized: under the null the
       fast-component parameters are unidentified (Davies' problem) and the
       errors are autocorrelated.
  (I5) The identified set for the cost floor under exact (Prais-Winsten)
       Gaussian AR(1) likelihood, by profile likelihood ratio.
  (I6) A HAC Wald version of the Chow test.

Outputs: output/tables/i*.csv
"""
from __future__ import annotations

import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import least_squares, minimize_scalar

import config as C
from analysis_learning import fit_two_component, two_component, hac_ols

warnings.filterwarnings("ignore")

MAIN = ["solar_module", "onshore_wind", "offshore_wind"]
N_BOOT_ROLL = 2000
N_SIM_POWER = 400
RHO_CAP = 0.95          # keep simulated AR(1) processes stationary


def _series(tc, tech):
    return (tc[tc.technology == tech].dropna(subset=["ln_c", "ln_q"])
            .sort_values("year").reset_index(drop=True))


def ar1(e):
    """OLS AR(1) coefficient and innovation s.d. of a residual series."""
    e = np.asarray(e)
    rho = float(np.dot(e[1:], e[:-1]) / np.dot(e[:-1], e[:-1]))
    rho = float(np.clip(rho, -0.9, RHO_CAP))
    u = e[1:] - rho * e[:-1]
    return rho, float(np.std(u, ddof=1))


def ar1_noise(n, rho, sd_innov, rng):
    """Stationary AR(1) draw with the given innovation s.d."""
    e = np.empty(n)
    e[0] = rng.normal(0, sd_innov / np.sqrt(1 - rho ** 2))
    u = rng.normal(0, sd_innov, n)
    for t in range(1, n):
        e[t] = rho * e[t - 1] + u[t]
    return e


# ===========================================================================
# (I1) residual persistence
# ===========================================================================
def persistence(tc) -> pd.DataFrame:
    rows = []
    for tech in MAIN:
        g = _series(tc, tech)
        m = sm.OLS(g.ln_c.values, sm.add_constant(g.ln_q.values)).fit()
        rho, sdu = ar1(m.resid)
        rows.append({"technology": tech, "label": g.label.iloc[0], "n": len(g),
                     "sigma_resid": float(np.std(m.resid, ddof=2)),
                     "rho_ar1": rho, "sd_innovation": sdu,
                     # effective sample size for a mean under AR(1)
                     "n_effective": len(g) * (1 - rho) / (1 + rho)})
    return pd.DataFrame(rows)


# ===========================================================================
# (I2) rolling-window trend under a constant-elasticity null
# ===========================================================================
def _rolling_slope(lq, lc, window):
    bs, mq = [], []
    for i in range(len(lq) - window + 1):
        x, y = lq[i:i + window], lc[i:i + window]
        xc = x - x.mean()
        bs.append(-np.dot(xc, y - y.mean()) / np.dot(xc, xc))
        mq.append(x.mean())
    bs, mq = np.array(bs), np.array(mq)
    mc = mq - mq.mean()
    return float(np.dot(mc, bs - bs.mean()) / np.dot(mc, mc)), bs


def rolling_bootstrap(tc, windows=(10, 15, 20)) -> pd.DataFrame:
    rng = np.random.default_rng(C.SEED + 11)
    rows = []
    for tech in MAIN:
        g = _series(tc, tech)
        lq, lc = g.ln_q.values, g.ln_c.values
        m = sm.OLS(lc, sm.add_constant(lq)).fit()
        fitted = m.fittedvalues
        rho, sdu = ar1(m.resid)
        for w in windows:
            if len(g) < w + 5:
                continue
            obs, bs = _rolling_slope(lq, lc, w)
            sims = np.empty(N_BOOT_ROLL)
            for r in range(N_BOOT_ROLL):
                y = fitted + ar1_noise(len(lq), rho, sdu, rng)
                sims[r], _ = _rolling_slope(lq, y, w)
            # and the same statistic under iid errors, for comparison
            sims_iid = np.empty(N_BOOT_ROLL)
            sd_iid = float(np.std(m.resid, ddof=2))
            for r in range(N_BOOT_ROLL):
                y = fitted + rng.normal(0, sd_iid, len(lq))
                sims_iid[r], _ = _rolling_slope(lq, y, w)
            rows.append({"technology": tech, "label": g.label.iloc[0],
                         "window": w, "n_windows": len(bs),
                         "slope_obs": obs, "b_first": bs[0], "b_last": bs[-1],
                         "rho": rho,
                         "p_ar1_two_sided": float(np.mean(np.abs(sims) >= abs(obs))),
                         "p_ar1_upper": float(np.mean(sims >= obs)),
                         "p_iid_two_sided": float(np.mean(np.abs(sims_iid) >= abs(obs))),
                         "sim_sd_ar1": float(sims.std()),
                         "sim_sd_iid": float(sims_iid.std())})
            print(f"      {tech:14s} w={w}  slope={obs:.3f}  "
                  f"p(AR1)={rows[-1]['p_ar1_two_sided']:.3f}  "
                  f"p(iid)={rows[-1]['p_iid_two_sided']:.3f}", flush=True)
    return pd.DataFrame(rows)


# ===========================================================================
# (I3) how much of the change in b-hat is deployment deceleration?
# ===========================================================================
def gm_decomposition() -> pd.DataFrame:
    d = pd.read_csv(C.TAB / "t7_elasticity_windows.csv")
    rows = []
    for tech, g in d.groupby("technology"):
        g = g.sort_values("mid_year")
        g = g[(g.g_cost_decline > 0) & (g.m_deploy_growth > 0)]
        if len(g) < 3:
            continue
        f, l = g.iloc[0], g.iloc[-1]
        dlb = np.log(l.b_hat) - np.log(f.b_hat) if (l.b_hat > 0 and f.b_hat > 0) else np.nan
        dlg = np.log(l.g_cost_decline) - np.log(f.g_cost_decline)
        dlm = np.log(l.m_deploy_growth) - np.log(f.m_deploy_growth)
        rows.append({"technology": tech, "label": f.label,
                     "first_mid": int(f.mid_year), "last_mid": int(l.mid_year),
                     "g_first": f.g_cost_decline, "g_last": l.g_cost_decline,
                     "m_first": f.m_deploy_growth, "m_last": l.m_deploy_growth,
                     "gm_first": f.g_over_m, "gm_last": l.g_over_m,
                     "dln_gm": dlg - dlm, "dln_g": dlg, "minus_dln_m": -dlm,
                     "share_from_m": (-dlm) / (dlg - dlm) if (dlg - dlm) != 0 else np.nan})
    return pd.DataFrame(rows)


# ===========================================================================
# (I4) Monte Carlo power with AR(1) errors and size adjustment
# ===========================================================================
def _floor_path(lq, b1, floor_frac, c0):
    x = lq - lq[0]
    e = np.exp(-b1 * x[-1])
    c_end = c0 * e / (1 - floor_frac * (1 - e))
    phi = floor_frac * c_end
    return np.log(phi + (c0 - phi) * np.exp(-b1 * x))


def _fit2_ssr(lq, y, starts):
    best = np.inf
    for s in starts:
        try:
            _, ssr = fit_two_component(lq, y, x0=s)
        except Exception:
            continue
        best = min(best, ssr)
    return best


def _power_cell(args):
    tech, lq, b1, c0, sigma, rho, sdu, err, ff, n_sim, seed = args
    rng = np.random.default_rng(seed)
    n = len(lq)
    mu = _floor_path(lq, b1, ff, c0)
    # starting values: the noiseless fit of this DGP and of the no-floor DGP
    th_a, _ = fit_two_component(lq, mu)
    th_b, _ = fit_two_component(lq, _floor_path(lq, b1, 0.0, c0))
    starts = [th_a, th_b]
    Fs = []
    for _ in range(n_sim):
        e = (rng.normal(0, sigma, n) if err == "iid"
             else ar1_noise(n, rho, sdu, rng))
        y = mu + e
        ssr2 = _fit2_ssr(lq, y, starts)
        ssr1 = float((sm.OLS(y, sm.add_constant(lq)).fit().resid ** 2).sum())
        ssr2 = min(ssr2, ssr1)            # the two-component model nests Wright
        Fs.append((ssr1 - ssr2) / 2 / (ssr2 / (n - 4)))
    return tech, err, ff, np.array(Fs)


def power_ar1(tc) -> pd.DataFrame:
    jobs = []
    meta = {}
    for k, tech in enumerate(MAIN):
        g = _series(tc, tech)
        lq, lc = g.ln_q.values, g.ln_c.values
        m = sm.OLS(lc, sm.add_constant(lq)).fit()
        sigma = float(np.std(m.resid, ddof=2))
        rho, sdu = ar1(m.resid)
        # AR(1) innovations scaled so the MARGINAL s.d. equals the observed one
        sdu_m = sigma * np.sqrt(1 - rho ** 2)
        b1, c0 = float(-m.params[1]), float(np.exp(lc[0]))
        meta[tech] = (g.label.iloc[0], len(lq), rho)
        for j, err in enumerate(("iid", "ar1")):
            for i, ff in enumerate((0.0, 0.25, 0.50, 0.75, 0.90)):
                jobs.append((tech, lq, b1, c0, sigma, rho, sdu_m, err, ff,
                             N_SIM_POWER, C.SEED + 1000 * k + 100 * j + i))
    with Pool(min(10, len(jobs))) as pool:
        res = pool.map(_power_cell, jobs)
    F = {(t, e, f): v for t, e, f, v in res}
    rows = []
    for (tech, err, ff), Fs in F.items():
        lab, n, rho = meta[tech]
        crit_nom = stats.f.ppf(0.95, 2, n - 4)
        crit_adj = float(np.quantile(F[(tech, err, 0.0)], 0.95))
        rows.append({"technology": tech, "label": lab, "n_obs": n,
                     "errors": err, "rho": rho if err == "ar1" else 0.0,
                     "floor_frac": ff, "n_sim": len(Fs),
                     "reject_nominal": float(np.mean(Fs > crit_nom)),
                     "power_size_adjusted": float(np.mean(Fs > crit_adj)),
                     "crit_nominal": crit_nom, "crit_size_adjusted": crit_adj})
    out = pd.DataFrame(rows).sort_values(["technology", "errors", "floor_frac"])
    print(out[["label", "errors", "floor_frac", "reject_nominal",
               "power_size_adjusted", "crit_size_adjusted"]]
          .round(3).to_string(index=False))
    return out


# ===========================================================================
# (I5) identified floor set under AR(1) errors
# ===========================================================================
def _pw_transform(e, rho):
    out = np.empty_like(e)
    out[0] = np.sqrt(1 - rho ** 2) * e[0]
    out[1:] = e[1:] - rho * e[:-1]
    return out


def _floor_loglik(lq, lc, phi, ar: bool):
    """Concentrated Gaussian log-likelihood of the floor model at fixed phi.

    iid errors: -n/2 ln(SSR/n).  AR(1) errors: exact Prais-Winsten likelihood,
    -n/2 ln(SSR*/n) + 1/2 ln(1 - rho^2), maximised over rho.
    """
    n = len(lc)
    x0s = [[lc.max(), b] for b in (0.05, 0.2, 0.5, 1.0)]

    def inner(rho):
        best = np.inf
        for x0 in x0s:
            def resid(th):
                e = np.log(phi + np.exp(th[0] - th[1] * lq)) - lc
                return _pw_transform(e, rho) if ar else e
            try:
                r = least_squares(resid, x0, bounds=([-50, 0.0], [50, 3.0]),
                                  max_nfev=3000)
            except Exception:
                continue
            best = min(best, 2 * r.cost)
        ll = -n / 2 * np.log(best / n)
        if ar:
            ll += 0.5 * np.log(1 - rho ** 2)
        return ll

    if not ar:
        return inner(0.0), 0.0
    r = minimize_scalar(lambda z: -inner(z), bounds=(-0.9, 0.99),
                        method="bounded", options={"xatol": 1e-3})
    return -r.fun, float(r.x)


def _set_one(args):
    tech, lq, lc, ar = args
    cmin = float(np.exp(lc).min())
    c_last = float(np.exp(lc[-1]))
    grid = np.linspace(0.0, 0.995 * cmin, 60)
    ll = []
    for phi in grid:
        v, rho = _floor_loglik(lq, lc, phi, ar)
        ll.append((phi, v, rho))
    d = pd.DataFrame(ll, columns=["phi", "loglik", "rho"])
    lmax = d.loglik.max()
    d["LR"] = 2 * (lmax - d.loglik)
    d["p"] = 1 - stats.chi2.cdf(d.LR, 1)
    d["technology"] = tech
    d["errors"] = "ar1" if ar else "iid"
    d["pct_of_2024"] = 100 * d.phi / c_last
    return d


def identified_set_ar1(tc) -> tuple[pd.DataFrame, pd.DataFrame]:
    jobs = []
    for tech in MAIN:
        g = _series(tc, tech)
        for ar in (False, True):
            jobs.append((tech, g.ln_q.values, g.ln_c.values, ar))
    with Pool(len(jobs)) as pool:
        res = pool.map(_set_one, jobs)
    full = pd.concat(res, ignore_index=True)
    summ = []
    for (tech, err), g in full.groupby(["technology", "errors"]):
        adm = g[g.p > 0.05]
        summ.append({"technology": tech, "errors": err,
                     "upper_pct_of_2024": float(adm.pct_of_2024.max()) if len(adm) else np.nan,
                     "upper_phi": float(adm.phi.max()) if len(adm) else np.nan,
                     "rho_at_max": float(g.loc[g.loglik.idxmax(), "rho"]),
                     "grid_max_pct": float(g.pct_of_2024.max())})
    summ = pd.DataFrame(summ)
    print(summ.round(3).to_string(index=False))
    return full, summ


# ===========================================================================
# (I6) HAC Wald test for a break at 2010
# ===========================================================================
def chow_hac(tc, split=2010) -> pd.DataFrame:
    rows = []
    for tech in MAIN:
        g = _series(tc, tech)
        D = (g.year.values >= split).astype(float)
        X = np.column_stack([g.ln_q.values, D, D * g.ln_q.values])
        for lags in (None, 8):
            m = hac_ols(g.ln_c.values, X, lags=lags)
            R = np.array([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
            w = m.wald_test(R, scalar=True)
            rows.append({"technology": tech, "label": g.label.iloc[0],
                         "nw_lags": m.cov_kwds["maxlags"] if hasattr(m, "cov_kwds") else lags,
                         "wald_F": float(w.statistic), "p": float(w.pvalue)})
    return pd.DataFrame(rows)


# ===========================================================================
def main() -> None:
    print("=" * 74)
    print("Inference under serially dependent errors")
    print("=" * 74)
    tc = pd.read_csv(C.PROC / "tech_costs.csv")

    print("\n[I1] Residual persistence")
    p = persistence(tc)
    p.to_csv(C.TAB / "i1_persistence.csv", index=False)
    print(p.round(3).to_string(index=False))

    print("\n[I2] Rolling-elasticity trend: bootstrap under a constant elasticity")
    rb = rolling_bootstrap(tc)
    rb.to_csv(C.TAB / "i2_rolling_bootstrap.csv", index=False)

    print("\n[I3] Decomposing the change in b-hat into g and m")
    gm = gm_decomposition()
    gm.to_csv(C.TAB / "i3_gm_decomposition.csv", index=False)
    print(gm.round(3).to_string(index=False))

    print("\n[I6] HAC Wald test for a break at 2010")
    ch = chow_hac(tc)
    ch.to_csv(C.TAB / "i6_chow_hac.csv", index=False)
    print(ch.round(4).to_string(index=False))

    print("\n[I5] Identified floor set, iid vs AR(1) errors")
    full, summ = identified_set_ar1(tc)
    full.to_csv(C.PROC / "floor_identified_sets_ar1.csv", index=False)
    summ.to_csv(C.TAB / "i5_identified_set_ar1.csv", index=False)

    print("\n[I4] Monte Carlo power, iid vs AR(1), nominal vs size-adjusted")
    pw = power_ar1(tc)
    pw.to_csv(C.TAB / "i4_power_ar1.csv", index=False)

    print("\nTables written to", C.TAB)


if __name__ == "__main__":
    main()
