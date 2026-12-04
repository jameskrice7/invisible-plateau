"""
make_figures_appendix.py -- figures for the robustness appendices.

Style is inherited from make_figures.py: the Okabe-Ito colour-vision-safe
palette in fixed order, a second encoding (line style and marker) on every
series so the figures survive greyscale printing, no dual axes, and a legend
wherever more than one series appears.

Outputs: output/figures/figA*.pdf and .png
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

import config as CFG
from make_figures import PAL, DASH, MARK, INK, MUTED, save, grid


def figA1_window_length():
    d = pd.read_csv(CFG.TAB / "b1_window_length.csv")
    tc = pd.read_csv(CFG.PROC / "tech_costs.csv")
    techs = ["solar_module", "onshore_wind", "offshore_wind"]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.5))
    for k, tech in enumerate(techs):
        ax = axes[k]
        g = (tc[tc.technology == tech].dropna(subset=["ln_c", "ln_q"])
             .sort_values("year").reset_index(drop=True))
        for i, w in enumerate((10, 15, 20)):
            recs = []
            if len(g) < w + 5:
                continue
            for j in range(len(g) - w + 1):
                wdw = g.iloc[j:j + w]
                m = sm.OLS(wdw.ln_c.values, sm.add_constant(wdw.ln_q.values)).fit()
                recs.append((int(wdw.year.median()), -m.params[1]))
            r = np.array(recs)
            ax.plot(r[:, 0], r[:, 1], color=PAL[i], ls=DASH[i], marker=MARK[i],
                    markevery=4, label=f"{w}-year window", zorder=3)
        ax.set_title(f"({'abc'[k]}) {g.label.iloc[0]}", loc="left")
        ax.set_xlabel("Window mid-point")
        if k == 0:
            ax.set_ylabel("Learning elasticity  $\\hat{b}$")
            ax.legend(loc="upper left", fontsize=8)
        grid(ax)
    fig.suptitle("The rising elasticity is not an artefact of window length",
                 x=0.01, ha="left", fontsize=10.5)
    save(fig, "figA1_window_length")


def figA2_spurious():
    """Residuals from the Wright regressions: the spurious-regression signature."""
    tc = pd.read_csv(CFG.PROC / "tech_costs.csv")
    diag = pd.read_csv(CFG.TAB / "b5_spurious.csv").set_index("technology")
    techs = ["solar_module", "onshore_wind", "offshore_wind"]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.4))
    for k, tech in enumerate(techs):
        ax = axes[k]
        g = (tc[tc.technology == tech].dropna(subset=["ln_c", "ln_q"])
             .sort_values("year"))
        m = sm.OLS(g.ln_c.values, sm.add_constant(g.ln_q.values)).fit()
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
        ax.plot(g.year, m.resid, color=PAL[k], ls=DASH[0], marker=MARK[k],
                markevery=3, zorder=3)
        ax.fill_between(g.year, m.resid, 0, color=PAL[k], alpha=0.13, lw=0,
                        zorder=2)
        dw = diag.loc[tech, "durbin_watson"]
        eg = diag.loc[tech, "eg_resid_adf_p"]
        ax.set_title(f"({'abc'[k]}) {g.label.iloc[0]}", loc="left")
        # place the annotation in whichever vertical half has less ink
        top = np.mean(m.resid > 0) < 0.5
        ax.annotate(f"Durbin–Watson {dw:.2f}\nEngle–Granger $p$ = {eg:.3f}",
                    xy=(0.03, 0.90 if top else 0.06), xycoords="axes fraction",
                    va="top" if top else "bottom",
                    fontsize=8, color=MUTED,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none",
                              alpha=0.82))
        ax.set_xlabel("Year")
        if k == 0:
            ax.set_ylabel("Wright residual (log points)")
        grid(ax, axis="y")
    fig.suptitle("Residuals wander: the signature of a spurious regression",
                 x=0.01, ha="left", fontsize=10.5)
    save(fig, "figA2_spurious")


def figA3_national():
    d = pd.read_csv(CFG.TAB / "d1_national_learning.csv").sort_values("b")
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    y = np.arange(len(d))
    ax.barh(y, d.b, xerr=1.96 * d.se, color=PAL[0], height=0.72, zorder=3,
            error_kw=dict(ecolor=MUTED, lw=0.7, capsize=1.5))
    ax.axvline(0.1941, color=PAL[1], lw=1.3, ls=DASH[1], zorder=4,
               label="global pooled estimate (0.194)")
    ax.axvline(0, color=MUTED, lw=0.8, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(d.iso3, fontsize=7)
    ax.set_xlabel("National learning elasticity, onshore wind")
    ax.set_title("A single global learning rate conceals wide dispersion",
                 loc="left")
    ax.legend(loc="lower right")
    grid(ax, axis="x")
    save(fig, "figA3_national_learning")


def figA4_power_noise():
    d = pd.read_csv(CFG.TAB / "c1_power_noise.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for k, (lab, g) in enumerate(d.groupby("label")):
        ax = axes[k]
        for i, (ff, gg) in enumerate(g.groupby("floor_frac")):
            gg = gg.sort_values("noise_multiple")
            ax.plot(gg.noise_multiple, gg.power, color=PAL[i], ls=DASH[i],
                    marker=MARK[i], label=f"floor at {int(100*ff)}% of terminal cost",
                    zorder=3)
        ax.axhline(0.8, color=MUTED, lw=0.9, ls=DASH[2], zorder=2)
        ax.set_xlabel("Residual noise, multiple of the observed $\\sigma$")
        ax.set_title(f"({'ab'[k]}) {lab}", loc="left")
        ax.set_ylim(0, 1.05)
        if k == 0:
            ax.set_ylabel("Probability the floor is detected")
            ax.legend(loc="upper right", fontsize=8)
        grid(ax)
    fig.suptitle("Even far cleaner data would not reveal a floor in wind",
                 x=0.01, ha="left", fontsize=10.5)
    save(fig, "figA4_power_noise")


def figA5_battery():
    tc = pd.read_csv(CFG.PROC / "tech_costs.csv")
    b = tc[tc.technology == "battery"].dropna(subset=["cost"]).sort_values("year")
    roll = pd.read_csv(CFG.TAB / "d2_battery_rolling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))

    ax = axes[0]
    ax.plot(b.year, b.cost, color=PAL[0], marker=MARK[0], markevery=3, zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("Year")
    ax.set_ylabel("Cell price (real USD/kWh, log scale)")
    ax.set_title("(a) Lithium-ion cell prices, 1991–2024", loc="left")
    grid(ax)

    ax = axes[1]
    ax.plot(roll.mid_year, roll.decline_pct_yr, color=PAL[1], ls=DASH[1],
            marker=MARK[1], zorder=3)
    ax.set_xlabel("Mid-point of 15-year window")
    ax.set_ylabel("Annual rate of decline (%)")
    ax.set_title("(b) Rolling rate of decline shows no saturation", loc="left")
    ax.set_ylim(0, None)
    grid(ax)
    save(fig, "figA5_battery")


def figA6_calibration():
    d = pd.read_csv(CFG.TAB / "c4_solar_calibration.csv").dropna(subset=["b_residual"])
    piv_r = d.pivot(index="wacc", columns="capacity_factor", values="b_residual")
    piv_s = d.pivot(index="wacc", columns="capacity_factor", values="module_share_2024")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for ax, piv, title, fmt in [
            (axes[0], piv_s, "(a) Module share of LCOE, 2024", "{:.2f}"),
            (axes[1], piv_r, "(b) Residual learning elasticity", "{:.2f}")]:
        im = ax.imshow(piv.values, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{c:.3f}" for c in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{i:.3f}" for i in piv.index])
        ax.set_xlabel("Capacity factor")
        ax.set_ylabel("Cost of capital")
        ax.set_title(title, loc="left")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, fmt.format(v), ha="center", va="center",
                            fontsize=8.5,
                            color="white" if v > np.nanmean(piv.values) else INK)
        ax.grid(False)
    axes[1].annotate("module elasticity is 0.57 throughout;\n"
                     "the residual is faster in every cell",
                     xy=(0.02, -0.42), xycoords="axes fraction", fontsize=8,
                     color=MUTED)
    save(fig, "figA6_calibration")


def main() -> None:
    print("Building appendix figures")
    for fn in (figA1_window_length, figA2_spurious, figA3_national,
               figA4_power_noise, figA5_battery, figA6_calibration):
        try:
            fn()
        except Exception as e:
            print(f"    !! {fn.__name__}: {type(e).__name__}: {e}")
    print("Done ->", CFG.FIG)


if __name__ == "__main__":
    main()
