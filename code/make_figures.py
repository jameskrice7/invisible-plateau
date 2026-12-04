"""
make_figures.py -- all figures for the paper.

Design notes
------------
Journal figures are read on paper as often as on screen, so every series
carries a *second* encoding besides hue (line style and marker), and the
categorical palette is the Okabe-Ito colour-vision-deficiency safe set assigned
in a fixed order.  The order used here passes the adjacent-pair CVD separation,
normal-vision, lightness and chroma checks; the two lighter hues fall below a
3:1 contrast ratio against white, which is why every series is also named in a
legend or labelled directly rather than identified by colour alone.

No chart in this file uses two y-axes.  Where two quantities of different scale
need comparing they are drawn as separate panels.

Outputs: output/figures/*.pdf (vector, for LaTeX) and *.png (for quick viewing)
"""
from __future__ import annotations

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

import config as CFG

# --------------------------------------------------------------------------
# style
# --------------------------------------------------------------------------
PAL = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9"]
DASH = [(0, ()), (0, (5, 1.6)), (0, (1.4, 1.4)), (0, (6, 1.5, 1.2, 1.5)),
        (0, (3, 1.2, 1.2, 1.2)), (0, (8, 2))]
MARK = ["o", "s", "^", "D", "v", "P"]
INK, MUTED = "#1a1a1a", "#6b6b6b"

mpl.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 300,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "font.size": 9.5,
    "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "grid.color": "#dddddd", "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 8.5,
    "lines.linewidth": 1.6, "lines.markersize": 4.5,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def save(fig, name: str) -> None:
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(CFG.FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"    {name}.pdf / .png")


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)


# ==========================================================================
def fig1_experience_curve():
    sol = pd.read_csv(CFG.PROC / "solar_long.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))

    # -- panel a: the log-log experience curve --------------------------
    ax = axes[0]
    m = sm.OLS(sol.ln_c, sm.add_constant(sol.ln_q)).fit()
    xs = np.linspace(sol.ln_q.min(), sol.ln_q.max(), 100)
    ax.plot(np.exp(xs), np.exp(m.params[0] + m.params[1] * xs),
            color=MUTED, lw=1.2, ls=DASH[1], zorder=2,
            label=f"Wright fit: $b$ = {-m.params[1]:.3f}")
    sc = ax.scatter(sol.cum_capacity_mw, sol.price_usd_per_w,
                    c=sol.year, cmap="viridis", s=22, zorder=3,
                    edgecolor="white", linewidth=0.4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Cumulative installed capacity (MW, log scale)")
    ax.set_ylabel("Module price (2023 USD/W, log scale)")
    ax.set_title("(a) Solar PV modules, 1975–2024", loc="left")
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.045)
    cb.set_label("Year", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)
    ax.legend(loc="lower left")
    grid(ax)

    # -- panel b: residuals from the Wright fit over time ---------------
    ax = axes[1]
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.plot(sol.year, m.resid, color=PAL[0], marker=MARK[0], lw=1.4, zorder=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Residual (log points)")
    ax.set_title("(b) Departures from a constant learning rate", loc="left")
    grid(ax, axis="y")
    save(fig, "fig1_experience_curve")


def fig2_rolling_learning():
    roll = pd.read_csv(CFG.TAB / "t2_rolling_windows.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for i, (tech, g) in enumerate(roll.groupby("label")):
        g = g.sort_values("mid_year")
        ax.plot(g.mid_year, g.b, color=PAL[i], ls=DASH[i], marker=MARK[i],
                markevery=3, label=tech, zorder=3)
        ax.fill_between(g.mid_year, g.b - 1.96 * g.se, g.b + 1.96 * g.se,
                        color=PAL[i], alpha=0.13, lw=0, zorder=2)
    ax.set_xlabel("Mid-point of 15-year estimation window")
    ax.set_ylabel("Learning elasticity  $\\hat{b}$")
    ax.set_title("Measured learning elasticities are rising, not falling",
                 loc="left")
    ax.legend(loc="upper left")
    grid(ax)
    save(fig, "fig2_rolling_learning")


def fig3_identification():
    d = pd.read_csv(CFG.TAB / "t7_elasticity_windows.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))

    ax = axes[0]
    lim = [0, max(d.b_hat.max(), d.g_over_m.max()) * 1.05]
    ax.plot(lim, lim, color=MUTED, lw=0.9, ls=DASH[2], zorder=2,
            label="45$^\\circ$ line")
    for i, (lab, g) in enumerate(d.groupby("label")):
        ax.scatter(g.g_over_m, g.b_hat, color=PAL[i], marker=MARK[i], s=26,
                   label=lab, zorder=3, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Ratio of trends  $g/m$")
    ax.set_ylabel("Estimated elasticity  $\\hat{b}$")
    ax.set_title("(a) The elasticity is a ratio of two trends", loc="left")
    ax.legend(loc="upper left")
    grid(ax)

    ax = axes[1]
    for i, (lab, g) in enumerate(d.groupby("label")):
        g = g.sort_values("mid_year")
        ax.plot(g.mid_year, g.m_deploy_growth, color=PAL[i], ls=DASH[i],
                marker=MARK[i], markevery=3, label=lab, zorder=3)
    ax.set_xlabel("Mid-point of estimation window")
    ax.set_ylabel("Deployment growth  $m$  (log points/year)")
    ax.set_title("(b) Deployment growth is decelerating", loc="left")
    ax.legend(loc="upper right")
    grid(ax)
    save(fig, "fig3_identification")


def fig4_horserace():
    oos = pd.read_csv(CFG.TAB / "t6_horserace_oos.csv")
    oos = oos[oos.label.isin(["Solar PV module", "Onshore wind", "Offshore wind"])]
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    ax.axhline(1.0, color=MUTED, lw=0.9, ls=DASH[2], zorder=2)
    ax.text(10.1, 1.0, "equal accuracy", fontsize=8, color=MUTED,
            va="center", ha="left")
    for i, (lab, g) in enumerate(oos.groupby("label")):
        g = g.sort_values("h")
        ax.plot(g.h, g.ratio, color=PAL[i], ls=DASH[i], marker=MARK[i],
                label=lab, zorder=3)
    ax.set_xlabel("Forecast horizon (years)")
    ax.set_ylabel("RMSE ratio, time trend $\\div$ Wright's law")
    ax.set_title("Which law forecasts better differs by technology", loc="left")
    ax.annotate("Wright better", xy=(0.03, 0.93), xycoords="axes fraction",
                fontsize=8, color=MUTED)
    ax.annotate("time trend better", xy=(0.03, 0.06), xycoords="axes fraction",
                fontsize=8, color=MUTED)
    ax.set_xlim(0.5, 12)
    ax.legend(loc="center right")
    grid(ax)
    save(fig, "fig4_horserace")


def fig5_power():
    pw = pd.read_csv(CFG.TAB / "i4_power_ar1.csv")
    dh = pd.read_csv(CFG.TAB / "t9_detection_horizon.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))

    ax = axes[0]
    order = ["Solar PV module", "Onshore wind", "Offshore wind"]
    for i, lab in enumerate(order):
        for err, ls, mk in (("iid", DASH[0], MARK[i]), ("ar1", DASH[1], None)):
            g = pw[(pw.label == lab) & (pw.errors == err)].sort_values("floor_frac")
            ax.plot(100 * g.floor_frac, g.power_size_adjusted, color=PAL[i],
                    ls=ls, marker=mk if mk else MARK[i], mfc="white" if err == "ar1" else PAL[i],
                    label=f"{lab}, {'iid' if err == 'iid' else 'AR(1)'} errors",
                    zorder=3)
    ax.axhline(0.8, color=MUTED, lw=0.9, ls=DASH[2], zorder=2)
    ax.text(62, 0.83, "80% power", fontsize=8, color=MUTED)
    ax.set_xlabel("True floor, as % of terminal cost")
    ax.set_ylabel("Size-adjusted detection probability")
    ax.set_title("(a) Power to detect a cost floor", loc="left")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", fontsize=6.8)
    grid(ax)

    ax = axes[1]
    for i, (lab, g) in enumerate(dh.groupby("label", sort=False)):
        g = g.sort_values("extra_doublings")
        k = order.index(lab) if lab in order else i
        ax.plot(g.extra_doublings, g.power, color=PAL[k], ls=DASH[k],
                marker=MARK[k], label=lab, zorder=3)
    ax.axhline(0.8, color=MUTED, lw=0.9, ls=DASH[2], zorder=2)
    ax.text(0.2, 0.83, "80% power", fontsize=8, color=MUTED)
    ax.set_xlabel("Further doublings of cumulative deployment")
    ax.set_ylabel("Probability the floor is detected")
    ax.set_title("(b) How much more data would be needed (iid)", loc="left")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left")
    grid(ax)
    save(fig, "fig5_power")


def fig6_ai_direction():
    g = pd.read_csv(CFG.PROC / "ai_global_dedup.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))

    ax = axes[0]
    for i, (col, lab) in enumerate([("ai_clean", "Clean energy research"),
                                    ("ai_fossil", "Fossil energy research"),
                                    ("ai_clean_nomech",
                                     "Clean, excl. resource forecasting")]):
        ax.plot(g.year, 100 * g[col], color=PAL[i], ls=DASH[i], marker=MARK[i],
                markevery=3, label=lab, zorder=3)
    ax.axvline(CFG.AI_ERA_START, color=MUTED, lw=0.8, ls=DASH[2], zorder=1)
    ax.text(CFG.AI_ERA_START + 0.4, 2.5, "deep-learning era", fontsize=8,
            color=MUTED, rotation=90, va="bottom")
    ax.set_xlabel("Year")
    ax.set_ylabel("AI-method papers (% of field)")
    ax.set_title("(a) AI has diffused into energy research", loc="left")
    ax.legend(loc="upper left")
    grid(ax)

    ax = axes[1]
    ax.axhline(0, color=MUTED, lw=0.9, zorder=2)
    ax.axvline(CFG.AI_ERA_START, color=MUTED, lw=0.8, ls=DASH[2], zorder=1)
    ax.plot(g.year, g.log_ratio, color=PAL[2], ls=DASH[0], marker=MARK[2],
            markevery=2, zorder=3)
    ax.fill_between(g.year, g.log_ratio, 0, where=(g.log_ratio < 0),
                    color=PAL[2], alpha=0.15, lw=0, zorder=2)
    ax.set_xlabel("Year")
    ax.set_ylabel("ln(clean AI share / fossil AI share)")
    ax.set_title("(b) No tilt toward clean research", loc="left")
    grid(ax, axis="y")
    save(fig, "fig6_ai_direction")


def fig7_plateau():
    tc = pd.read_csv(CFG.PROC / "tech_costs.csv")
    pt = pd.read_csv(CFG.TAB / "t14_plateau_projection.csv")
    from projection_policy import deployment_path

    techs = ["solar_module", "onshore_wind", "offshore_wind"]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), sharex=True)
    for k, tech in enumerate(techs):
        ax = axes[k]
        g = (tc[tc.technology == tech].dropna(subset=["ln_c", "ln_q"])
             .sort_values("year").reset_index(drop=True))
        years, lqf, _ = deployment_path(g, 2060)
        lq_last, c_last = float(g.ln_q.iloc[-1]), float(np.exp(g.ln_c.iloc[-1]))

        ax.plot(g.year, np.exp(g.ln_c), color=INK, lw=1.5, zorder=4,
                label="observed")
        sub = pt[pt.technology == tech]
        lo = hi = None
        for _, r in sub.iterrows():
            path = (c_last * np.exp(-r.beta * (lqf - lq_last)) if r.floor_phi <= 0
                    else r.floor_phi + max(c_last - r.floor_phi, 1e-12)
                    * np.exp(-r.beta * (lqf - lq_last)))
            if r.model == "Wright (no floor)":
                ax.plot(years, path, color=PAL[0], ls=DASH[1], zorder=3,
                        label="no floor")
                lo = path
            elif r.model == "highest admissible floor":
                ax.plot(years, path, color=PAL[1], ls=DASH[2], zorder=3,
                        label="highest floor the\ndata cannot reject")
                hi = path
        if lo is not None and hi is not None:
            ax.fill_between(years, lo, hi, color=PAL[0], alpha=0.13, lw=0,
                            zorder=2)
        ax.set_yscale("log")
        ax.set_title(f"({'abc'[k]}) {g.label.iloc[0]}", loc="left")
        ax.set_xlabel("Year")
        if k == 0:
            ax.set_ylabel("Cost (real USD, log scale)")
            ax.legend(loc="lower left", fontsize=7.8)
        grid(ax)
    fig.suptitle("Projected cost paths and the identified set for the plateau",
                 x=0.01, ha="left", fontsize=10.5)
    save(fig, "fig7_plateau")


def fig8_identified_set():
    fs = pd.read_csv(CFG.PROC / "floor_identified_sets.csv")
    ar = pd.read_csv(CFG.PROC / "floor_identified_sets_ar1.csv")
    ar = ar[ar.errors == "ar1"]
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    order = ["solar_module", "onshore_wind", "offshore_wind"]
    for i, tech in enumerate(order):
        g = fs[fs.technology == tech].sort_values("phi")
        lab = g.label.iloc[0]
        c24 = g.cost_2024.iloc[0]
        ax.plot(100 * g.phi / c24, g.p, color=PAL[i], ls=DASH[0],
                marker=MARK[i], markevery=6, label=f"{lab}, iid", zorder=3)
        h = ar[ar.technology == tech].sort_values("phi")
        ax.plot(h.pct_of_2024, h.p, color=PAL[i], ls=DASH[1], marker=MARK[i],
                mfc="white", markevery=6, label=f"{lab}, AR(1)", zorder=3)
    ax.axhline(0.05, color=MUTED, lw=0.9, ls=DASH[2], zorder=2)
    ax.text(1, 0.075, "5% level", fontsize=8, color=MUTED)
    ax.set_xlabel("Candidate cost floor, as % of the 2024 cost")
    ax.set_ylabel("$p$-value of the restriction")
    ax.set_title("Floors the data cannot reject", loc="left")
    ax.legend(loc="upper right", fontsize=7)
    grid(ax)
    save(fig, "fig8_identified_set")


def fig9_crossover():
    d = pd.read_csv(CFG.PROC / "country_crossover_detail.csv")
    d = d.dropna(subset=["cheapest_clean"]).sort_values("cheapest_clean")
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    y = np.arange(len(d))
    ax.barh(y, 100 * d.cheapest_clean, color=PAL[0], height=0.72, zorder=3)
    ax.axvline(100 * 0.045, color=PAL[1], lw=1.3, ls=DASH[1], zorder=4,
               label="cheap new gas, stress test (4.5c)")
    ax.axvline(100 * 0.100, color=PAL[3], lw=1.3, ls=DASH[3], zorder=4,
               label="IRENA weighted-average new fossil (10.0c)")
    ax.set_yticks(y)
    ax.set_yticklabels(d.entity, fontsize=6.4)
    ax.set_xlabel("Cheapest clean LCOE, US cents per kWh (latest year)")
    ax.set_title("Where clean generation is already the cheapest option",
                 loc="left")
    ax.legend(loc="lower right")
    ax.invert_yaxis()
    grid(ax, axis="x")
    save(fig, "fig9_crossover")


# ==========================================================================
def main() -> None:
    print("=" * 74)
    print("Building figures")
    print("=" * 74)
    for fn in (fig1_experience_curve, fig2_rolling_learning, fig3_identification,
               fig4_horserace, fig5_power, fig6_ai_direction, fig7_plateau,
               fig8_identified_set, fig9_crossover):
        try:
            fn()
        except Exception as e:
            print(f"    !! {fn.__name__} failed: {type(e).__name__}: {e}")
    print("\nFigures written to", CFG.FIG)


if __name__ == "__main__":
    main()
