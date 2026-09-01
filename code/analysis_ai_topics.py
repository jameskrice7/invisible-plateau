"""
analysis_ai_topics.py -- is AI directed at the slow-learning components?

This is the direct empirical test of Corollary 2. The corollary says that an
innovation raising the learning rate of a fast component brings the plateau
forward but cannot lower it; only innovation in the slowest component changes
the terminal cost. Applied to energy technology, the fast-learning component is
the module or cell itself -- the object of materials research -- while the
slow-learning components are the balance of system, siting, permitting,
interconnection, dispatch, operation and maintenance: the domain of
system-integration and operations research.

So the question is whether AI has diffused into the materials domains or the
systems domains of energy research.

Identification. Level differences between the two groups are not informative,
because control engineering is a computational discipline and electrochemistry
is not, so a systems topic would show a higher AI share even with no
differential diffusion. Every headline specification therefore includes topic
fixed effects and identifies from WITHIN-topic changes over time, with year
fixed effects absorbing the global AI wave, and with fossil-energy topics as a
benchmark group. The estimand is whether the AI share of a systems topic grew
faster than that of a materials topic, relative to their own baselines.

Specifications
  (1) Poisson (quasi-ML) for the AI count with log(total works) as offset,
      topic and year fixed effects, group-specific linear trends.
  (2) OLS on an empirical log-odds transform, weighted by total works.
  (3) An event study: group x year interactions, normalised at 2012, the start
      of the deep-learning era.

Outputs: output/tables/e*.csv, output/figures/figE1_materials_systems.pdf
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import config as CFG

warnings.filterwarnings("ignore")

SRC = CFG.RAW / "openalex_topic_year.csv"


def load() -> pd.DataFrame:
    if not SRC.exists():
        raise SystemExit(
            f"{SRC} not found.\n"
            "Run  python code/download_data.py  first; it fetches the "
            "topic-year extract from OpenAlex.")
    d = pd.read_csv(SRC)
    d = d[(d.year >= CFG.YEAR_MIN) & (d.year <= CFG.YEAR_MAX)]
    d = d[d.n_all > 0].copy()
    d["ai_share"] = d.n_ai / d.n_all
    # empirical log-odds: defined when n_ai = 0, which happens in early years
    d["log_odds"] = np.log((d.n_ai + 0.5) / (d.n_all - d.n_ai + 0.5))
    d["t"] = d.year - CFG.YEAR_MIN
    d["post"] = (d.year >= CFG.AI_ERA_START).astype(int)
    for g in ("materials", "systems", "fossil", "other_clean"):
        d[g] = (d.group == g).astype(int)
    return d


# ---------------------------------------------------------------------------
def descriptives(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for grp, g in d.groupby("group"):
        agg = g.groupby("year")[["n_all", "n_ai"]].sum()
        agg["share"] = agg.n_ai / agg.n_all
        rows.append({
            "group": grp, "n_topics": g.topic_id.nunique(),
            "works_2024": int(agg.n_all.loc[2024]),
            "share_1996": agg.share.loc[1996],
            "share_2012": agg.share.loc[CFG.AI_ERA_START],
            "share_2024": agg.share.loc[2024],
            "ratio_2024_1996": (agg.share.loc[2024] / agg.share.loc[1996]
                                if agg.share.loc[1996] > 0 else np.nan),
        })
    return pd.DataFrame(rows).sort_values("group")


def trend_models(d: pd.DataFrame) -> pd.DataFrame:
    """Group-specific trends in AI intensity, materials as the base group."""
    d = d[d.group.isin(["materials", "systems", "fossil"])].copy()
    d["sys_t"] = d.systems * d.t
    d["fos_t"] = d.fossil * d.t

    rows = []

    # (1) Poisson with offset, topic + year FE
    try:
        m1 = smf.glm("n_ai ~ sys_t + fos_t + C(topic_id) + C(year)",
                     data=d, family=sm.families.Poisson(),
                     offset=np.log(d.n_all)).fit(
            cov_type="cluster", cov_kwds={"groups": d.topic_id})
        for k, lab in [("sys_t", "systems x trend"), ("fos_t", "fossil x trend")]:
            rows.append({"spec": "Poisson, offset log(works), topic+year FE",
                         "term": lab, "coef": m1.params[k], "se": m1.bse[k],
                         "z": m1.tvalues[k], "p": m1.pvalues[k],
                         "n": int(m1.nobs)})
    except Exception as e:
        rows.append({"spec": "Poisson", "term": "FAILED", "coef": np.nan,
                     "se": np.nan, "z": np.nan, "p": np.nan, "n": 0,
                     "note": str(e)[:120]})

    # (2) OLS on empirical log-odds, weighted by total works
    m2 = smf.wls("log_odds ~ sys_t + fos_t + C(topic_id) + C(year)",
                 data=d, weights=d.n_all).fit(
        cov_type="cluster", cov_kwds={"groups": d.topic_id})
    for k, lab in [("sys_t", "systems x trend"), ("fos_t", "fossil x trend")]:
        rows.append({"spec": "WLS log-odds, topic+year FE",
                     "term": lab, "coef": m2.params[k], "se": m2.bse[k],
                     "z": m2.tvalues[k], "p": m2.pvalues[k], "n": int(m2.nobs)})

    # (3) unweighted OLS, for sensitivity to the weighting
    m3 = smf.ols("log_odds ~ sys_t + fos_t + C(topic_id) + C(year)",
                 data=d).fit(cov_type="cluster",
                             cov_kwds={"groups": d.topic_id})
    for k, lab in [("sys_t", "systems x trend"), ("fos_t", "fossil x trend")]:
        rows.append({"spec": "OLS log-odds, unweighted",
                     "term": lab, "coef": m3.params[k], "se": m3.bse[k],
                     "z": m3.tvalues[k], "p": m3.pvalues[k], "n": int(m3.nobs)})

    # (4) pre/post 2012 difference-in-differences
    d["sys_post"] = d.systems * d.post
    d["fos_post"] = d.fossil * d.post
    m4 = smf.wls("log_odds ~ sys_post + fos_post + C(topic_id) + C(year)",
                 data=d, weights=d.n_all).fit(
        cov_type="cluster", cov_kwds={"groups": d.topic_id})
    for k, lab in [("sys_post", "systems x post-2012"),
                   ("fos_post", "fossil x post-2012")]:
        rows.append({"spec": "WLS log-odds, post-2012 DiD",
                     "term": lab, "coef": m4.params[k], "se": m4.bse[k],
                     "z": m4.tvalues[k], "p": m4.pvalues[k], "n": int(m4.nobs)})

    return pd.DataFrame(rows)


def event_study(d: pd.DataFrame) -> pd.DataFrame:
    """Systems-minus-materials gap by year, normalised at 2012."""
    d = d[d.group.isin(["materials", "systems"])].copy()
    base = CFG.AI_ERA_START
    for y in sorted(d.year.unique()):
        if y != base:
            d[f"sy_{y}"] = d.systems * (d.year == y).astype(int)
    terms = " + ".join(f"sy_{y}" for y in sorted(d.year.unique()) if y != base)
    m = smf.wls(f"log_odds ~ {terms} + C(topic_id) + C(year)",
                data=d, weights=d.n_all).fit(
        cov_type="cluster", cov_kwds={"groups": d.topic_id})
    rows = [{"year": base, "coef": 0.0, "se": 0.0, "lo": 0.0, "hi": 0.0}]
    for y in sorted(d.year.unique()):
        if y == base:
            continue
        k = f"sy_{y}"
        rows.append({"year": y, "coef": m.params[k], "se": m.bse[k],
                     "lo": m.params[k] - 1.96 * m.bse[k],
                     "hi": m.params[k] + 1.96 * m.bse[k]})
    return pd.DataFrame(rows).sort_values("year")


def composition(d: pd.DataFrame) -> pd.DataFrame:
    """Where do AI-flagged clean-energy papers actually sit?"""
    c = d[d.group.isin(["materials", "systems", "other_clean"])]
    tot = c.groupby("year").n_ai.sum()
    rows = []
    for grp, g in c.groupby("group"):
        s = g.groupby("year").n_ai.sum() / tot
        rows.append({"group": grp,
                     "share_of_ai_1996": s.loc[1996],
                     "share_of_ai_2012": s.loc[CFG.AI_ERA_START],
                     "share_of_ai_2024": s.loc[2024]})
    return pd.DataFrame(rows)


def topic_table(d: pd.DataFrame) -> pd.DataFrame:
    """Per-topic AI intensity, 1996 vs 2024, with within-topic growth."""
    rows = []
    for (tid, name, grp), g in d.groupby(["topic_id", "topic_name", "group"]):
        g = g.set_index("year")
        if 1996 not in g.index or 2024 not in g.index:
            continue
        m = sm.OLS(g.log_odds.values,
                   sm.add_constant((g.index.values - 1996).astype(float))).fit()
        rows.append({"topic_id": tid, "topic": name, "group": grp,
                     "works_2024": int(g.n_all.loc[2024]),
                     "share_1996": g.ai_share.loc[1996],
                     "share_2024": g.ai_share.loc[2024],
                     "log_odds_trend": m.params[1]})
    return pd.DataFrame(rows).sort_values(["group", "log_odds_trend"],
                                          ascending=[True, False])


# ---------------------------------------------------------------------------
def make_figure(ev: pd.DataFrame, desc: pd.DataFrame, d: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from make_figures import PAL, DASH, MARK, MUTED, save, grid

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7))

    ax = axes[0]
    for i, grp in enumerate(["materials", "systems", "fossil"]):
        g = d[d.group == grp].groupby("year")[["n_all", "n_ai"]].sum()
        ax.plot(g.index, 100 * g.n_ai / g.n_all, color=PAL[i], ls=DASH[i],
                marker=MARK[i], markevery=3, label=grp.capitalize(), zorder=3)
    ax.axvline(CFG.AI_ERA_START, color=MUTED, lw=0.8, ls=DASH[2], zorder=1)
    ax.set_xlabel("Year")
    ax.set_ylabel("AI-method papers (% of topic)")
    ax.set_title("(a) AI intensity by research domain", loc="left")
    ax.legend(loc="upper left")
    grid(ax)

    ax = axes[1]
    ax.axhline(0, color=MUTED, lw=0.9, zorder=2)
    ax.axvline(CFG.AI_ERA_START, color=MUTED, lw=0.8, ls=DASH[2], zorder=1)
    ax.plot(ev.year, ev.coef, color=PAL[1], marker=MARK[1], markevery=2,
            zorder=3)
    ax.fill_between(ev.year, ev.lo, ev.hi, color=PAL[1], alpha=0.15, lw=0,
                    zorder=2)
    ax.set_xlabel("Year")
    ax.set_ylabel("Systems minus materials (log-odds)")
    ax.set_title("(b) Within-topic gap, normalised at 2012", loc="left")
    grid(ax)
    save(fig, "figE1_materials_systems")


# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 74)
    print("Is AI directed at the slow-learning components? (Corollary 2)")
    print("=" * 74)
    d = load()
    print(f"panel: {len(d)} topic-years, {d.topic_id.nunique()} topics, "
          f"{d.year.min()}-{d.year.max()}")

    print("\n[E1] AI intensity by domain")
    desc = descriptives(d)
    desc.to_csv(CFG.TAB / "e1_domain_descriptives.csv", index=False)
    print(desc.round(5).to_string(index=False))

    print("\n[E2] Group-specific trends (materials is the base group)")
    tr = trend_models(d)
    tr.to_csv(CFG.TAB / "e2_group_trends.csv", index=False)
    print(tr.round(5).to_string(index=False))

    print("\n[E3] Event study, systems minus materials")
    ev = event_study(d)
    ev.to_csv(CFG.TAB / "e3_event_study.csv", index=False)
    print(ev[ev.year.isin([1996, 2000, 2005, 2010, 2012, 2015, 2020, 2024])]
          .round(4).to_string(index=False))

    print("\n[E4] Composition of AI-flagged clean-energy work")
    comp = composition(d)
    comp.to_csv(CFG.TAB / "e4_composition.csv", index=False)
    print(comp.round(4).to_string(index=False))

    print("\n[E5] By topic")
    tt = topic_table(d)
    tt.to_csv(CFG.TAB / "e5_topics.csv", index=False)
    print(tt.round(4).to_string(index=False))

    print("\n[figure]")
    try:
        make_figure(ev, desc, d)
    except Exception as e:
        print("   figure failed:", type(e).__name__, e)

    print("\nDone. Tables in", CFG.TAB)


if __name__ == "__main__":
    main()
