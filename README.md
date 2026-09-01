# The Invisible Plateau

### Experience Curves, Artificial Intelligence, and the Terminal Cost of the Green Transition

**James Rice** · University of Essex · September 2026

[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/main.pdf)
[![Code licence: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Paper & data: CC BY 4.0](https://img.shields.io/badge/paper%20%26%20data-CC%20BY%204.0-lightgrey)](LICENSE-PAPER-AND-DATA.md)

**📄 Read the paper: [`paper/main.pdf`](paper/main.pdf)** — 51 pages, 16 figures,
24 tables, 60 references.

This is the complete replication package: every line of code, every raw and
derived dataset, every figure and table, and the manuscript source. All data
come from public sources requiring no licence, key or registration, so the
results can be reproduced by anyone with an internet connection.

---

## Abstract

Integrated assessment models, national decarbonisation plans and the ratchet
mechanism of the Paris Agreement all rest on a projection of where clean energy
costs eventually stop falling — the technological plateau. This paper asks
whether that plateau can be identified from available data, and what artificial
intelligence does to it. We show theoretically that when a technology's cost is
a sum of components with heterogeneous learning rates, its measured learning
elasticity must decline at a rate equal to the share-weighted variance of
component rates: saturation is generic. In the data the opposite happens —
measured elasticities *rise* — and we show this is an identification artefact,
because the experience-curve slope is arithmetically the ratio of the
cost-decline trend to the deployment-growth trend. Monte Carlo experiments
calibrated to real deployment paths show a cost floor is undetectable until a
technology is already most of the way to it. We therefore report the plateau as
an identified set rather than a point forecast, and document that AI has
diffused rapidly into energy research without being clean-directed.

---

## What the paper does

It asks whether the *technological plateau* of clean energy — the cost level at
which the exponential decline ends — can be identified from the data that
exist, and what artificial intelligence does to it.

1. **Theory.** When a technology's cost is a sum of components with different
   learning rates, its measured learning elasticity must fall over time, at a
   rate exactly equal to the share-weighted variance of the component rates,
   converging to the slowest component's rate. Saturation is generic.
   A corollary: innovation in a fast-learning component brings the plateau
   *forward* but cannot move it *down*.

2. **The data reject the prediction.** Measured elasticities are *rising*
   (onshore wind: 0.09 → 0.81 across rolling windows). This is an
   identification artefact: the experience-curve slope equals the ratio of the
   cost-decline trend to the deployment-growth trend (correlation 0.999), and
   deployment growth has decelerated significantly.

3. **The plateau is invisible.** Log deployment and calendar time are nearly
   collinear (VIF up to 134). A pure time trend forecasts onshore wind costs
   ~2× better than Wright's law out of sample; for solar modules the reverse
   holds. Monte Carlo experiments show a genuine cost floor at 25% of terminal
   cost is detected 16% of the time for solar modules and 2% for onshore wind;
   onshore wind does not reach 80% power this century.

4. **The plateau as an identified set.** Floors up to 13% of 2024 cost cannot
   be rejected for solar modules, 38% for onshore wind, and 96% for offshore
   wind.

5. **AI is not clean-directed.** AI-method use in clean-energy research rose
   30-fold (0.23% → 6.98%, 1996–2024), but fossil-energy research is the more
   AI-intensive field in 24 of 29 years, by 32 log points on average.

6. **Within clean energy, AI sits in systems — but is moving to materials.**
   In 2024, 11.5% of system-integration papers use AI methods against 3.9% of
   materials papers (solar resource forecasting 37.9%; perovskites 1.8%).
   Systems is where the theory says innovation could lower the terminal cost.
   But materials AI intensity has grown 37-fold against 15-fold for systems,
   and materials' share of AI-flagged clean-energy work tripled from 11% (2012)
   to 33% (2024) — a shift toward the margin that can only change the
   transition's *timing*, not its endpoint.

---

## Quick start

```bash
pip install -r requirements.txt
python run_all.py            # full pipeline (~30-50 min, dominated by Monte Carlo)
cd paper && latexmk -pdf main.tex
```

To reuse the shipped raw data instead of re-downloading:

```bash
python run_all.py --skip-download
```

---

## Layout

```
AI-Green-Transition-Replication/
├── README.md               this file
├── requirements.txt
├── run_all.py              runs the whole pipeline
├── code/
│   ├── config.py                    all parameters, topic IDs, query strings
│   ├── download_data.py             fetches every raw dataset (resumable)
│   ├── build_panels.py              constructs the analysis datasets
│   ├── analysis_learning.py         Section 4: experience curves
│   ├── analysis_identification.py   Section 5: identification + Monte Carlo
│   ├── analysis_ai.py               Section 6: AI direction and country panels
│   ├── projection_policy.py         Section 7: plateau projection, policy
│   ├── analysis_robustness.py       Appendices A–D: robustness, corroboration
│   ├── make_figures.py              the nine main-text figures
│   ├── make_figures_appendix.py     the six appendix figures
│   └── make_manifest.py             hashes data/raw and writes MANIFEST.csv
├── data/
│   ├── raw/                MANIFEST.csv + every file exactly as downloaded
│   └── processed/          constructed panels
├── output/
│   ├── tables/             every estimation result as CSV (t1–t16)
│   └── figures/            fig1–fig9 in PDF and PNG
└── paper/
    ├── main.tex
    ├── references.bib      56 entries, 41 cited
    └── main.pdf
```

---

## Data sources

Every source is public and needs no key, licence or registration.

| File | Source | Content |
|---|---|---|
| `owid_solar_price_capacity.csv` | OWID (Nemet 2009; Farmer & Lafond 2016; IRENA) | Solar PV module price and cumulative capacity, 1975–2024 |
| `owid_lcoe_by_technology.csv` | IRENA via OWID | LCOE by technology and country, 1984–2024 |
| `owid_capacity_by_technology.csv` | IRENA via OWID | Cumulative capacity by technology, 2000–2024 |
| `owid_battery_prices.csv` | Ziegler & Trancik (2021); BNEF via OWID | Li-ion cell price, 1991–2024 |
| `owid_solar_capacity_country.csv` | IRENA via OWID | Solar capacity by country |
| `owid_wind_capacity_country.csv` | IRENA via OWID | Wind capacity by country |
| `owid_carbon_intensity.csv` | Ember; Energy Institute via OWID | Grid carbon intensity, 1990–2025 |
| `owid_renewable_share.csv` | Ember; Energy Institute via OWID | Renewable share of electricity |
| `owid_energy_data.csv` | OWID energy dataset | Country-year energy panel, 130 variables |
| `owid_co2_data.csv` | Global Carbon Project via OWID | Country-year emissions panel |
| `epoch_notable_ai_models.csv` | Epoch AI | Training compute of notable ML models |
| `worldbank_indicators.csv` | World Bank WDI API | GDP (PPP), population, R&D, energy use |
| `openalex_country_year.csv` | OpenAlex API | Country-year counts of energy works, AI-flagged |
| `openalex_topic_reference.csv` | OpenAlex | Topic ID → name, clean/fossil, materials/systems |

`data/raw/MANIFEST.csv` records a SHA-256 hash, byte count, row count and
retrieval timestamp for every file, so a replicator can verify byte-level
agreement or detect that an upstream series has been revised.

### Note on OpenAlex

OpenAlex now applies a **daily free-usage budget** to filtered/search queries
(single-entity lookups by ID remain free). A full extract can exhaust it; the
budget resets at 00:00 UTC. `download_data.py` is therefore **resumable**: it
skips any file already present in `data/raw/` unless `--force` is passed, so an
interrupted extract can be finished the next day without re-fetching anything.

Two optional extracts in `download_data.py` were not needed for the results in
the paper and are not shipped:

* `openalex_topic_year.csv` — topic-level AI intensity, which would allow a
  direct test of Corollary 2 (is AI directed at the *slow-learning*
  system-integration components, or at fast-learning materials?). The code is
  written and will run on the next reset of the OpenAlex budget.
* the `cs_all` series in the country panel, which used an incorrect field-filter
  syntax and returned empty; it was intended to strengthen the shift-share
  instrument. The instrument reported in the paper is built from pre-period
  clean-energy research exposure instead, and is weak — the paper reports the IV
  results as inconclusive on those grounds.

---

## Results map

| Paper table | CSV |
|---|---|
| Table 1 (Wright + curvature) | `output/tables/t1_wright_curvature.csv` |
| Figure 2 (rolling elasticities) | `t2_rolling_windows.csv`, `t2_rolling_test.csv` |
| Table 2 (structural models) | `t3_structural.csv` |
| Table 3 (backtests) | `t4_backtest.csv` |
| Solar decomposition | `t5_solar_decomposition.csv` |
| Table 4 (Wright vs Moore) | `t6_horserace_insample.csv`, `t6_horserace_oos.csv` |
| Figure 3 (b = g/m) | `t7_elasticity_windows.csv`, `t7_elasticity_test.csv` |
| Table 5 (Monte Carlo power) | `t8_power.csv` |
| Figure 5b (detection horizon) | `t9_detection_horizon.csv` |
| Figure 6 (AI diffusion) | `t10_ai_diffusion.csv`, `t10_ai_direction.csv` |
| Table 6 (country panel) | `t11_panel_ols.csv`, `t11_panel_iv.csv` |
| AI electricity | `t13_ai_energy.csv` |
| Table 7 (plateau projection) | `t14_plateau_projection.csv` |
| Table 8 (crossover) | `t15_crossover.csv` |
| Table 9 (carbon price) | `t16_carbon_price.csv` |

### Appendices

| Paper item | CSV |
|---|---|
| Table A.1 (AI definitions) | `a1_ai_definitions.csv`, `a1_ai_gap.csv` |
| Table A.2 (sample composition) | `a2_ai_composition.csv` |
| Table A.3 (capacity vs generation) | `a3_alt_experience.csv` |
| Table B.1, Figure B.1 (window length) | `b1_window_length.csv` |
| Table B.2 (curvature with time trend) | `b2_curvature_trend.csv` |
| Table B.3 (sub-sample / Chow) | `b3_subsample.csv` |
| Table B.4 (leave-one-out influence) | `b4_influence.csv` |
| Table B.5, Figure B.2 (spurious regression) | `b5_spurious.csv` |
| Table C.1, Figure C.1 (power under noise) | `c1_power_noise.csv` |
| Table C.2 (plateau threshold) | `c2_plateau_threshold.csv` |
| Table C.3 (deployment decay) | `c3_decay.csv` |
| Table C.4, Figure C.2 (calibration grid) | `c4_solar_calibration.csv` |
| Table D.1, Figure D.1 (national learning rates) | `d1_national_learning.csv` |
| Table D.2, Figure D.2 (batteries) | `d2_battery.csv`, `d2_battery_rolling.csv` |
| Tables E.1–E.3, Figure E.1 (materials vs systems) | `e1_domain_descriptives.csv`, `e2_group_trends.csv`, `e3_event_study.csv`, `e4_composition.csv`, `e5_topics.csv` |
| Table F.1 (country panel) | `t11_panel_ols.csv`, `t11_panel_iv.csv` |

---

## Reproducibility notes

* Random seeds are fixed in `code/config.py` (`SEED = 20260831`).
* The Monte Carlo uses 400 replications per cell for the power analysis and 250
  for the detection horizon; raising these tightens the estimates without
  changing any conclusion.
* Produced with Python 3.11.9, NumPy 1.26.4, pandas 2.2.3, SciPy 1.12.0,
  statsmodels 0.14.4, matplotlib 3.10.5, on Windows 11; MiKTeX for the PDF.
* Figures use the Okabe–Ito colour-vision-deficiency-safe palette, and every
  series carries a second encoding (line style and marker) so the figures
  survive greyscale printing.

---

## Citing

If you use this package, please cite the paper:

```bibtex
@unpublished{rice2026plateau,
  author = {Rice, James},
  title  = {The Invisible Plateau: Experience Curves, Artificial Intelligence,
            and the Terminal Cost of the Green Transition},
  year   = {2026},
  note   = {Working paper},
  url    = {https://github.com/jameskrice7/invisible-plateau}
}
```

GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff).

Please also cite the upstream data providers — IRENA, Our World in Data, Ember,
the Energy Institute, the Global Carbon Project, Epoch AI, the World Bank and
OpenAlex. Details in [LICENSE-PAPER-AND-DATA.md](LICENSE-PAPER-AND-DATA.md).

---

## Licence

Dual-licensed:

* **Code** (`code/`, `run_all.py`) — [MIT](LICENSE)
* **Paper, figures, tables and derived data** (`paper/`, `output/`,
  `data/processed/`) — [CC BY 4.0](LICENSE-PAPER-AND-DATA.md)
* **Raw third-party data** (`data/raw/`) — redistributed unmodified under the
  terms of the original providers; all permit redistribution with attribution.

---

## Contact

James Rice — ricejames0@gmail.com

Corrections, replications and disagreements are welcome; please open an issue.
