# The Invisible Plateau

### Clean-energy cost expectations, artificial intelligence and the foundations of international climate cooperation

**James Rice** · University of Essex · revised December 2026

Prepared for submission to *International Environmental Agreements: Politics,
Law and Economics*. Accepted for presentation at the Groningen Sustainability
Conference 2027.

[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/main.pdf)
[![Code licence: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Paper & data: CC BY 4.0](https://img.shields.io/badge/paper%20%26%20data-CC%20BY%204.0-lightgrey)](LICENSE-PAPER-AND-DATA.md)

* **Manuscript (anonymised for review):** [`paper/main.pdf`](paper/main.pdf)
* **Online Resource 1 (appendices):** [`paper/si.pdf`](paper/si.pdf)
* **Title page and declarations:** [`paper/title_page.pdf`](paper/title_page.pdf)
* **What changed in this revision, and why:** [`submission/REVISION_NOTES.md`](submission/REVISION_NOTES.md)

This is the complete replication package: every line of code, every raw and
derived dataset, every figure and table, and the manuscript source. All data
come from public sources requiring no licence, key or registration.

---

## Abstract

International climate cooperation rests on expectations about where the cost
of clean energy stops falling: its technological plateau. We ask whether
that plateau can be identified from the data that underpin those
expectations. A technology built from components that learn at different
rates must exhibit a falling learning rate, so a plateau is the generic case.
Yet measured learning rates for solar and wind have risen, because the
experience-curve slope is almost exactly the ratio of the cost trend to the
deployment trend. Monte Carlo experiments with the serial correlation the
data display show that a cost floor at a quarter of terminal cost is detected
no more often than chance for wind. The data cannot reject a floor at the
lowest wind cost yet observed. AI's diffusion into energy research has not
been tilted toward clean technology, and its fastest growth is in materials
science, which changes the timing of the transition but not its end point.
The comparison that matters for cooperation is the clean–fossil crossover. It
has already occurred for most of world electricity demand and is more
sensitive to the cost of capital than to the plateau.

---

## Headline results

| Claim | Number | Source |
|---|---|---|
| Rolling elasticity tracks the ratio of trends g/m | corr. ≥ 0.9987 | `t7_elasticity_test.csv` |
| Residual autocorrelation (solar / onshore / offshore) | 0.90 / 0.95 / 0.83 | `i1_persistence.csv` |
| Rise in rolling elasticity, AR(1)-bootstrap p | 0.051 / 0.012 / 0.011 | `i2_rolling_bootstrap.csv` |
| Size-adjusted power, floor at 25% of terminal cost, AR(1) errors | 0.13 / 0.07 / 0.05 | `i4_power_ar1.csv` |
| Identified set upper bound, iid → AR(1) (% of 2024 cost) | solar 13 → 51; wind ≥ 96 (edge of grid) | `i5_identified_set_ar1.csv` |
| Clean vs fossil AI share, 2024 (de-duplicated) | 6.6% vs 7.6%; log ratio 2012–24 mean +0.06 | `e0_direction_dedup.csv` |
| Materials share of AI-flagged clean work | 11% (2012) → 33% (2024) | `e4_composition.csv` |
| Clean cheaper than IRENA weighted-average new fossil | 43 of 46 countries, 84% of world demand | `t15_crossover.csv` |
| Crossover under a +4pp non-OECD financing premium (1c/kWh integration) | 37 countries, 78% | `t15b_finance.csv` |

---

## Quick start

```bash
pip install -r requirements.txt
python run_all.py            # full pipeline (~5 min on 10 cores; Monte Carlo is parallel)
cd paper && tectonic main.tex && tectonic si.tex && tectonic title_page.tex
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
│   ├── analysis_learning.py         Sec. 5: experience curves
│   ├── analysis_identification.py   Sec. 5: identification + Monte Carlo
│   ├── analysis_ai.py               Sec. 6: AI direction, country panel
│   ├── projection_policy.py         Secs. 5, 7: identified set, crossover, finance
│   ├── analysis_ai_topics.py        AI by topic/domain, de-duplicated counts
│   ├── analysis_robustness.py       Online Resource: robustness, corroboration
│   ├── analysis_inference.py        AR(1)-robust inference, size-adjusted power
│   ├── make_figures.py              the nine main-text figures
│   ├── make_figures_appendix.py     the six appendix figures
│   └── make_manifest.py             hashes data/raw and writes MANIFEST.csv
├── data/
│   ├── raw/                MANIFEST.csv + every file exactly as downloaded
│   └── processed/          constructed panels
├── output/
│   ├── tables/             every estimation result as CSV (t1–t16)
│   └── figures/            fig1–fig9 in PDF and PNG
├── paper/
│   ├── main.tex / main.pdf          anonymised manuscript
│   ├── si.tex / si.pdf              Online Resource 1
│   ├── title_page.tex / .pdf        title page and declarations
│   └── references.bib
└── submission/
    ├── REVISION_NOTES.md            flaws found and corrected; journal requirements
    └── COVER_LETTER.md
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

The topic-year extract (`openalex_topic_year.csv`) counts each work once and
is the basis for the AI results in the paper. The country-year extract counts
a work once per author country, so summing it over countries double-counts
co-authored work; it is used only for robustness and for the country panel.
The `cs_all` series in the country extract used an incorrect field-filter
syntax and returned empty. The shift-share instrument is therefore built from
pre-period clean-energy research exposure, and it is weak; the panel is
reported as inconclusive.

---

## Results map

| Manuscript item | CSV (`output/tables/`) |
|---|---|
| Table 1 (experience curves, identification) | `t1_wright_curvature.csv`, `t2_rolling_*.csv`, `i1_persistence.csv`, `i2_rolling_bootstrap.csv`, `i3_gm_decomposition.csv`, `t6_horserace_*.csv`, `t7_*.csv` |
| Table 2, Fig. 2 (power) | `i4_power_ar1.csv`, `t9_detection_horizon.csv` |
| Fig. 3 (identified set) | `../data/processed/floor_identified_sets*.csv`, `i5_identified_set_ar1.csv` |
| Table 3, Figs. 4–5 (AI) | `e0_direction_dedup.csv`, `e0_topic_gap.csv`, `e1_domain_descriptives.csv`, `e2_group_trends.csv`, `e3_event_study.csv`, `e4_composition.csv` |
| Table 4, Fig. 6 (crossover, finance) | `t15_crossover.csv`, `t15b_finance.csv`, `t16_carbon_price.csv` |
| Online Resource 1 | `a*`, `b*`, `c*`, `d*`, `t3`, `t4`, `t8`, `t11`, `t13`, `t14`, `i6` |

---

## Reproducibility notes

* Random seeds are fixed in `code/config.py` (`SEED = 20260831`).
* The Monte Carlo uses 400 replications per cell for the power analyses and
  250 for the detection horizon, with a separate seed per cell; raising these tightens the estimates without
  changing any conclusion.
* Originally produced with Python 3.11.9 on Windows 11; the December 2026
  revision was re-run with Python 3.12.4, NumPy 1.26.4, pandas 2.2.3, SciPy
  1.12.0, statsmodels 0.14.2, matplotlib 3.8.4 on macOS, with tectonic for the
  PDFs. All deterministic tables reproduce to floating-point precision across
  the two platforms. The fast-component elasticity of the two-component
  model is not identified and so varies across platforms (see Online
  Resource 1).
* Figures use the Okabe–Ito colour-vision-deficiency-safe palette, and every
  series carries a second encoding (line style and marker) so the figures
  survive greyscale printing.

---

## Citing

If you use this package, please cite the paper:

```bibtex
@unpublished{rice2026plateau,
  author = {Rice, James},
  title  = {The Invisible Plateau: Clean-Energy Cost Expectations, Artificial
            Intelligence and the Foundations of International Climate
            Cooperation},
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
