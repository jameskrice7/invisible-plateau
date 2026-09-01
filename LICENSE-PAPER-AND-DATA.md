# Licence: paper, figures, tables and data

This repository is dual-licensed. [`LICENSE`](LICENSE) contains the unmodified
MIT text and covers the **software only** — everything in `code/` and
`run_all.py`. This file sets out the scope of that licence and the terms
covering everything else.

| Component | Path | Licence |
|---|---|---|
| Software | `code/`, `run_all.py` | MIT — see [LICENSE](LICENSE) |
| Manuscript | `paper/` | CC BY 4.0 |
| Figures and tables | `output/` | CC BY 4.0 |
| Derived datasets | `data/processed/` | CC BY 4.0 |
| Third-party raw data | `data/raw/` | Terms of the original provider — see below |

## CC BY 4.0

The manuscript, figures, tables and derived datasets are licensed under the
Creative Commons Attribution 4.0 International Licence.

You are free to share and adapt this material for any purpose, including
commercially, provided you give appropriate credit, link to the licence, and
indicate if changes were made.

Full text: <https://creativecommons.org/licenses/by/4.0/legalcode>
Summary: <https://creativecommons.org/licenses/by/4.0/>

Suggested attribution:

> Rice, James (2026). *The Invisible Plateau: Experience Curves, Artificial
> Intelligence, and the Terminal Cost of the Green Transition.*
> Licensed under CC BY 4.0.

## Third-party data redistributed in `data/raw/`

Every raw file is redistributed unmodified, exactly as retrieved, so that the
results can be reproduced byte-for-byte. `data/raw/MANIFEST.csv` records a
SHA-256 hash, row count and retrieval timestamp for each. All sources permit
redistribution with attribution.

| File(s) | Provider | Upstream licence |
|---|---|---|
| `owid_*.csv` | Our World in Data, compiling IRENA, Ember, the Energy Institute Statistical Review, the Global Carbon Project, Nemet (2009), Farmer & Lafond (2016) and Ziegler & Trancik (2021) | CC BY 4.0 |
| `epoch_notable_ai_models.csv` | Epoch AI, *Notable AI Models* | CC BY 4.0 |
| `worldbank_indicators.csv` | World Bank, World Development Indicators | CC BY 4.0 |
| `openalex_*.csv` | OpenAlex (OurResearch) | CC0 1.0 (public domain) |

Underlying data compiled by Our World in Data are subject to the terms of the
original producers. IRENA cost data are reproduced here as redistributed by Our
World in Data; users intending commercial redistribution of the IRENA series
should consult IRENA's own terms.

If you use these data, please cite the original providers as well as this
repository.
