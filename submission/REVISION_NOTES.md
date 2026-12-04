# Revision notes (December 2026)

Target journal: **International Environmental Agreements: Politics, Law and
Economics** (Springer). It was chosen because it is a specialist,
IR-oriented journal that publishes economics and law work on international
environmental cooperation, and it charges no submission fee (open access is
optional, via "Open Choice").

Requirements checked against the journal's submission guidelines on
2026-12-04:
- 8,000 words maximum
- abstract of 150–250 words; 4–6 keywords
- APA-7 author-date references, with DOIs
- double-anonymous review: the manuscript is anonymised and a separate title
  page carries the declarations
- LLM use must be documented in the Methods (or a suitable alternative
  section)
- supplementary figures and tables are numbered separately, as an Online
  Resource
- LaTeX is accepted; the Springer Nature template is recommended but not
  required

## Files to upload
| File | Purpose |
|---|---|
| `paper/main.pdf` / `main.tex` | Anonymised manuscript: ~5,400 words of running text, ~1,200 in tables and captions, 250-word abstract |
| `paper/si.pdf` / `si.tex` | Online Resource 1: all appendices (anonymised) |
| `paper/title_page.pdf` / `title_page.tex` | Title page, acknowledgements, Statements and Declarations. **Not for reviewers.** |
| `paper/references.bib`, `output/figures/*.pdf` | Source files (Springer requires editable sources) |
| `submission/COVER_LETTER.md` | Cover letter to the editors |

Title page complete: ORCID 0000-0001-9961-3461; funding from Leverhulme
Sustainable Transitions, University of Essex; no competing interests; short
AI-assistance statement (also in Section 4 of `main.tex`).

## Flaws found and corrected

1. **Inference ignored severe serial correlation.** The Wright residuals have
   AR(1) coefficients of 0.83–0.95 (Durbin–Watson 0.10–0.31), but every test
   bearing on the plateau assumed iid errors. New module:
   `code/analysis_inference.py`.
   - Under AR(1) errors the nested F-test rejects Wright's law in 17–35% of
     no-floor samples (nominal 5%). Size-adjusted power is now reported:
     a quarter-cost floor is detected 13% of the time for solar and at the
     ~5% chance rate for both wind technologies. The old figures were 16%
     and 2%, and the 2% was below the size of an undersized test.
   - The identified set under exact AR(1) likelihood widens from 13% to 51%
     of 2024 cost for solar. For both wind technologies it reaches the edge
     of the admissible range.
   - The rising rolling elasticities were "tested" with naive t-statistics up
     to 33.7 on overlapping windows. A parametric bootstrap under a
     constant-elasticity AR(1) null gives p = 0.012 (onshore), 0.011
     (offshore) and 0.051 (solar).
   - The Chow test is now confirmed with a HAC Wald test.
2. **"The entire acceleration is deployment deceleration" was overstated.**
   Decomposing ln b = ln g − ln m:
   - solar: 100% from falling deployment growth;
   - onshore wind: 59%;
   - offshore wind: 4% (the rise there is the onset of cost declines).
3. **AI counts double-counted co-authored papers.** The country-attributed
   OpenAlex extract counts a work once per author country. On de-duplicated
   topic-level counts the clean–fossil gap has largely closed since 2012:
   - mean log ratio +0.06 over 2012–24;
   - trend t = 3.8;
   - direction index 0.98 in 2024;
   - the residual aggregate gap is compositional: materials −2.07 log-odds
     vs fossil, systems +0.34.

   The old claims ("24 of 29 years", "no tendency to close") are retained
   only as a labelled robustness check. `analysis_ai_topics.py` was not in
   `run_all.py`; it is now.
4. **Unit error.** "Mean log ratio −0.380 … 32 log points" confused per cent
   with log points (−0.38 is 38 log points, i.e. 32%).
5. **Fossil benchmark mislabelled.** The "global average cost of new fossil
   generation (11.8c)" was the midpoint of an unverified range. It is
   replaced by IRENA's published 2023 weighted average of USD 0.100/kWh
   (RPGC 2023, p. 20). The 4.5c benchmark is now labelled a stylised
   cheap-gas stress test.
6. **Carbon-price table used coal intensity against a gas benchmark.** Fixed:
   gas intensity against cheap gas.
7. **Inconsistencies in the text.**
   - The abstract said deployment growth decelerated "in every technology",
     but it is not significant for solar modules.
   - The intro gave a bioenergy VIF of 86; the table gives 85.
   - "Elasticities are close: 0.394 against 0.322" overstated the agreement.
   - The README said the topic-year data were not shipped; they were.
   - The LaTeX header said "biber" but the build uses bibtex.
8. **Structural two-component fit.** The fast component's weight goes to
   zero, so b1 is not identified (Davies problem) and is optimiser- and
   platform-dependent (1.39 vs 0.78 for offshore across runs). It is now
   reported as not identified.
9. **Onshore wind pre-2000 capacity is back-cast.** A robustness check on the
   observed 2000–2024 data is added: b = 0.38, and the rising elasticity
   persists.
10. **The Monte Carlo was serial and slow.** Cells now run in parallel with
    per-cell seeds; the full pipeline takes about 5 minutes. Simulation
    numbers changed slightly as a result (e.g. solar quarter-cost floor
    power under iid errors, nominal: 0.160 → 0.118).

## New content
- An IR framing section on technology expectations and cooperation: Paris
  ratchet, Global Stocktake, Barrett tipping, distributive conflict
  (Aklin & Mildenberger; Colgan, Green & Hale), experimentalism
  (Sabel & Victor).
- A cost-of-capital sensitivity of the crossover, linking climate finance
  (Article 2.1(c), the NCQG) to the theory as a "stagnant component".
- Fifteen new references, each with a DOI where one exists.

## Submission record
- **Submitted:** 4 December 2026, via Springer Nature SNAPP, as a Research
  article to *International Environmental Agreements: Politics, Law and
  Economics*.
- **Status at submission:** Technical Check.
- **Review model:** double-anonymous.
- **Publishing route:** subscription. The open-access choice is made only on
  acceptance.
- **Preprint:** declined.
- **Files uploaded:**
  - `manuscript_latex.zip`: anonymised LaTeX with figures, compiled by
    Springer (21 pages)
  - `ESM_1.pdf`: Online Resource 1
  - `cover_letter.pdf`
- **Declarations entered in the system:**
  - no competing interests
  - not under consideration elsewhere
  - no third-party material
  - data availability statement (repository link withheld during review)
  - funding: Leverhulme Trust (Leverhulme Sustainable Transitions,
    University of Essex)
