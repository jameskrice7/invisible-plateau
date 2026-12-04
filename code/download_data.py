"""
download_data.py -- fetch every raw dataset used in the paper.

All sources are public and require no API key or registration:

  1. Our World in Data (OWID) grapher CSV endpoints  -- energy costs, capacity,
     generation, emissions.  Underlying sources: IRENA, Ember, the Energy
     Institute Statistical Review, Nemet (2009), Farmer & Lafond (2016),
     Ziegler & Trancik (2021), the Global Carbon Project.
  2. OpenAlex REST API -- bibliometric counts used to build the AI-intensity
     measures.  No key required; an email address routes to the polite pool.
  3. Epoch AI -- training compute of notable machine-learning models.
  4. World Bank World Development Indicators API -- GDP, population, R&D.

Every file lands in data/raw/ and a manifest with SHA-256 hashes and row counts
is written to data/raw/MANIFEST.csv so a replicator can verify byte-level
agreement (or detect that an upstream source has been revised).

Run:  python code/download_data.py
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

import config as C

SESSION = requests.Session()
SESSION.headers.update(C.HEADERS)

MANIFEST: list[dict] = []


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _record(fname: str, source: str, note: str) -> None:
    path = C.RAW / fname
    raw = path.read_bytes()
    try:
        nrows = len(pd.read_csv(path))
    except Exception:
        nrows = -1
    MANIFEST.append({
        "file": fname,
        "source": source,
        "description": note,
        "n_rows": nrows,
        "n_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    })
    print(f"    saved {fname:46s} rows={nrows:>7} bytes={len(raw):>9,}")


# Set FORCE=True (or pass --force) to re-download files that are already present.
FORCE = "--force" in sys.argv


def _have(fname: str) -> bool:
    """True if the file already exists and we are not forcing a re-download."""
    if (C.RAW / fname).exists() and not FORCE:
        print(f"  -- {fname} already present, skipping (use --force to refresh)")
        _record(fname, "(cached)", "(see earlier manifest entry)")
        return True
    return False


def fetch_csv(url: str, fname: str, source: str, note: str) -> pd.DataFrame | None:
    if _have(fname):
        return pd.read_csv(C.RAW / fname)
    print(f"  -> {fname}")
    r = SESSION.get(url, timeout=C.TIMEOUT)
    r.raise_for_status()
    (C.RAW / fname).write_bytes(r.content)
    _record(fname, source, note)
    return pd.read_csv(io.BytesIO(r.content))


def fetch_owid(slug: str, fname: str, note: str) -> pd.DataFrame:
    return fetch_csv(C.OWID_TEMPLATE.format(slug=slug), fname,
                     f"Our World in Data (grapher slug: {slug})", note)


# ---------------------------------------------------------------------------
# 1. OWID energy technology cost and deployment data
# ---------------------------------------------------------------------------
def download_owid() -> None:
    print("\n[1/4] Our World in Data")

    fetch_owid("solar-pv-prices-vs-cumulative-capacity",
               "owid_solar_price_capacity.csv",
               "Solar PV module price (real USD/W) and cumulative installed "
               "capacity (MW), 1975-2024. Sources: Nemet (2009); Farmer & "
               "Lafond (2016); IRENA.")

    fetch_owid("levelized-cost-of-energy",
               "owid_lcoe_by_technology.csv",
               "Levelised cost of electricity (real USD/kWh) by technology and "
               "country, 1984-2024. Source: IRENA Renewable Power Generation "
               "Costs.")

    fetch_owid("installed-global-renewable-energy-capacity-by-technology",
               "owid_capacity_by_technology.csv",
               "Global cumulative installed renewable capacity (MW) by "
               "technology, 2000-2024. Source: IRENA.")

    fetch_owid("price-of-lithium-ion-battery-cells",
               "owid_battery_prices.csv",
               "Lithium-ion battery cell price (real USD/kWh), 1991-2024. "
               "Sources: Ziegler & Trancik (2021); BloombergNEF.")

    fetch_owid("solar-pv-cumulative-capacity",
               "owid_solar_capacity_country.csv",
               "Cumulative installed solar PV capacity (GW) by country, "
               "2000-2024. Source: IRENA.")

    fetch_owid("cumulative-installed-wind-energy-capacity-gigawatts",
               "owid_wind_capacity_country.csv",
               "Cumulative installed wind capacity (GW) by country, 2000-2024. "
               "Source: IRENA.")

    fetch_owid("carbon-intensity-electricity",
               "owid_carbon_intensity.csv",
               "Carbon intensity of electricity generation (gCO2/kWh) by "
               "country, 1990-2025. Source: Ember; Energy Institute.")

    fetch_owid("share-electricity-renewables",
               "owid_renewable_share.csv",
               "Renewables as a share of electricity generation (%), by "
               "country. Sources: Ember; Energy Institute.")

    fetch_csv("https://raw.githubusercontent.com/owid/energy-data/master/"
              "owid-energy-data.csv",
              "owid_energy_data.csv",
              "Our World in Data energy dataset (GitHub: owid/energy-data)",
              "Country-year energy panel, 130 variables: generation and "
              "consumption by source, electricity demand, energy intensity, "
              "GDP, population.")

    fetch_csv("https://raw.githubusercontent.com/owid/co2-data/master/"
              "owid-co2-data.csv",
              "owid_co2_data.csv",
              "Our World in Data CO2 dataset (GitHub: owid/co2-data)",
              "Country-year emissions panel: territorial and consumption CO2, "
              "GHG, GDP, population. Source: Global Carbon Project.")


# ---------------------------------------------------------------------------
# 2. Epoch AI -- machine-learning training compute
# ---------------------------------------------------------------------------
def download_epoch() -> None:
    print("\n[2/4] Epoch AI")
    fetch_csv("https://epoch.ai/data/notable_ai_models.csv",
              "epoch_notable_ai_models.csv",
              "Epoch AI, Notable AI Models database (epoch.ai/data)",
              "Model-level record of notable ML systems: publication date, "
              "training compute (FLOP), parameters, dataset size, domain. "
              "Used to build the global AI compute frontier.")


# ---------------------------------------------------------------------------
# 3. World Bank WDI
# ---------------------------------------------------------------------------
WB_INDICATORS = {
    "NY.GDP.MKTP.PP.KD": "GDP, PPP (constant 2021 international $)",
    "SP.POP.TOTL":       "Population, total",
    "GB.XPD.RSDV.GD.ZS": "Research and development expenditure (% of GDP)",
    "NY.GDP.PCAP.PP.KD": "GDP per capita, PPP (constant 2021 international $)",
    "EG.USE.PCAP.KG.OE": "Energy use per capita (kg of oil equivalent)",
}


def download_worldbank() -> None:
    print("\n[3/4] World Bank WDI")
    if _have("worldbank_indicators.csv"):
        return
    frames = []
    for code, label in WB_INDICATORS.items():
        print(f"  -> {code} ({label})")
        page, out = 1, []
        while True:
            r = SESSION.get(
                f"https://api.worldbank.org/v2/country/all/indicator/{code}",
                params={"format": "json", "per_page": 20000, "page": page,
                        "date": f"{C.YEAR_MIN}:{C.YEAR_MAX}"},
                timeout=C.TIMEOUT)
            r.raise_for_status()
            payload = r.json()
            if len(payload) < 2 or payload[1] is None:
                break
            out.extend(payload[1])
            if page >= payload[0]["pages"]:
                break
            page += 1
            time.sleep(0.2)
        df = pd.DataFrame([{
            "iso3": d["countryiso3code"],
            "country": d["country"]["value"],
            "year": int(d["date"]),
            "indicator": code,
            "value": d["value"],
        } for d in out])
        frames.append(df)
        print(f"     {len(df):,} observations")

    allwb = pd.concat(frames, ignore_index=True)
    allwb.to_csv(C.RAW / "worldbank_indicators.csv", index=False)
    _record("worldbank_indicators.csv", "World Bank World Development Indicators API",
            "GDP (PPP), GDP per capita, population, R&D expenditure (%GDP), "
            "energy use per capita; " + ", ".join(WB_INDICATORS) +
            f"; {C.YEAR_MIN}-{C.YEAR_MAX}.")


# ---------------------------------------------------------------------------
# 4. OpenAlex -- AI intensity of energy research
# ---------------------------------------------------------------------------
OA = "https://api.openalex.org/works"


def _oa_get(params: dict) -> dict:
    """One OpenAlex call with retry on transient failure."""
    p = dict(params)
    p["mailto"] = C.CONTACT_EMAIL
    for attempt in range(5):
        try:
            r = SESSION.get(OA, params=p, timeout=C.TIMEOUT)
            if r.status_code == 200:
                time.sleep(C.OPENALEX_SLEEP)
                return r.json()
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
        except requests.RequestException:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"OpenAlex request failed after retries: {params}")


def _counts_by_country(filt: str) -> dict[str, int]:
    """Return {ISO2: works count} for a filter, via group_by."""
    j = _oa_get({"filter": filt, "group_by": "authorships.countries",
                 "per_page": 200})
    return {g["key"].rstrip("/").split("/")[-1].upper(): g["count"]
            for g in j.get("group_by", []) if g["key"] != "unknown"}


def _counts_by_year(filt: str) -> dict[int, int]:
    """Return {year: works count} for a filter, via group_by.

    Grouping server-side keeps the whole technology/topic extract to a few dozen
    requests rather than several hundred, which matters because OpenAlex
    throttles bursts of single-record queries.
    """
    j = _oa_get({"filter": filt, "group_by": "publication_year", "per_page": 200})
    return {int(g["key"]): g["count"] for g in j.get("group_by", [])
            if str(g["key"]).isdigit()}


def download_openalex() -> None:
    print("\n[4/4] OpenAlex")
    clean = "|".join(C.CLEAN_TOPICS)
    fossil = "|".join(C.FOSSIL_TOPICS)
    clean_nomech = "|".join(k for k in C.CLEAN_TOPICS
                            if k not in C.MECHANICAL_AI_TOPICS)

    years = list(range(C.YEAR_MIN, C.YEAR_MAX + 1))

    # ---- (a) country x year panel -----------------------------------------
    print("  (a) country x year counts")
    if _have("openalex_country_year.csv"):
        rows = None
    else:
        rows = []
    specs = {
        "clean_all":        lambda y: f"publication_year:{y},primary_topic.id:{clean}",
        "clean_ai":         lambda y: f"publication_year:{y},primary_topic.id:{clean},title_and_abstract.search:{C.AI_QUERY}",
        "clean_ai_narrow":  lambda y: f"publication_year:{y},primary_topic.id:{clean},title_and_abstract.search:{C.AI_QUERY_NARROW}",
        "clean_nomech_all": lambda y: f"publication_year:{y},primary_topic.id:{clean_nomech}",
        "clean_nomech_ai":  lambda y: f"publication_year:{y},primary_topic.id:{clean_nomech},title_and_abstract.search:{C.AI_QUERY}",
        "fossil_all":       lambda y: f"publication_year:{y},primary_topic.id:{fossil}",
        "fossil_ai":        lambda y: f"publication_year:{y},primary_topic.id:{fossil},title_and_abstract.search:{C.AI_QUERY}",
        "cs_all":           lambda y: f"publication_year:{y},primary_topic.field.id:fields/{C.CS_FIELD_ID}",
        "all_works":        lambda y: f"publication_year:{y}",
    }
    if rows is not None:
        for name, fn in specs.items():
            print(f"      {name:18s}", end="", flush=True)
            for y in years:
                for iso2, n in _counts_by_country(fn(y)).items():
                    rows.append({"iso2": iso2, "year": y, "series": name, "n": n})
                print(".", end="", flush=True)
            print()
        panel = (pd.DataFrame(rows)
                 .pivot_table(index=["iso2", "year"], columns="series",
                              values="n", aggfunc="sum")
                 .reset_index())
        panel.columns.name = None
        panel.to_csv(C.RAW / "openalex_country_year.csv", index=False)
        _record("openalex_country_year.csv", "OpenAlex REST API (api.openalex.org)",
                "Country-year counts of scholarly works by energy-technology topic "
                "set and AI-method flag. Series: " + ", ".join(specs) + ".")

    # ---- (b) global totals by technology ----------------------------------
    print("  (b) global technology x year counts")
    yr_range = set(years)
    rows = []
    for tech, tids in C.TECH_TOPICS.items():
        base = f"primary_topic.id:{'|'.join(tids)}"
        n_all = _counts_by_year(base)
        n_ai = _counts_by_year(base + f",title_and_abstract.search:{C.AI_QUERY}")
        n_nar = _counts_by_year(base + f",title_and_abstract.search:{C.AI_QUERY_NARROW}")
        for y in sorted(yr_range):
            rows.append({"technology": tech, "year": y,
                         "n_all": n_all.get(y, 0), "n_ai": n_ai.get(y, 0),
                         "n_ai_narrow": n_nar.get(y, 0)})
        print(f"      {tech:16s} ok")
    pd.DataFrame(rows).to_csv(C.RAW / "openalex_technology_year.csv", index=False)
    _record("openalex_technology_year.csv", "OpenAlex REST API (api.openalex.org)",
            "Global counts of scholarly works by energy technology and year, "
            "total and AI-flagged. Used to build technology-specific AI "
            "research intensity A_{i,t}.")

    # ---- (c) topic x year counts (materials vs systems contrast) -----------
    print("  (c) topic x year counts")
    all_topics = {**C.CLEAN_TOPICS, **C.FOSSIL_TOPICS}
    rows = []
    for tid, tname in all_topics.items():
        base = f"primary_topic.id:{tid}"
        n_all = _counts_by_year(base)
        n_ai = _counts_by_year(base + f",title_and_abstract.search:{C.AI_QUERY}")
        if tid in C.MATERIALS_TOPICS:
            grp = "materials"
        elif tid in C.SYSTEMS_TOPICS:
            grp = "systems"
        elif tid in C.FOSSIL_TOPICS:
            grp = "fossil"
        else:
            grp = "other_clean"
        for y in sorted(yr_range):
            rows.append({"topic_id": tid, "topic_name": tname, "group": grp,
                         "year": y, "n_all": n_all.get(y, 0), "n_ai": n_ai.get(y, 0)})
        print(f"      {tid} {tname[:44]:46s} [{grp}]")
    pd.DataFrame(rows).to_csv(C.RAW / "openalex_topic_year.csv", index=False)
    _record("openalex_topic_year.csv", "OpenAlex REST API (api.openalex.org)",
            "Topic-year counts of scholarly works, total and AI-flagged, for "
            "each clean and fossil energy topic. Underlies the materials vs "
            "systems decomposition of AI diffusion (Section 5).")

    # ---- (d) topic reference table ----------------------------------------
    ref = ([{"topic_id": k, "name": v, "class": "clean"} for k, v in C.CLEAN_TOPICS.items()]
           + [{"topic_id": k, "name": v, "class": "fossil"} for k, v in C.FOSSIL_TOPICS.items()])
    ref = pd.DataFrame(ref)
    ref["group"] = ref.topic_id.map(
        lambda t: "materials" if t in C.MATERIALS_TOPICS
        else "systems" if t in C.SYSTEMS_TOPICS
        else "fossil" if t in C.FOSSIL_TOPICS else "other_clean")
    ref.to_csv(C.RAW / "openalex_topic_reference.csv", index=False)
    _record("openalex_topic_reference.csv", "OpenAlex topic taxonomy",
            "Mapping of OpenAlex topic IDs to names, clean/fossil class and "
            "materials/systems group.")


# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    print("=" * 74)
    print("Downloading raw data for: The Terminal Cost of Clean Energy")
    print("=" * 74)

    download_owid()
    download_epoch()
    download_worldbank()
    download_openalex()

    man = pd.DataFrame(MANIFEST)
    man.to_csv(C.RAW / "MANIFEST.csv", index=False)
    print("\n" + "=" * 74)
    print(f"{len(man)} raw files written to {C.RAW}")
    print(f"total size: {man.n_bytes.sum()/1e6:.1f} MB")
    print(f"elapsed: {time.time()-t0:.0f}s")
    print("Manifest with SHA-256 hashes: data/raw/MANIFEST.csv")


if __name__ == "__main__":
    sys.exit(main())
