"""
make_manifest.py -- inventory data/raw/ with hashes.

Writes data/raw/MANIFEST.csv recording, for every raw file, its size, row
count, SHA-256 hash and a description of its source. A replicator can use this
to verify byte-level agreement with the files used in the paper, or to detect
that an upstream provider has revised a series since publication.

Also writes data/raw/openalex_topic_reference.csv, the mapping of OpenAlex
topic identifiers to names and to the clean/fossil and materials/systems
groupings. This table is built entirely from config.py and needs no network
access.

Run:  python code/make_manifest.py
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import pandas as pd

import config as C

# Human-readable provenance for each raw file.
SOURCES: dict[str, tuple[str, str]] = {
    "owid_solar_price_capacity.csv": (
        "Our World in Data (Nemet 2009; Farmer & Lafond 2016; IRENA)",
        "Solar PV module price (real USD/W) and cumulative installed capacity "
        "(MW), 1975-2024."),
    "owid_lcoe_by_technology.csv": (
        "IRENA via Our World in Data",
        "Levelised cost of electricity (real USD/kWh) by technology and "
        "country, 1984-2024."),
    "owid_capacity_by_technology.csv": (
        "IRENA via Our World in Data",
        "Global cumulative installed renewable capacity by technology, "
        "2000-2024."),
    "owid_battery_prices.csv": (
        "Ziegler & Trancik (2021); BloombergNEF via Our World in Data",
        "Lithium-ion battery cell price (real USD/kWh), 1991-2024."),
    "owid_solar_capacity_country.csv": (
        "IRENA via Our World in Data",
        "Cumulative installed solar PV capacity (GW) by country, 2000-2024."),
    "owid_wind_capacity_country.csv": (
        "IRENA via Our World in Data",
        "Cumulative installed wind capacity (GW) by country, 2000-2024."),
    "owid_carbon_intensity.csv": (
        "Ember; Energy Institute via Our World in Data",
        "Carbon intensity of electricity generation (gCO2/kWh), 1990-2025."),
    "owid_renewable_share.csv": (
        "Ember; Energy Institute via Our World in Data",
        "Renewables as a share of electricity generation (%)."),
    "owid_energy_data.csv": (
        "Our World in Data energy dataset (github.com/owid/energy-data)",
        "Country-year energy panel, 130 variables."),
    "owid_co2_data.csv": (
        "Global Carbon Project via Our World in Data (github.com/owid/co2-data)",
        "Country-year emissions panel."),
    "epoch_notable_ai_models.csv": (
        "Epoch AI, Notable AI Models database (epoch.ai/data)",
        "Model-level training compute, parameters and publication dates."),
    "worldbank_indicators.csv": (
        "World Bank World Development Indicators API",
        "GDP (PPP), GDP per capita, population, R&D expenditure (% GDP), "
        "energy use per capita, 1996-2024."),
    "openalex_country_year.csv": (
        "OpenAlex REST API (api.openalex.org)",
        "Country-year counts of scholarly works by energy-technology topic set "
        "and AI-method flag, 1996-2024."),
    "openalex_topic_reference.csv": (
        "OpenAlex topic taxonomy (via config.py)",
        "Topic ID to name, clean/fossil class and materials/systems group."),
}


def write_topic_reference() -> None:
    rows = ([{"topic_id": k, "name": v, "class": "clean"}
             for k, v in C.CLEAN_TOPICS.items()]
            + [{"topic_id": k, "name": v, "class": "fossil"}
               for k, v in C.FOSSIL_TOPICS.items()])
    ref = pd.DataFrame(rows)
    ref["group"] = ref.topic_id.map(
        lambda t: "materials" if t in C.MATERIALS_TOPICS
        else "systems" if t in C.SYSTEMS_TOPICS
        else "fossil" if t in C.FOSSIL_TOPICS else "other_clean")
    ref.to_csv(C.RAW / "openalex_topic_reference.csv", index=False)
    print(f"  wrote openalex_topic_reference.csv ({len(ref)} topics)")


def write_manifest() -> pd.DataFrame:
    rows = []
    for path in sorted(C.RAW.glob("*.csv")):
        raw = path.read_bytes()
        try:
            nrows = len(pd.read_csv(path))
        except Exception:
            nrows = -1
        src, desc = SOURCES.get(path.name, ("(unlisted)", ""))
        rows.append({
            "file": path.name, "source": src, "description": desc,
            "n_rows": nrows, "n_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "inventoried_utc": datetime.now(timezone.utc)
                                       .strftime("%Y-%m-%d %H:%M:%S"),
        })
    man = pd.DataFrame(rows)
    man.to_csv(C.RAW / "MANIFEST.csv", index=False)
    return man


def main() -> None:
    print("Inventorying data/raw/")
    write_topic_reference()
    man = write_manifest()
    for _, r in man.iterrows():
        print(f"  {r.file:38s} rows={r.n_rows:>7} "
              f"{r.n_bytes/1e6:>7.2f} MB  {r.sha256[:16]}...")
    print(f"\n{len(man)} files, {man.n_bytes.sum()/1e6:.1f} MB total")
    print("Manifest written to", C.RAW / "MANIFEST.csv")


if __name__ == "__main__":
    main()
