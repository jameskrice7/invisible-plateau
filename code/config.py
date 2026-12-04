"""
config.py -- shared configuration for the replication package.

Paper: "The Invisible Plateau: Clean-Energy Cost Expectations, Artificial
        Intelligence and the Foundations of International Climate Cooperation"

All paths are resolved relative to the package root so the folder can be moved
or copied to any machine without editing code.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
FIG = ROOT / "output" / "figures"
TAB = ROOT / "output" / "tables"

for _p in (RAW, PROC, FIG, TAB):
    _p.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Network / API settings
# ----------------------------------------------------------------------------
# OpenAlex asks for a contact address to route requests to the faster "polite
# pool". Replace with your own address when re-running.
CONTACT_EMAIL = "ricejames0@gmail.com"
USER_AGENT = f"AI-Green-Transition-Replication (mailto:{CONTACT_EMAIL})"
HEADERS = {"User-Agent": USER_AGENT}
TIMEOUT = 120
OPENALEX_SLEEP = 0.15          # seconds between OpenAlex calls (polite pool)

OWID_TEMPLATE = ("https://ourworldindata.org/grapher/{slug}.csv"
                 "?csvType=full&useColumnShortNames=true")

# ----------------------------------------------------------------------------
# Sample definition
# ----------------------------------------------------------------------------
YEAR_MIN = 1996          # OpenAlex country coverage is thin before this
YEAR_MAX = 2024          # last complete year in IRENA / OWID cost data
PRE_PERIOD = (1996, 2005)   # baseline window for the shift-share instrument
AI_ERA_START = 2012      # AlexNet; start of the deep-learning era

# ----------------------------------------------------------------------------
# OpenAlex topic taxonomy
# ----------------------------------------------------------------------------
# Topic IDs are stable OpenAlex identifiers (https://api.openalex.org/topics/Txxxxx).
# CLEAN = low-carbon energy supply, storage and integration technologies.
CLEAN_TOPICS = {
    # --- solar --------------------------------------------------------------
    "T10247": "Perovskite Materials and Applications",
    "T10624": "Silicon and Solar Cell Technologies",
    "T10468": "Photovoltaic System Optimization Techniques",
    "T10905": "Solar Thermal and Photovoltaic Systems",
    "T11276": "Solar Radiation and Photovoltaics",
    # --- wind ---------------------------------------------------------------
    "T10680": "Wind Energy Research and Development",
    "T10740": "Wind Turbine Control Systems",
    # --- storage ------------------------------------------------------------
    "T10018": "Advancements in Battery Materials",
    "T10281": "Advanced Battery Materials and Technologies",
    "T10663": "Advanced Battery Technologies Research",
    "T11690": "Advanced battery technologies research",
    # --- hydrogen / electrochemical conversion -------------------------------
    "T10030": "Electrocatalysts for Energy Conversion",
    # --- grid integration and system operation -------------------------------
    "T10223": "Microgrid Control and Optimization",
    "T10603": "Smart Grid Energy Management",
    "T11185": "Integrated Energy Systems Optimization",
    "T10454": "Optimal Power Flow Distribution",
    "T14444": "Power Systems and Renewable Energy",
    "T11007": "Hybrid Renewable Energy Systems",
    "T14481": "Renewable Energy and Sustainability",
    # --- other low-carbon ----------------------------------------------------
    "T11225": "Geothermal Energy Systems and Applications",
    "T10768": "Electric Vehicles and Infrastructure",
}

# T11276 sits in OpenAlex's "Artificial Intelligence" subfield, so an AI-flagged
# share computed over it is mechanically high. Robustness runs drop it.
MECHANICAL_AI_TOPICS = ["T11276"]

# FOSSIL = hydrocarbon extraction, processing and combustion technologies.
FOSSIL_TOPICS = {
    "T10892": "Drilling and Well Engineering",
    "T10491": "Enhanced Oil Recovery Techniques",
    "T10635": "Hydraulic Fracturing and Reservoir Analysis",
    "T10117": "Advanced Combustion Engine Technologies",
    "T13094": "Mining and Gasification Technologies",
}

# ----------------------------------------------------------------------------
# The materials / systems split (Section 5)
# ----------------------------------------------------------------------------
# The paper's central empirical claim is that AI diffuses into energy research
# unevenly: it is concentrated in the *system-integration and operations*
# domains that map onto the slow-learning ("stagnant") cost components -- siting,
# forecasting, control, dispatch, grid integration, O&M -- rather than into the
# *materials* domains that map onto the fast-learning component (the module or
# cell itself).
#
# Level differences between these two groups partly reflect disciplinary
# composition (control engineering is computational; electrochemistry is not),
# so all headline specifications include topic fixed effects and identify from
# WITHIN-topic changes over time, benchmarked against the fossil control group.
MATERIALS_TOPICS = [
    "T10247",  # Perovskite Materials and Applications
    "T10624",  # Silicon and Solar Cell Technologies
    "T10018",  # Advancements in Battery Materials
    "T10281",  # Advanced Battery Materials and Technologies
    "T10663",  # Advanced Battery Technologies Research
    "T11690",  # Advanced battery technologies research
    "T10030",  # Electrocatalysts for Energy Conversion
]

SYSTEMS_TOPICS = [
    "T10468",  # Photovoltaic System Optimization Techniques
    "T11276",  # Solar Radiation and Photovoltaics (resource forecasting)
    "T10740",  # Wind Turbine Control Systems
    "T10223",  # Microgrid Control and Optimization
    "T10603",  # Smart Grid Energy Management
    "T11185",  # Integrated Energy Systems Optimization
    "T10454",  # Optimal Power Flow Distribution
    "T14444",  # Power Systems and Renewable Energy
    "T11007",  # Hybrid Renewable Energy Systems
]

# Topics that belong to neither group (kept in CLEAN aggregates, excluded from
# the materials/systems contrast): T10680, T10905, T11225, T10768, T14481.

# Query used to flag a work as applying AI/ML methods. OpenAlex supports
# boolean OR inside title_and_abstract.search.
AI_QUERY = ('("machine learning" OR "deep learning" OR "neural network" OR '
            '"artificial intelligence" OR "reinforcement learning" OR '
            '"random forest" OR "support vector machine" OR '
            '"convolutional neural" OR "gradient boosting")')

# Narrower query for a robustness check: modern (post-2012) deep-learning methods
AI_QUERY_NARROW = ('("deep learning" OR "reinforcement learning" OR '
                   '"convolutional neural" OR "transformer model" OR '
                   '"graph neural network")')

# Computer-science field ID, used to build the pre-period exposure shares that
# form the shift-share instrument.
CS_FIELD_ID = "1700"   # OpenAlex field: Computer Science

# ----------------------------------------------------------------------------
# Technologies analysed in the experience-curve section
# ----------------------------------------------------------------------------
# Maps an internal technology key to (LCOE column in the OWID file,
# capacity entity in the IRENA capacity file, display label).
TECHNOLOGIES = {
    "solar_pv":      ("solar_photovoltaic",        "Solar photovoltaic",       "Solar PV (utility)"),
    "onshore_wind":  ("onshore_wind",              "Onshore wind",             "Onshore wind"),
    "offshore_wind": ("offshore_wind",             "Offshore wind",            "Offshore wind"),
    "csp":           ("concentrated_solar_power",  "Concentrated solar power", "CSP"),
    "geothermal":    ("geothermal",                "Geothermal",               "Geothermal"),
    "bioenergy":     ("bioenergy",                 "Bioenergy (total)",        "Bioenergy"),
}

# Technology -> subset of CLEAN_TOPICS used to build a technology-specific AI
# intensity series.
TECH_TOPICS = {
    "solar_pv":      ["T10247", "T10624", "T10468", "T10905", "T11276"],
    "onshore_wind":  ["T10680", "T10740"],
    "offshore_wind": ["T10680", "T10740"],
    "csp":           ["T10905"],
    "geothermal":    ["T11225"],
    "bioenergy":     ["T14481", "T11007"],
    "battery":       ["T10018", "T10281", "T10663", "T11690"],
    "solar_module":  ["T10247", "T10624", "T10468", "T10905", "T11276"],
}

# ----------------------------------------------------------------------------
# Calibration constants used in the projection / policy section
# ----------------------------------------------------------------------------
DISCOUNT_RATE = 0.03           # social discount rate, Section 6
PLATEAU_THRESHOLD = 0.01       # plateau = annual cost decline falls below 1%/yr
GT_PER_TWH_COAL = 0.00082      # GtCO2 per TWh displaced coal (820 gCO2/kWh)
GT_PER_TWH_GAS = 0.00049       # GtCO2 per TWh displaced gas  (490 gCO2/kWh)
N_BOOTSTRAP = 2000             # bootstrap replications for cost-floor CIs
SEED = 20260831

# Data-centre / AI electricity demand (IEA, Energy and AI, 2025)
DC_TWH_2024 = 415.0            # global data-centre electricity demand, TWh, 2024
DC_TWH_2030 = 945.0            # IEA Base Case projection for 2030, TWh
