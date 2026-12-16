"""Representative Australian SA2 health geography dataset and SQLite loader.

Provides a deterministic, realistic dataset of 60 real Australian Statistical
Area Level 2 (SA2) regions spanning all eight states and territories and all
five ABS Remoteness Area categories, together with indicator metadata and a
lightweight SQLite database initialiser for offline analytics and testing.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

STATE_NAMES: dict[str, str] = {
    "NSW": "New South Wales",
    "VIC": "Victoria",
    "QLD": "Queensland",
    "WA": "Western Australia",
    "SA": "South Australia",
    "TAS": "Tasmania",
    "NT": "Northern Territory",
    "ACT": "Australian Capital Territory",
}

REMOTENESS_CATEGORIES: tuple[str, ...] = (
    "Major Cities",
    "Inner Regional",
    "Outer Regional",
    "Remote",
    "Very Remote",
)

SMALL_CELL_THRESHOLD: int = 100

SENSITIVE_CLINICAL_FIELDS: tuple[str, ...] = (
    "diabetes_prevalence",
    "mental_health_rate",
    "cardiovascular_rate",
    "gp_visits_per_capita",
    "bulk_billing_rate",
    "avoidable_hospitalisations_per_100k",
    "life_expectancy",
)

TABLE_SCHEMAS: dict[str, list[tuple[str, str]]] = {
    "master_health_record": [
        ("sa2_code", "TEXT PRIMARY KEY"),
        ("sa2_name", "TEXT NOT NULL"),
        ("state_code", "TEXT NOT NULL"),
        ("state_name", "TEXT NOT NULL"),
        ("remoteness_category", "TEXT NOT NULL"),
        ("population_total", "INTEGER NOT NULL"),
        ("small_cell_suppressed", "INTEGER NOT NULL DEFAULT 0"),
        ("median_age", "REAL NOT NULL"),
        ("seifa_irsd_score", "INTEGER NOT NULL"),
        ("seifa_irsd_decile", "INTEGER NOT NULL"),
        ("diabetes_prevalence", "REAL"),
        ("mental_health_rate", "REAL"),
        ("cardiovascular_rate", "REAL"),
        ("gp_visits_per_capita", "REAL"),
        ("bulk_billing_rate", "REAL"),
        ("avoidable_hospitalisations_per_100k", "REAL"),
        ("heat_stress_days", "INTEGER NOT NULL"),
        ("life_expectancy", "REAL"),
        ("data_quality_score", "REAL NOT NULL"),
        ("latitude", "REAL NOT NULL"),
        ("longitude", "REAL NOT NULL"),
        ("summary_notes", "TEXT NOT NULL"),
    ],
    "indicator_metadata": [
        ("indicator_name", "TEXT PRIMARY KEY"),
        ("display_name", "TEXT NOT NULL"),
        ("unit", "TEXT NOT NULL"),
        ("source_agency", "TEXT NOT NULL"),
        ("description", "TEXT NOT NULL"),
        ("higher_is_worse", "INTEGER NOT NULL"),
        ("reference_range", "TEXT NOT NULL"),
    ],
}

INDICATOR_METADATA: list[dict[str, Any]] = [
    {
        "indicator_name": "seifa_irsd_score",
        "display_name": "SEIFA Index of Relative Socio-economic Disadvantage",
        "unit": "Index score (mean 1000, SD 100)",
        "source_agency": "Australian Bureau of Statistics (ABS)",
        "description": (
            "Composite socio-economic disadvantage score derived from Census "
            "income, education, employment, and housing variables. Lower scores "
            "indicate greater relative disadvantage."
        ),
        "higher_is_worse": 0,
        "reference_range": "600 - 1150",
    },
    {
        "indicator_name": "seifa_irsd_decile",
        "display_name": "SEIFA IRSD National Decile",
        "unit": "Decile (1 = most disadvantaged, 10 = least disadvantaged)",
        "source_agency": "Australian Bureau of Statistics (ABS)",
        "description": (
            "National decile ranking of the SEIFA IRSD score across all "
            "Australian SA2 regions."
        ),
        "higher_is_worse": 0,
        "reference_range": "1 - 10",
    },
    {
        "indicator_name": "diabetes_prevalence",
        "display_name": "Diabetes Mellitus Prevalence",
        "unit": "Percentage (%)",
        "source_agency": "Australian Institute of Health and Welfare (AIHW)",
        "description": (
            "Age-standardised prevalence of diagnosed Type 1 and Type 2 "
            "diabetes mellitus among residents."
        ),
        "higher_is_worse": 1,
        "reference_range": "2.0 - 18.0%",
    },
    {
        "indicator_name": "mental_health_rate",
        "display_name": "Mental Health Condition Prevalence",
        "unit": "Percentage (%)",
        "source_agency": "Australian Institute of Health and Welfare (AIHW)",
        "description": (
            "Estimated prevalence of long-term mental and behavioural health "
            "conditions including anxiety and mood disorders."
        ),
        "higher_is_worse": 1,
        "reference_range": "8.0 - 24.0%",
    },
    {
        "indicator_name": "cardiovascular_rate",
        "display_name": "Cardiovascular Disease Prevalence",
        "unit": "Percentage (%)",
        "source_agency": "Australian Institute of Health and Welfare (AIHW)",
        "description": (
            "Age-standardised prevalence of ischaemic heart disease, stroke, "
            "and related circulatory conditions."
        ),
        "higher_is_worse": 1,
        "reference_range": "2.5 - 12.0%",
    },
    {
        "indicator_name": "gp_visits_per_capita",
        "display_name": "GP Attendances per Capita",
        "unit": "Visits per person per year",
        "source_agency": "Medicare / Services Australia",
        "description": (
            "Average annual Medicare-subsidised general practitioner "
            "attendances per resident, indicating primary care utilisation."
        ),
        "higher_is_worse": 0,
        "reference_range": "2.5 - 9.0",
    },
    {
        "indicator_name": "bulk_billing_rate",
        "display_name": "GP Bulk-Billing Rate",
        "unit": "Percentage (%)",
        "source_agency": "Medicare / Services Australia",
        "description": (
            "Proportion of non-referred GP attendances bulk-billed with zero "
            "out-of-pocket fee to the patient."
        ),
        "higher_is_worse": 0,
        "reference_range": "45.0 - 98.0%",
    },
    {
        "indicator_name": "avoidable_hospitalisations_per_100k",
        "display_name": "Potentially Preventable Hospitalisations",
        "unit": "Hospitalisations per 100,000 population",
        "source_agency": "Australian Institute of Health and Welfare (AIHW)",
        "description": (
            "Age-standardised rate of hospitalisations for conditions "
            "potentially preventable through timely primary and community care."
        ),
        "higher_is_worse": 1,
        "reference_range": "1400 - 9500",
    },
    {
        "indicator_name": "heat_stress_days",
        "display_name": "Annual Extreme Heat Stress Days",
        "unit": "Days per year (>= 35C maximum)",
        "source_agency": "Bureau of Meteorology (BOM)",
        "description": (
            "Annual count of days with maximum ambient temperature reaching "
            "or exceeding 35 degrees Celsius, linked to cardiovascular and "
            "renal hospitalisation risk."
        ),
        "higher_is_worse": 1,
        "reference_range": "0 - 150",
    },
    {
        "indicator_name": "life_expectancy",
        "display_name": "Life Expectancy at Birth",
        "unit": "Years",
        "source_agency": "Australian Bureau of Statistics (ABS)",
        "description": (
            "Estimated average years of life remaining at birth for residents "
            "in the SA2 region."
        ),
        "higher_is_worse": 0,
        "reference_range": "68.0 - 87.5",
    },
    {
        "indicator_name": "data_quality_score",
        "display_name": "AHGD Composite Data Quality Score",
        "unit": "Proportion (0.0 - 1.0)",
        "source_agency": "AHGD Validation Pipeline",
        "description": (
            "Composite completeness, schema conformance, and temporal "
            "recency score computed during AHGD ETL validation."
        ),
        "higher_is_worse": 0,
        "reference_range": "0.75 - 1.00",
    },
]


def _rec(
    sa2_code: str,
    sa2_name: str,
    state_code: str,
    remoteness_category: str,
    population_total: int,
    median_age: float,
    seifa_irsd_score: int,
    seifa_irsd_decile: int,
    diabetes_prevalence: float,
    mental_health_rate: float,
    cardiovascular_rate: float,
    gp_visits_per_capita: float,
    bulk_billing_rate: float,
    avoidable_hospitalisations_per_100k: float,
    heat_stress_days: int,
    life_expectancy: float,
    data_quality_score: float,
    latitude: float,
    longitude: float,
    summary_notes: str,
) -> dict[str, Any]:
    return {
        "sa2_code": sa2_code,
        "sa2_name": sa2_name,
        "state_code": state_code,
        "state_name": STATE_NAMES[state_code],
        "remoteness_category": remoteness_category,
        "population_total": population_total,
        "small_cell_suppressed": 1 if population_total < SMALL_CELL_THRESHOLD else 0,
        "median_age": median_age,
        "seifa_irsd_score": seifa_irsd_score,
        "seifa_irsd_decile": seifa_irsd_decile,
        "diabetes_prevalence": diabetes_prevalence,
        "mental_health_rate": mental_health_rate,
        "cardiovascular_rate": cardiovascular_rate,
        "gp_visits_per_capita": gp_visits_per_capita,
        "bulk_billing_rate": bulk_billing_rate,
        "avoidable_hospitalisations_per_100k": avoidable_hospitalisations_per_100k,
        "heat_stress_days": heat_stress_days,
        "life_expectancy": life_expectancy,
        "data_quality_score": data_quality_score,
        "latitude": latitude,
        "longitude": longitude,
        "summary_notes": summary_notes,
    }


SAMPLE_SA2_RECORDS: list[dict[str, Any]] = [
    # --- New South Wales (12) ---
    _rec(
        "117031337", "Sydney - Haymarket - The Rocks", "NSW", "Major Cities",
        28450, 31.4, 1052, 8, 3.6, 12.1, 3.4, 6.2, 74.5, 1980.0, 7, 84.8, 0.98,
        -33.8688, 151.2093,
        "Dense metropolitan centre with younger mobile population, strong tertiary hospital proximity, and low preventable hospitalisations.",
    ),
    _rec(
        "121041417", "North Sydney - Lavender Bay", "NSW", "Major Cities",
        13240, 36.2, 1118, 10, 2.7, 10.4, 3.1, 6.6, 56.2, 1620.0, 6, 86.1, 0.99,
        -33.8403, 151.2072,
        "Affluent inner-urban harbour precinct with top-decile SEIFA IRSD, low bulk-billing uptake, and among the highest life expectancies nationally.",
    ),
    _rec(
        "125041589", "Parramatta - Rosehill", "NSW", "Major Cities",
        31820, 32.8, 978, 5, 6.4, 12.8, 4.7, 7.4, 88.6, 2690.0, 18, 83.2, 0.97,
        -33.8150, 151.0011,
        "Fast-growing western Sydney urban centre with high bulk-billing utilisation, elevated diabetes prevalence, and rising summer heat island exposure.",
    ),
    _rec(
        "116021309", "Mount Druitt - Whalan", "NSW", "Major Cities",
        24610, 31.9, 812, 1, 9.8, 16.9, 6.5, 7.9, 94.2, 4120.0, 24, 79.4, 0.96,
        -33.7679, 150.8195,
        "High-disadvantage outer metropolitan SA2 with high primary care bulk-billing yet elevated diabetes and avoidable hospitalisation rates.",
    ),
    _rec(
        "119011358", "Bankstown - North", "NSW", "Major Cities",
        19840, 34.1, 868, 2, 8.9, 13.7, 5.8, 8.1, 95.4, 3480.0, 17, 81.3, 0.97,
        -33.9173, 151.0355,
        "Culturally diverse south-west Sydney community featuring very high GP attendance and bulk-billing alongside elevated metabolic disease burden.",
    ),
    _rec(
        "111031227", "Newcastle - Cooks Hill", "NSW", "Major Cities",
        16420, 35.8, 1024, 7, 4.4, 15.2, 4.6, 6.4, 68.9, 2410.0, 9, 83.4, 0.97,
        -32.9283, 151.7817,
        "Coastal regional metropolitan hub with accessible specialist services and moderate chronic disease prevalence.",
    ),
    _rec(
        "107041145", "Wollongong - East", "NSW", "Major Cities",
        18910, 37.5, 996, 6, 4.9, 14.8, 5.1, 6.7, 76.4, 2590.0, 8, 83.1, 0.96,
        -34.4278, 150.8931,
        "Illawarra coastal urban centre balancing ageing coastal cohorts with strong regional hospital infrastructure.",
    ),
    _rec(
        "103011061", "Bathurst", "NSW", "Inner Regional",
        25120, 38.4, 968, 5, 5.8, 16.4, 5.7, 6.1, 71.2, 2940.0, 14, 81.9, 0.95,
        -33.4193, 149.5775,
        "Central Tablelands regional service centre with moderate socio-economic profile and seasonal respiratory and cardiovascular admissions.",
    ),
    _rec(
        "113031268", "Wagga Wagga - North", "NSW", "Inner Regional",
        15890, 36.9, 982, 5, 5.6, 15.9, 5.4, 5.9, 73.8, 2870.0, 26, 82.1, 0.95,
        -35.1082, 147.3598,
        "Riverina agricultural hub experiencing hot inland summers and moderate primary care wait times.",
    ),
    _rec(
        "105031102", "Dubbo - East", "NSW", "Inner Regional",
        12480, 35.6, 945, 4, 6.9, 16.8, 6.1, 5.6, 78.4, 3620.0, 34, 80.6, 0.94,
        -32.2569, 148.6011,
        "Orana regional referral centre serving wide rural hinterlands with elevated heat stress and preventable hospitalisation rates.",
    ),
    _rec(
        "105011092", "Broken Hill", "NSW", "Outer Regional",
        17580, 44.2, 874, 2, 8.4, 18.6, 7.6, 5.3, 84.1, 4390.0, 46, 78.9, 0.93,
        -31.9539, 141.4539,
        "Historic mining city in Far West NSW with an older population, high cardiovascular and mental health burden, and frequent heat waves.",
    ),
    _rec(
        "105021097", "Bourke - Brewarrina", "NSW", "Very Remote",
        4120, 34.8, 764, 1, 13.4, 19.2, 8.9, 4.1, 92.8, 6480.0, 68, 74.8, 0.88,
        -30.0908, 145.9381,
        "Very remote Darling River communities facing severe heat exposure, thin GP workforce supply, and high preventable hospitalisation rates.",
    ),
    # --- Victoria (11) ---
    _rec(
        "206041122", "Melbourne CBD - West", "VIC", "Major Cities",
        24310, 29.8, 1044, 8, 3.2, 13.4, 2.9, 5.9, 77.2, 1890.0, 10, 85.0, 0.98,
        -37.8136, 144.9631,
        "High-density inner Melbourne precinct with large student and young professional cohort and rapid access to tertiary care.",
    ),
    _rec(
        "206011106", "Carlton", "VIC", "Major Cities",
        21450, 28.9, 1031, 7, 3.4, 14.1, 3.0, 6.1, 76.5, 1960.0, 10, 84.7, 0.98,
        -37.8001, 144.9671,
        "Biomedical and university precinct adjacent to major teaching hospitals with low chronic disease rates.",
    ),
    _rec(
        "208011168", "Bayside - Brighton", "VIC", "Major Cities",
        23690, 45.1, 1134, 10, 2.6, 10.2, 3.5, 6.8, 51.4, 1540.0, 9, 86.4, 0.99,
        -37.9061, 144.9990,
        "High-income bayside suburb with highest-decile SEIFA IRSD, lowest preventable hospitalisation rate in Victoria, and low bulk-billing reliance.",
    ),
    _rec(
        "212041311", "Dandenong", "VIC", "Major Cities",
        29480, 33.7, 824, 1, 9.6, 15.8, 6.2, 7.8, 93.7, 3890.0, 12, 80.1, 0.96,
        -37.9875, 145.2148,
        "Multicultural south-east Melbourne manufacturing hub with high socio-economic disadvantage, high bulk-billing, and elevated diabetes rates.",
    ),
    _rec(
        "213011333", "Sunshine - West", "VIC", "Major Cities",
        21870, 35.2, 862, 2, 8.7, 15.1, 5.9, 7.5, 91.8, 3540.0, 13, 80.8, 0.96,
        -37.7886, 144.8197,
        "Western metropolitan corridor experiencing rapid growth, elevated metabolic disease burden, and strong reliance on bulk-billed GP clinics.",
    ),
    _rec(
        "203021041", "Geelong", "VIC", "Major Cities",
        16940, 39.2, 992, 6, 4.8, 15.6, 5.0, 6.5, 72.1, 2480.0, 11, 83.0, 0.97,
        -38.1499, 144.3617,
        "Major Victorian regional city with strong university hospital services and balanced socio-economic indicators.",
    ),
    _rec(
        "201011002", "Ballarat - Central", "VIC", "Inner Regional",
        18420, 39.8, 976, 5, 5.5, 17.2, 5.6, 6.2, 70.4, 2890.0, 11, 82.0, 0.96,
        -37.5622, 143.8503,
        "Central Highlands regional centre with cooler climate, elevated mental health presentation rates, and established regional health networks.",
    ),
    _rec(
        "202011020", "Bendigo", "VIC", "Inner Regional",
        19360, 40.4, 964, 5, 5.9, 17.6, 5.9, 6.0, 73.1, 3040.0, 19, 81.7, 0.95,
        -36.7570, 144.2794,
        "Loddon Campaspe regional hub with ageing regional catchment and moderate preventable hospitalisation burden.",
    ),
    _rec(
        "216021414", "Shepparton - South", "VIC", "Inner Regional",
        22740, 37.9, 886, 2, 7.8, 16.5, 6.4, 5.8, 82.5, 3760.0, 27, 80.2, 0.94,
        -36.3833, 145.4000,
        "Goulburn Valley agricultural centre with socio-economic disadvantage, seasonal heat exposure, and high chronic disease rates.",
    ),
    _rec(
        "215021397", "Mildura - North", "VIC", "Outer Regional",
        17920, 39.6, 898, 3, 7.6, 16.9, 6.5, 5.4, 80.2, 3910.0, 41, 80.0, 0.94,
        -34.1855, 142.1625,
        "Sunraysia horticultural centre in north-west Victoria facing intense summer heat stress and GP workforce shortages.",
    ),
    _rec(
        "205021081", "Orbost", "VIC", "Outer Regional",
        6340, 50.8, 902, 3, 7.1, 17.4, 7.8, 5.1, 79.6, 3680.0, 8, 80.4, 0.92,
        -37.7052, 148.4567,
        "East Gippsland coastal-forest town with older demographic profile, elevated cardiovascular prevalence, and distance to tertiary hospitals.",
    ),
    # --- Queensland (10) ---
    _rec(
        "305011105", "Brisbane City", "QLD", "Major Cities",
        14280, 30.6, 1058, 8, 3.3, 12.6, 3.1, 6.3, 76.8, 2040.0, 14, 84.6, 0.98,
        -27.4698, 153.0251,
        "Compact state capital core with young working population, high hospital accessibility, and low preventable admissions.",
    ),
    _rec(
        "309071257", "Surfers Paradise", "QLD", "Major Cities",
        27650, 39.4, 1014, 7, 4.5, 14.3, 4.4, 6.6, 75.9, 2320.0, 12, 83.7, 0.97,
        -28.0027, 153.4300,
        "High-rise Gold Coast tourism and residential strip with strong private and public hospital access.",
    ),
    _rec(
        "311031318", "Logan Central", "QLD", "Major Cities",
        18640, 32.4, 804, 1, 10.1, 18.2, 6.8, 7.6, 94.8, 4460.0, 19, 78.8, 0.95,
        -27.6389, 153.1094,
        "High-disadvantage south Brisbane corridor with elevated diabetes, mental health prevalence, and preventable hospitalisations.",
    ),
    _rec(
        "310031285", "Ipswich - Central", "QLD", "Major Cities",
        14920, 35.1, 908, 3, 7.2, 17.5, 5.9, 6.9, 86.2, 3490.0, 23, 80.9, 0.96,
        -27.6146, 152.7608,
        "South-east Queensland growth corridor experiencing rapid residential expansion and elevated summer heat days.",
    ),
    _rec(
        "316061442", "Noosa Heads", "QLD", "Major Cities",
        11840, 48.6, 1072, 9, 3.8, 11.8, 4.9, 6.7, 58.3, 1870.0, 10, 85.2, 0.97,
        -26.3955, 153.0906,
        "Affluent Sunshine Coast community with older active retirees, low preventable admissions, and lower bulk-billing rates.",
    ),
    _rec(
        "317011448", "Toowoomba - Central", "QLD", "Inner Regional",
        16780, 38.7, 962, 5, 5.9, 16.2, 5.7, 6.2, 74.9, 2980.0, 15, 81.8, 0.96,
        -27.5598, 151.9507,
        "Darling Downs inland regional hub serving agricultural districts with strong regional hospital capability.",
    ),
    _rec(
        "306021156", "Cairns City", "QLD", "Outer Regional",
        15340, 37.2, 954, 4, 6.5, 16.4, 5.5, 5.8, 81.3, 3580.0, 32, 81.0, 0.95,
        -16.9186, 145.7781,
        "Tropical Far North Queensland gateway experiencing humid heat stress and serving remote Cape York referral catchments.",
    ),
    _rec(
        "318021482", "Townsville City - North Ward", "QLD", "Outer Regional",
        14190, 36.4, 988, 6, 5.7, 15.7, 5.2, 6.0, 77.6, 3190.0, 36, 81.6, 0.95,
        -19.2590, 146.8169,
        "Northern Queensland defence and tertiary health centre with warm dry-tropics climate.",
    ),
    _rec(
        "315021401", "Mount Isa", "QLD", "Remote",
        18450, 32.1, 916, 3, 8.9, 17.8, 6.7, 4.7, 83.4, 5120.0, 96, 77.6, 0.91,
        -20.7256, 139.4927,
        "Remote north-west Queensland mining city with high extreme-heat exposure, transient workforce, and elevated preventable hospitalisations.",
    ),
    _rec(
        "315011396", "Cape York", "QLD", "Very Remote",
        9860, 30.4, 718, 1, 15.6, 19.4, 9.4, 3.8, 95.6, 7640.0, 74, 73.2, 0.87,
        -13.9500, 143.1800,
        "Very remote Indigenous and pastoral communities in Far North Queensland facing acute primary care access barriers and severe chronic disease burden.",
    ),
    # --- Western Australia (8) ---
    _rec(
        "503021041", "Perth City", "WA", "Major Cities",
        26140, 32.9, 1048, 8, 3.5, 12.4, 3.3, 6.0, 74.1, 2010.0, 29, 84.7, 0.98,
        -31.9505, 115.8605,
        "Western Australian capital core with strong metropolitan hospital access and warm Mediterranean summer heat exposure.",
    ),
    _rec(
        "503011033", "Cottesloe", "WA", "Major Cities",
        8420, 44.3, 1142, 10, 2.4, 9.8, 3.2, 6.5, 49.8, 1490.0, 24, 86.7, 0.99,
        -31.9950, 115.7580,
        "Affluent coastal suburb with Australia's highest-decile SEIFA IRSD, lowest preventable hospitalisation rate in dataset, and high longevity.",
    ),
    _rec(
        "510011268", "Tanami - Remote Outstation", "WA", "Very Remote",
        64, 30.5, 698, 1, 15.4, 19.3, 9.1, 3.3, 96.2, 8310.0, 121, 71.8, 0.85,
        -19.9833, 128.4500,
        "Very remote Kimberley-Tanami desert outstation SA2 with small resident population (<100) requiring ABS/AIHW statistical confidentiality small-cell suppression.",
    ),
    _rec(
        "506021121", "Armadale - Wungong - Brookdale", "WA", "Major Cities",
        21960, 34.6, 858, 2, 8.6, 17.9, 6.3, 7.1, 89.4, 3940.0, 34, 79.8, 0.95,
        -32.1534, 116.0150,
        "Outer south-east Perth corridor with elevated socio-economic disadvantage, mental health burden, and preventable hospitalisations.",
    ),
    _rec(
        "501021011", "Bunbury", "WA", "Inner Regional",
        22890, 39.5, 974, 5, 5.4, 15.6, 5.3, 5.9, 71.8, 2860.0, 18, 82.3, 0.96,
        -33.3271, 115.6414,
        "South West WA regional port city with growing retiree population and regional hospital services.",
    ),
    _rec(
        "509011229", "Albany", "WA", "Outer Regional",
        17460, 43.8, 968, 5, 5.7, 16.1, 5.8, 5.7, 73.2, 2990.0, 6, 82.1, 0.95,
        -35.0269, 117.8837,
        "Great Southern coastal centre with mild maritime climate, older population, and moderate regional primary care access.",
    ),
    _rec(
        "510011262", "Kalgoorlie", "WA", "Remote",
        16820, 33.4, 938, 4, 7.9, 17.2, 6.2, 4.8, 79.5, 4680.0, 58, 78.4, 0.92,
        -30.7490, 121.4660,
        "Goldfields mining hub facing arid heat extremes, FIFO workforce pressures, and elevated preventable hospital admissions.",
    ),
    _rec(
        "510021268", "Halls Creek", "WA", "Very Remote",
        3890, 29.1, 682, 1, 16.8, 20.1, 9.8, 3.5, 96.4, 8420.0, 132, 71.9, 0.86,
        -18.2226, 127.6679,
        "Very remote East Kimberley region experiencing extreme heat stress, acute GP scarcity, and among the highest preventable hospitalisation rates in Australia.",
    ),
    # --- South Australia (7) ---
    _rec(
        "401011001", "Adelaide", "SA", "Major Cities",
        18740, 32.6, 1028, 7, 3.9, 14.2, 3.7, 6.4, 76.2, 2190.0, 22, 84.2, 0.98,
        -34.9285, 138.6007,
        "Adelaide CBD with strong proximity to Royal Adelaide Hospital and high public health data completeness.",
    ),
    _rec(
        "401021006", "Burnside - Wattle Park", "SA", "Major Cities",
        16820, 44.7, 1106, 10, 3.0, 10.9, 3.8, 6.7, 57.6, 1680.0, 20, 85.9, 0.98,
        -34.9389, 138.6552,
        "Affluent eastern Adelaide foothills suburb with low chronic disease rates and high life expectancy.",
    ),
    _rec(
        "402041046", "Elizabeth", "SA", "Major Cities",
        24180, 35.8, 792, 1, 10.4, 19.8, 7.1, 7.7, 94.6, 4680.0, 25, 78.2, 0.95,
        -34.7167, 138.6700,
        "Northern Adelaide metropolitan centre with pronounced socio-economic disadvantage and high chronic disease and mental health burden.",
    ),
    _rec(
        "405011112", "Mount Gambier", "SA", "Inner Regional",
        27340, 40.1, 944, 4, 6.3, 16.7, 5.9, 5.9, 78.4, 3240.0, 12, 81.4, 0.95,
        -37.8284, 140.7804,
        "Limestone Coast regional city with moderate socio-economic profile and established regional hospital services.",
    ),
    _rec(
        "406021141", "Whyalla", "SA", "Outer Regional",
        21460, 41.6, 864, 2, 8.8, 18.4, 7.2, 5.5, 85.9, 4310.0, 33, 79.0, 0.94,
        -33.0257, 137.5198,
        "Upper Spencer Gulf industrial city with older demographic profile, elevated cardiovascular risk, and high preventable admissions.",
    ),
    _rec(
        "406011134", "Port Lincoln", "SA", "Remote",
        15240, 40.8, 948, 4, 6.7, 16.3, 6.0, 5.2, 77.8, 3590.0, 16, 81.1, 0.93,
        -34.7240, 135.8611,
        "Eyre Peninsula coastal fishing and grain hub with remote classification and periodic specialist workforce gaps.",
    ),
    _rec(
        "406021138", "Anangu Pitjantjatjara", "SA", "Very Remote",
        2460, 29.8, 695, 1, 16.2, 19.6, 9.5, 3.6, 97.1, 8190.0, 88, 72.4, 0.86,
        -26.2833, 131.0333,
        "Very remote far north-west South Australia lands with arid heat extremes, high diabetes prevalence, and major specialist travel distances.",
    ),
    # --- Tasmania (4) ---
    _rec(
        "601021008", "Hobart", "TAS", "Inner Regional",
        17920, 38.1, 1022, 7, 4.3, 16.1, 4.5, 6.2, 63.4, 2340.0, 2, 83.4, 0.97,
        -42.8821, 147.3272,
        "Tasmanian state capital with cool temperate climate, negligible heat stress, and lower bulk-billing rates.",
    ),
    _rec(
        "602011044", "Launceston", "TAS", "Inner Regional",
        21340, 40.3, 946, 4, 6.2, 17.8, 5.9, 5.8, 69.2, 3180.0, 3, 81.3, 0.96,
        -41.4332, 147.1441,
        "Northern Tasmania regional centre with older catchment and moderate primary care affordability pressures.",
    ),
    _rec(
        "604011082", "Burnie - Wivenhoe", "TAS", "Outer Regional",
        11840, 42.4, 884, 2, 7.9, 18.9, 6.9, 5.4, 76.5, 3920.0, 1, 79.6, 0.94,
        -41.0510, 145.9037,
        "North-west Tasmanian port town with elevated chronic disease and mental health rates and higher socio-economic disadvantage.",
    ),
    _rec(
        "604031094", "West Coast - Tasmania", "TAS", "Remote",
        4280, 46.7, 846, 2, 8.6, 19.5, 7.8, 4.6, 81.2, 4520.0, 1, 78.5, 0.91,
        -42.0806, 145.5556,
        "Remote western Tasmanian mining and wilderness region with ageing population and long travel times to tertiary hospitals.",
    ),
    # --- Northern Territory (4) ---
    _rec(
        "701021014", "Darwin City", "NT", "Outer Regional",
        11260, 33.8, 1032, 7, 5.4, 14.6, 4.4, 5.7, 74.8, 3120.0, 52, 81.8, 0.96,
        -12.4634, 130.8456,
        "Tropical northern capital with younger mobile workforce, high annual heat exposure, and key tertiary referral hospital.",
    ),
    _rec(
        "702011051", "Alice Springs", "NT", "Remote",
        24890, 34.5, 924, 3, 10.6, 18.4, 7.1, 4.9, 86.7, 5840.0, 94, 76.8, 0.92,
        -23.6980, 133.8807,
        "Central Australian regional hub serving vast remote desert catchments with severe heat waves and elevated preventable admissions.",
    ),
    _rec(
        "702041063", "Katherine", "NT", "Remote",
        10420, 33.1, 892, 3, 11.2, 18.1, 7.4, 4.5, 88.9, 6210.0, 118, 75.9, 0.90,
        -14.4652, 132.2635,
        "Big Rivers regional service town with extreme tropical heat days, high diabetes prevalence, and remote service delivery challenges.",
    ),
    _rec(
        "702011056", "Petermann - Simpson", "NT", "Very Remote",
        84, 31.2, 712, 1, 15.9, 19.1, 9.2, 3.4, 96.8, 8650.0, 112, 72.1, 0.84,
        -25.2406, 131.0369,
        "Very remote Central Australian desert SA2 with small resident population (<100) requiring ABS/AIHW statistical confidentiality small-cell suppression.",
    ),
    # --- Australian Capital Territory (4) ---
    _rec(
        "801051049", "Civic - Braddon", "ACT", "Major Cities",
        16420, 30.4, 1084, 9, 2.9, 12.8, 2.8, 6.1, 52.4, 1740.0, 14, 85.5, 0.99,
        -35.2809, 149.1300,
        "Central Canberra urban precinct with high educational attainment, low bulk-billing availability, and strong health outcomes.",
    ),
    _rec(
        "801011004", "Belconnen", "ACT", "Major Cities",
        19840, 34.7, 1054, 8, 3.9, 13.9, 3.6, 6.2, 58.9, 2020.0, 15, 84.8, 0.98,
        -35.2386, 149.0661,
        "Established north-west Canberra town centre with accessible community health centres and low avoidable hospitalisations.",
    ),
    _rec(
        "801081092", "Tuggeranong - Greenway", "ACT", "Major Cities",
        14760, 36.8, 1038, 8, 4.4, 14.6, 4.0, 6.3, 61.2, 2190.0, 15, 84.3, 0.98,
        -35.4150, 149.0645,
        "Southern Canberra suburban centre with balanced demographic profile and high overall data quality.",
    ),
    _rec(
        "801091112", "Woden - Phillip", "ACT", "Major Cities",
        12980, 37.9, 1076, 9, 3.5, 13.1, 3.5, 6.4, 54.8, 1820.0, 14, 85.4, 0.99,
        -35.3450, 149.0850,
        "Adjacent to Canberra Hospital with top-tier acute care proximity, high SEIFA IRSD, and low chronic disease burden.",
    ),
]


SMALL_CELL_SA2_CODES: frozenset[str] = frozenset(
    str(r["sa2_code"])
    for r in SAMPLE_SA2_RECORDS
    if int(r["population_total"]) < SMALL_CELL_THRESHOLD
)

SMALL_CELL_SA2_NAMES: frozenset[str] = frozenset(
    str(r["sa2_name"]).lower()
    for r in SAMPLE_SA2_RECORDS
    if int(r["population_total"]) < SMALL_CELL_THRESHOLD
)


def get_small_cell_sa2_codes() -> frozenset[str]:
    """Return the set of SA2 codes subject to small-cell privacy suppression."""
    return SMALL_CELL_SA2_CODES


def get_sample_records() -> list[dict[str, Any]]:
    """Return a deep-enough copy of all 60 representative SA2 records."""
    return [dict(row) for row in SAMPLE_SA2_RECORDS]


def get_public_records() -> list[dict[str, Any]]:
    """Return privacy-masked copies of all 60 SA2 records for public/queryable use.

    In accordance with ABS/AIHW statistical confidentiality practice (aligned with
    Australian Privacy Act 1988 principles), any SA2 with ``population_total < 100``
    has all 7 sensitive clinical columns masked to ``None`` and
    ``small_cell_suppressed`` set to ``True``. Every record carries
    ``"synthetic": True`` so individual records lifted from JSON exports remain
    unmistakably marked as synthetic illustrative data rather than official
    ASGS/ABS statistics.
    """
    public_rows: list[dict[str, Any]] = []
    for row in SAMPLE_SA2_RECORDS:
        rec = dict(row)
        is_small = int(rec["population_total"]) < SMALL_CELL_THRESHOLD
        rec["small_cell_suppressed"] = is_small
        rec["synthetic"] = True
        if is_small:
            for col in SENSITIVE_CLINICAL_FIELDS:
                rec[col] = None
        public_rows.append(rec)
    return public_rows


def get_indicator_metadata() -> list[dict[str, Any]]:
    """Return a copy of the indicator metadata catalogue."""
    return [dict(row) for row in INDICATOR_METADATA]


def create_sqlite_db(db_path: str = ":memory:") -> sqlite3.Connection:
    """Create and populate an SQLite database with AHGD V3 sample tables.

    Structural privacy-by-design enforcement: loads ``get_public_records()`` so
    all 7 sensitive clinical columns are stored as ``NULL`` in SQLite whenever
    ``population_total < 100`` (and ``small_cell_suppressed = 1``). No unmasked
    clinical values for small-cell SA2s exist anywhere in the queryable database.

    Tables created:
        - ``master_health_record`` (60 SA2 rows across all 8 states/territories)
        - ``indicator_metadata`` (11 indicator definitions)

    Args:
        db_path: SQLite path or ``":memory:"`` for an in-memory database.

    Returns:
        Open ``sqlite3.Connection`` with ``row_factory = sqlite3.Row``.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS master_health_record")
    cur.execute("DROP TABLE IF EXISTS indicator_metadata")

    mhr_cols = ", ".join(
        f"{name} {dtype}" for name, dtype in TABLE_SCHEMAS["master_health_record"]
    )
    cur.execute(f"CREATE TABLE master_health_record ({mhr_cols})")

    ind_cols = ", ".join(
        f"{name} {dtype}" for name, dtype in TABLE_SCHEMAS["indicator_metadata"]
    )
    cur.execute(f"CREATE TABLE indicator_metadata ({ind_cols})")

    mhr_keys = [name for name, _ in TABLE_SCHEMAS["master_health_record"]]
    mhr_placeholders = ", ".join("?" for _ in mhr_keys)
    public_records = get_public_records()
    mhr_values = [
        [
            (1 if rec[k] else 0) if k == "small_cell_suppressed" else rec[k]
            for k in mhr_keys
        ]
        for rec in public_records
    ]
    cur.executemany(
        f"INSERT INTO master_health_record ({', '.join(mhr_keys)}) "
        f"VALUES ({mhr_placeholders})",
        mhr_values,
    )

    ind_keys = [name for name, _ in TABLE_SCHEMAS["indicator_metadata"]]
    ind_placeholders = ", ".join("?" for _ in ind_keys)
    cur.executemany(
        f"INSERT INTO indicator_metadata ({', '.join(ind_keys)}) "
        f"VALUES ({ind_placeholders})",
        [[ind[k] for k in ind_keys] for ind in INDICATOR_METADATA],
    )

    cur.execute(
        "CREATE INDEX idx_mhr_state ON master_health_record(state_code)"
    )
    cur.execute(
        "CREATE INDEX idx_mhr_remoteness ON master_health_record(remoteness_category)"
    )
    conn.commit()
    return conn


def export_dataset_json(path: str | Path) -> Path:
    """Write the privacy-masked canonical SA2 dataset and indicator metadata to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    public_records = get_public_records()
    payload = {
        "schema_version": "3.0.0",
        "record_count": len(public_records),
        "records": public_records,
        "indicators": INDICATOR_METADATA,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
