"""
Configuration settings for Flight Delay Prediction and Aviation Analytics System.
Covers both US (FAA) and India (DGCA) aviation markets.
"""
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Ensure directories exist
for path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# Data Generation Configuration
DEFAULT_SAMPLE_SIZE = 5000
RANDOM_SEED = 42

# ── US Airlines ──
US_AIRLINES = [
    "Delta Air Lines",
    "United Airlines",
    "American Airlines",
    "Southwest Airlines",
    "SkyWest Airlines",
    "JetBlue Airways",
    "Alaska Airlines",
]

# ── Indian Airlines ──
INDIAN_AIRLINES = [
    "IndiGo",
    "Air India",
    "SpiceJet",
    "Vistara",
    "Go First",
    "Akasa Air",
    "Alliance Air",
]

AIRLINES = US_AIRLINES + INDIAN_AIRLINES

# ── US Hub Airports (IATA) ──
US_AIRPORTS = [
    "ATL", "ORD", "DFW", "DEN", "JFK",
    "LAX", "SFO", "CLT", "MIA", "SEA",
    "BOS", "EWR", "LAS", "MCO", "PHX",
]

# ── Indian Hub Airports (IATA) ──
INDIAN_AIRPORTS = [
    "DEL",   # Indira Gandhi International, New Delhi
    "BOM",   # Chhatrapati Shivaji Maharaj International, Mumbai
    "BLR",   # Kempegowda International, Bengaluru
    "MAA",   # Chennai International
    "CCU",   # Netaji Subhas Chandra Bose International, Kolkata
    "HYD",   # Rajiv Gandhi International, Hyderabad
    "COK",   # Cochin International, Kochi
    "GOI",   # Goa Dabolim / Manohar International
    "AMD",   # Sardar Vallabhbhai Patel International, Ahmedabad
    "PNQ",   # Pune Airport
    "JAI",   # Jaipur International
    "LKO",   # Chaudhary Charan Singh International, Lucknow
    "GAU",   # Lokpriya Gopinath Bordoloi International, Guwahati
]

AIRPORTS = US_AIRPORTS + INDIAN_AIRPORTS

WEATHER_CONDITIONS = [
    "Clear",
    "Rain",
    "Fog",
    "Snow",
    "Thunderstorm",
]

CONGESTION_LEVELS = [
    "Low",
    "Medium",
    "High",
    "Severe",
]

# Delay definition: FAA / DGCA standard is 15 minutes or more
DELAY_THRESHOLD_MINUTES = 15

# Training configuration
TEST_SIZE = 0.20
STRATIFY = True
