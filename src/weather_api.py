"""
Live Weather API Integration Module for Commercial Aviation Hubs.

Fetches real-time meteorological conditions for major US and Indian airports
using Open-Meteo (high-precision, zero API key required).
Maps WMO Weather Codes to project categories: Clear, Rain, Fog, Snow, Thunderstorm.
"""
import requests
from typing import Dict, Any

# ── US Hub Airport GPS Coordinates ──
US_AIRPORT_COORDINATES = {
    "ATL": {"name": "Hartsfield-Jackson Atlanta", "lat": 33.6407, "lon": -84.4277},
    "ORD": {"name": "Chicago O'Hare", "lat": 41.9742, "lon": -87.9073},
    "DFW": {"name": "Dallas/Fort Worth", "lat": 32.8998, "lon": -97.0403},
    "DEN": {"name": "Denver International", "lat": 39.8561, "lon": -104.6737},
    "JFK": {"name": "New York JFK", "lat": 40.6413, "lon": -73.7781},
    "LAX": {"name": "Los Angeles International", "lat": 33.9416, "lon": -118.4085},
    "SFO": {"name": "San Francisco International", "lat": 37.6213, "lon": -122.3790},
    "BOS": {"name": "Boston Logan", "lat": 42.3656, "lon": -71.0096},
    "EWR": {"name": "Newark Liberty", "lat": 40.6895, "lon": -74.1745},
    "SEA": {"name": "Seattle-Tacoma", "lat": 47.4502, "lon": -122.3088},
    "MIA": {"name": "Miami International", "lat": 25.7959, "lon": -80.2870},
    "CLT": {"name": "Charlotte Douglas", "lat": 35.2144, "lon": -80.9473},
    "PHX": {"name": "Phoenix Sky Harbor", "lat": 33.4373, "lon": -112.0078},
    "MCO": {"name": "Orlando International", "lat": 28.4312, "lon": -81.3081},
    "LAS": {"name": "Las Vegas Harry Reid", "lat": 36.0840, "lon": -115.1537},
}

# ── Indian Hub Airport GPS Coordinates ──
INDIAN_AIRPORT_COORDINATES = {
    "DEL": {"name": "Indira Gandhi International, New Delhi", "lat": 28.5562, "lon": 77.1000},
    "BOM": {"name": "Chhatrapati Shivaji Maharaj Intl, Mumbai", "lat": 19.0896, "lon": 72.8656},
    "BLR": {"name": "Kempegowda International, Bengaluru", "lat": 13.1986, "lon": 77.7066},
    "MAA": {"name": "Chennai International", "lat": 12.9941, "lon": 80.1709},
    "CCU": {"name": "Netaji Subhas Chandra Bose Intl, Kolkata", "lat": 22.6547, "lon": 88.4467},
    "HYD": {"name": "Rajiv Gandhi International, Hyderabad", "lat": 17.2403, "lon": 78.4294},
    "COK": {"name": "Cochin International, Kochi", "lat": 10.1520, "lon": 76.4019},
    "GOI": {"name": "Manohar International, Goa", "lat": 15.3808, "lon": 73.8314},
    "AMD": {"name": "Sardar Vallabhbhai Patel Intl, Ahmedabad", "lat": 23.0772, "lon": 72.6347},
    "PNQ": {"name": "Pune Airport", "lat": 18.5822, "lon": 73.9197},
    "JAI": {"name": "Jaipur International", "lat": 26.8242, "lon": 75.8122},
    "LKO": {"name": "Chaudhary Charan Singh Intl, Lucknow", "lat": 26.7606, "lon": 80.8893},
    "GAU": {"name": "Lokpriya Gopinath Bordoloi Intl, Guwahati", "lat": 26.1061, "lon": 91.5859},
}

# Combined for the application
AIRPORT_COORDINATES = {**US_AIRPORT_COORDINATES, **INDIAN_AIRPORT_COORDINATES}


def map_wmo_code_to_condition(code: int) -> str:
    """
    Map international WMO Weather Interpretation Codes to project categories.
    """
    if code in [0, 1, 2, 3]:
        return "Clear"
    elif code in [45, 48]:
        return "Fog"
    elif code in [51, 53, 55, 61, 63, 65, 80, 81, 82]:
        return "Rain"
    elif code in [71, 73, 75, 77, 85, 86]:
        return "Snow"
    elif code in [95, 96, 99]:
        return "Thunderstorm"
    else:
        return "Clear"


def fetch_live_airport_weather(airport_code: str, timeout_sec: int = 5) -> Dict[str, Any]:
    """
    Fetch live real-time weather for an airport code.
    """
    if airport_code not in AIRPORT_COORDINATES:
        return {
            "success": False,
            "error": f"Airport code {airport_code} not configured.",
            "weather_condition": "Clear",
        }

    info = AIRPORT_COORDINATES[airport_code]
    lat = info["lat"]
    lon = info["lon"]

    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}&current=temperature_2m,weather_code,wind_speed_10m"
    )

    try:
        response = requests.get(url, timeout=timeout_sec)
        if response.status_code == 200:
            data = response.json()
            current = data.get("current", {})
            wmo_code = current.get("weather_code", 0)
            condition = map_wmo_code_to_condition(wmo_code)
            temp = current.get("temperature_2m", 20.0)
            wind = current.get("wind_speed_10m", 10.0)

            return {
                "success": True,
                "airport_code": airport_code,
                "airport_name": info["name"],
                "weather_condition": condition,
                "temperature_c": temp,
                "wind_speed_kmh": wind,
                "wmo_code": wmo_code,
                "source": "Open-Meteo Real-Time Aviation Feed",
            }
        else:
            return {
                "success": False,
                "error": f"API error status: {response.status_code}",
                "weather_condition": "Clear",
            }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "weather_condition": "Clear",
        }


if __name__ == "__main__":
    # Test US
    print("ORD:", fetch_live_airport_weather("ORD"))
    # Test India
    print("DEL:", fetch_live_airport_weather("DEL"))
    print("BOM:", fetch_live_airport_weather("BOM"))
    print("BLR:", fetch_live_airport_weather("BLR"))
