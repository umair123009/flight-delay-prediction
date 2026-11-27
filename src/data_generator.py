"""
Synthetic Flight Data Generator for Aviation Data Analytics and Delay Prediction.

Generates realistic simulated flight records for US and Indian aviation markets:
- US airlines (Delta, United, American, Southwest, etc.)
- Indian airlines (IndiGo, Air India, SpiceJet, Vistara, Akasa Air, etc.)
- US hub airports (ATL, ORD, JFK, LAX, etc.)
- Indian hub airports (DEL, BOM, BLR, MAA, HYD, CCU, etc.)
- India-specific weather: Monsoon season (Jun-Sep) and winter fog (Nov-Jan)
"""
import numpy as np
import pandas as pd
from typing import Optional
from pathlib import Path

from src.config import (
    US_AIRLINES,
    INDIAN_AIRLINES,
    AIRLINES,
    US_AIRPORTS,
    INDIAN_AIRPORTS,
    AIRPORTS,
    WEATHER_CONDITIONS,
    CONGESTION_LEVELS,
    DEFAULT_SAMPLE_SIZE,
    RANDOM_SEED,
    RAW_DATA_DIR,
    DELAY_THRESHOLD_MINUTES,
)


def generate_flight_data(
    n_samples: int = DEFAULT_SAMPLE_SIZE,
    random_seed: int = RANDOM_SEED,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Generate synthetic aviation dataset with realistic US + India operational dynamics.
    """
    rng = np.random.default_rng(random_seed)

    # 1. Flight Identifiers
    flight_ids = [f"FL-{10000 + i}" for i in range(n_samples)]

    # 2. Airline selection with market-share weights
    # 60% US traffic, 40% Indian traffic split
    us_weights = np.array([0.14, 0.13, 0.13, 0.11, 0.05, 0.05, 0.03])
    in_weights = np.array([0.14, 0.08, 0.05, 0.04, 0.02, 0.02, 0.01])
    all_weights = np.concatenate([us_weights, in_weights])
    all_weights = all_weights / all_weights.sum()
    airlines = rng.choice(AIRLINES, size=n_samples, p=all_weights)

    # 3. Origin and Destination Airports
    # Determine region-aware routing: Indian airlines fly from Indian airports
    us_hub_weights = np.array([1.3, 1.2, 1.2, 1.1, 1.1, 1.0, 0.9, 0.9, 0.8, 0.8, 0.7, 0.7, 0.6, 0.6, 0.6])
    us_hub_weights = us_hub_weights / us_hub_weights.sum()
    
    in_hub_weights = np.array([1.5, 1.4, 1.3, 1.1, 1.1, 1.0, 0.8, 0.7, 0.7, 0.6, 0.5, 0.5, 0.4])
    in_hub_weights = in_hub_weights / in_hub_weights.sum()

    origins = []
    destinations = []
    for airline in airlines:
        if airline in INDIAN_AIRLINES:
            orig = rng.choice(INDIAN_AIRPORTS, p=in_hub_weights)
            # Indian airlines primarily fly domestic India routes, with some int'l
            if rng.random() < 0.85:
                possible_dests = [a for a in INDIAN_AIRPORTS if a != orig]
            else:
                possible_dests = [a for a in AIRPORTS if a != orig]
        else:
            orig = rng.choice(US_AIRPORTS, p=us_hub_weights)
            if rng.random() < 0.90:
                possible_dests = [a for a in US_AIRPORTS if a != orig]
            else:
                possible_dests = [a for a in AIRPORTS if a != orig]
        dest = rng.choice(possible_dests)
        origins.append(orig)
        destinations.append(dest)
    origins = np.array(origins)
    destinations = np.array(destinations)

    # 4. Temporal Features
    month_weights = np.array([0.08, 0.07, 0.08, 0.08, 0.09, 0.10, 0.11, 0.10, 0.08, 0.08, 0.08, 0.10])
    month_weights = month_weights / month_weights.sum()
    months = rng.choice(np.arange(1, 13), size=n_samples, p=month_weights)

    days_of_week = rng.integers(0, 7, size=n_samples)
    is_weekend = np.isin(days_of_week, [5, 6]).astype(int)

    hour_probs = np.array([
        0.005, 0.003, 0.002, 0.002, 0.005, 0.020,
        0.060, 0.085, 0.080, 0.065, 0.055, 0.050,
        0.055, 0.050, 0.055, 0.065, 0.085, 0.085,
        0.075, 0.055, 0.035, 0.020, 0.012, 0.007
    ])
    hour_probs = hour_probs / hour_probs.sum()
    departure_hours = rng.choice(np.arange(24), size=n_samples, p=hour_probs)

    # 5. Weather Conditions (region-aware)
    # India: Monsoon season (Jun-Sep) = heavy rain & thunderstorms
    #        Winter fog (Nov-Jan) = notorious DEL/LKO/AMD fog
    #        No snow for Indian airports
    weather_conditions = []
    for i, m in enumerate(months):
        is_indian_origin = origins[i] in INDIAN_AIRPORTS
        if is_indian_origin:
            if m in [6, 7, 8, 9]:  # Indian Monsoon Season
                p_w = [0.25, 0.35, 0.05, 0.00, 0.35]  # Heavy rain + thunderstorms
            elif m in [11, 12, 1]:  # Indian Winter Fog Season
                p_w = [0.35, 0.10, 0.45, 0.00, 0.10]  # Notorious fog
            else:  # Dry months
                p_w = [0.70, 0.18, 0.05, 0.00, 0.07]
        else:
            if m in [12, 1, 2]:  # US Winter
                p_w = [0.50, 0.18, 0.12, 0.18, 0.02]
            elif m in [6, 7, 8]:  # US Summer
                p_w = [0.60, 0.15, 0.05, 0.00, 0.20]
            else:
                p_w = [0.65, 0.20, 0.08, 0.02, 0.05]
        p_w = np.array(p_w) / sum(p_w)
        weather_conditions.append(rng.choice(WEATHER_CONDITIONS, p=p_w))
    weather_conditions = np.array(weather_conditions)

    # 6. Airport Congestion Levels
    # Indian metro hubs (DEL, BOM, BLR) run close to capacity → higher congestion baseline
    congested_indian_hubs = ["DEL", "BOM", "BLR", "MAA", "CCU"]
    congestion_levels = []
    for i, h in enumerate(departure_hours):
        is_congested_indian = origins[i] in congested_indian_hubs
        if (7 <= h <= 9) or (16 <= h <= 19):
            if is_congested_indian:
                p_c = [0.08, 0.22, 0.42, 0.28]  # Indian peak = very severe
            else:
                p_c = [0.15, 0.35, 0.35, 0.15]
        elif (10 <= h <= 15):
            p_c = [0.30, 0.45, 0.20, 0.05]
        else:
            p_c = [0.65, 0.25, 0.08, 0.02]
        p_c = np.array(p_c) / sum(p_c)
        congestion_levels.append(rng.choice(CONGESTION_LEVELS, p=p_c))
    congestion_levels = np.array(congestion_levels)

    # 7. Aircraft Turnaround Time (minutes)
    turnaround_times = np.clip(rng.normal(loc=58.0, scale=18.0, size=n_samples), 25.0, 130.0).round(1)

    # 8. Flight Distance (km) and Scheduled Duration (minutes)
    distance_km = []
    for i in range(n_samples):
        is_domestic_india = (origins[i] in INDIAN_AIRPORTS) and (destinations[i] in INDIAN_AIRPORTS)
        is_domestic_us = (origins[i] in US_AIRPORTS) and (destinations[i] in US_AIRPORTS)
        if is_domestic_india:
            d = np.clip(rng.normal(loc=1200.0, scale=500.0), 250.0, 3200.0)
        elif is_domestic_us:
            d = np.clip(rng.normal(loc=1600.0, scale=750.0), 350.0, 4800.0)
        else:  # International
            d = np.clip(rng.normal(loc=8500.0, scale=2000.0), 4000.0, 14000.0)
        distance_km.append(round(d, 0))
    distance_km = np.array(distance_km)
    scheduled_flight_duration = (distance_km / 800.0 * 60.0 + rng.normal(30.0, 8.0, size=n_samples)).round(0)

    # 9. Delay Generation Mechanics
    log_odds = -2.10

    # Weather impact
    weather_weights_map = {
        "Clear": 0.0, "Rain": 0.55, "Fog": 0.85, "Snow": 1.45, "Thunderstorm": 1.85,
    }
    for condition, weight in weather_weights_map.items():
        log_odds = log_odds + weight * (weather_conditions == condition)

    # Congestion impact
    congestion_weights_map = {
        "Low": 0.0, "Medium": 0.50, "High": 1.15, "Severe": 1.90,
    }
    for cong, weight in congestion_weights_map.items():
        log_odds = log_odds + weight * (congestion_levels == cong)

    # Departure Hour effect (cascading delays)
    hour_effect = np.where(departure_hours < 7, -0.6,
                  np.where(departure_hours < 12, 0.0,
                  np.where(departure_hours < 17, 0.45,
                  np.where(departure_hours < 21, 0.90, 0.40))))
    log_odds = log_odds + hour_effect

    # Turnaround Buffer effect
    turnaround_effect = np.where(turnaround_times < 42, 0.95,
                        np.where(turnaround_times < 55, 0.35,
                        np.where(turnaround_times > 85, -0.65, 0.0)))
    log_odds = log_odds + turnaround_effect

    # High-density congested hub penalty
    congested_hubs_all = ["JFK", "ORD", "EWR", "SFO", "DEL", "BOM", "BLR"]
    log_odds = log_odds + 0.35 * np.isin(origins, congested_hubs_all)

    # Indian monsoon / winter fog amplifier
    indian_monsoon = np.isin(origins, INDIAN_AIRPORTS) & np.isin(months, [6, 7, 8, 9]) & (weather_conditions != "Clear")
    indian_winter_fog = np.isin(origins, INDIAN_AIRPORTS) & np.isin(months, [11, 12, 1]) & (weather_conditions == "Fog")
    log_odds = log_odds + 0.55 * indian_monsoon
    log_odds = log_odds + 0.75 * indian_winter_fog

    # Seasonality (US summer / winter peaks, India festive Oct-Nov)
    season_effect = np.where(np.isin(months, [6, 7, 12, 1]), 0.35, -0.10)
    log_odds = log_odds + season_effect

    # Weekend effect
    log_odds = log_odds + 0.15 * is_weekend

    # Severe weather + Severe congestion synergy
    severe_synergy = ((weather_conditions == "Thunderstorm") | (weather_conditions == "Snow") | (weather_conditions == "Fog")) & \
                     ((congestion_levels == "High") | (congestion_levels == "Severe"))
    log_odds = log_odds + 0.70 * severe_synergy

    # Turnaround crunch during evening congestion
    crunch_synergy = (turnaround_times < 45) & (departure_hours >= 16)
    log_odds = log_odds + 0.45 * crunch_synergy

    # Stochastic noise
    log_odds = log_odds + rng.normal(loc=0.0, scale=0.45, size=n_samples)

    # Sigmoid probability
    delay_prob = 1.0 / (1.0 + np.exp(-log_odds))

    # Binary delay label
    is_delayed = (rng.uniform(0, 1, size=n_samples) < delay_prob).astype(int)

    # Continuous delay minutes for EDA visualization only
    simulated_delay_minutes = np.zeros(n_samples)
    for idx, delayed in enumerate(is_delayed):
        if delayed == 1:
            simulated_delay_minutes[idx] = np.clip(15 + rng.lognormal(mean=2.8, sigma=0.75), 15, 240).round(1)
        else:
            simulated_delay_minutes[idx] = np.clip(rng.normal(loc=-2.0, scale=5.0), -25.0, 14.0).round(1)

    # Region tag for analytics
    region = np.where(np.isin(origins, INDIAN_AIRPORTS), "India", "USA")

    df = pd.DataFrame({
        "flight_id": flight_ids,
        "airline": airlines,
        "origin_airport": origins,
        "destination_airport": destinations,
        "region": region,
        "departure_hour": departure_hours,
        "month": months,
        "day_of_week": days_of_week,
        "is_weekend": is_weekend,
        "weather_condition": weather_conditions,
        "congestion_level": congestion_levels,
        "turnaround_time_mins": turnaround_times,
        "distance_km": distance_km,
        "scheduled_flight_duration_mins": scheduled_flight_duration,
        "simulated_delay_minutes": simulated_delay_minutes,
        "is_delayed": is_delayed,
    })

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"[Data Generator] Successfully generated {len(df)} records -> Saved to {save_path}")

    return df


if __name__ == "__main__":
    out_file = RAW_DATA_DIR / "flight_delay_synthetic_raw.csv"
    data = generate_flight_data(DEFAULT_SAMPLE_SIZE, RANDOM_SEED, out_file)
    print("Dataset Summary:")
    print(data.info())
    print("\nTarget Class Distribution:")
    print(data["is_delayed"].value_counts(normalize=True).round(3))
    print("\nRegion Distribution:")
    print(data["region"].value_counts())
    print("\nAirline Distribution:")
    print(data["airline"].value_counts())
