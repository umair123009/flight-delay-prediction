"""
Exploratory Data Analysis (EDA) and Aviation Analytics Visualizations.

Generates high-resolution publication-quality figures:
1. Delay probability & distribution across Weather conditions
2. Delay probability & distribution across Airport Congestion levels
3. Diurnal delay cascade (Departure Hour vs Delay Rate)
4. Turnaround Time buffer distribution vs Delay Rate
5. Airline performance comparison
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from src.config import FIGURES_DIR


def generate_eda_visualizations(df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> None:
    """Generate and save essential EDA figures for academic reporting."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    # 1. Weather and Congestion combined impact
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Weather vs Delay Rate
    weather_delay = df.groupby("weather_condition")["is_delayed"].agg(["mean", "count"]).reset_index()
    weather_delay["delay_pct"] = weather_delay["mean"] * 100
    weather_order = ["Clear", "Rain", "Fog", "Snow", "Thunderstorm"]
    weather_delay = weather_delay.set_index("weather_condition").reindex(weather_order).reset_index()

    sns.barplot(
        data=weather_delay,
        x="weather_condition",
        y="delay_pct",
        ax=axes[0],
        palette="Blues_d",
        edgecolor="black",
        linewidth=0.8,
    )
    axes[0].set_title("Delay Rate (%) by Weather Condition", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Weather Category", fontsize=11)
    axes[0].set_ylabel("Delay Rate (%)", fontsize=11)
    for p in axes[0].patches:
        height = p.get_height()
        axes[0].annotate(f"{height:.1f}%", (p.get_x() + p.get_width() / 2.0, height + 1),
                         ha="center", fontsize=9, fontweight="semibold")

    # Congestion vs Delay Rate
    cong_delay = df.groupby("congestion_level")["is_delayed"].agg(["mean", "count"]).reset_index()
    cong_delay["delay_pct"] = cong_delay["mean"] * 100
    cong_order = ["Low", "Medium", "High", "Severe"]
    cong_delay = cong_delay.set_index("congestion_level").reindex(cong_order).reset_index()

    sns.barplot(
        data=cong_delay,
        x="congestion_level",
        y="delay_pct",
        ax=axes[1],
        palette="Reds_d",
        edgecolor="black",
        linewidth=0.8,
    )
    axes[1].set_title("Delay Rate (%) by Airport Congestion Level", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Congestion Level", fontsize=11)
    axes[1].set_ylabel("Delay Rate (%)", fontsize=11)
    for p in axes[1].patches:
        height = p.get_height()
        axes[1].annotate(f"{height:.1f}%", (p.get_x() + p.get_width() / 2.0, height + 1),
                         ha="center", fontsize=9, fontweight="semibold")

    plt.tight_layout()
    fig_path1 = output_dir / "eda_delay_by_weather_congestion.png"
    plt.savefig(fig_path1, dpi=300)
    plt.close(fig)
    print(f"[EDA] Saved Weather & Congestion figure -> {fig_path1}")

    # 2. Diurnal Cascade (Hour of Day)
    fig, ax = plt.subplots(figsize=(10, 5))
    hourly = df.groupby("departure_hour")["is_delayed"].agg(["mean", "count"]).reset_index()
    hourly["delay_pct"] = hourly["mean"] * 100

    ax.plot(hourly["departure_hour"], hourly["delay_pct"], marker="o", linewidth=2.5, color="#d32f2f", label="Delay Rate %")
    ax.fill_between(hourly["departure_hour"], 0, hourly["delay_pct"], color="#d32f2f", alpha=0.15)
    ax.set_xticks(range(0, 24))
    ax.set_title("Diurnal Delay Cascade: Delay Rate Across Operational Day (0-23h)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Scheduled Departure Hour (Local)", fontsize=11)
    ax.set_ylabel("Delay Percentage (%)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    fig_path2 = output_dir / "eda_diurnal_delay_cascade.png"
    plt.savefig(fig_path2, dpi=300)
    plt.close(fig)
    print(f"[EDA] Saved Diurnal Cascade figure -> {fig_path2}")

    # 3. Aircraft Turnaround Buffer Analysis
    fig, ax = plt.subplots(figsize=(9, 5))
    df_copy = df.copy()
    df_copy["turnaround_bin"] = pd.cut(
        df_copy["turnaround_time_mins"],
        bins=[20, 40, 50, 60, 80, 140],
        labels=["<40m (Tight)", "40-50m", "50-60m", "60-80m", ">80m (Buffer)"],
    )
    turn_delay = df_copy.groupby("turnaround_bin", observed=False)["is_delayed"].mean() * 100
    sns.barplot(
        x=turn_delay.index,
        y=turn_delay.values,
        ax=ax,
        palette="Blues_r",
        edgecolor="black",
        linewidth=0.8,
    )
    ax.set_title("Impact of Aircraft Turnaround Time on Delay Likelihood", fontsize=13, fontweight="bold")
    ax.set_xlabel("Turnaround Duration Interval", fontsize=11)
    ax.set_ylabel("Delay Rate (%)", fontsize=11)
    for p in ax.patches:
        h = p.get_height()
        ax.annotate(f"{h:.1f}%", (p.get_x() + p.get_width() / 2.0, h + 1), ha="center", fontsize=10, fontweight="semibold")
    plt.tight_layout()
    fig_path3 = output_dir / "eda_turnaround_time_impact.png"
    plt.savefig(fig_path3, dpi=300)
    plt.close(fig)
    print(f"[EDA] Saved Turnaround Time figure -> {fig_path3}")
