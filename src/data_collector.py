"""
data_collector.py  (Kaggle CSV version)
========================================
Builds the master F1 dataset from the Kaggle CSV files
(no API, no rate limits).

Dataset: "Formula 1 World Championship (1950-2023)" by Vopani
URL:     https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020

Steps to download:
    1. Go to the URL above and click "Download" (or use kaggle CLI below)
    2. kaggle datasets download -d rohanrao/formula-1-world-championship-1950-2020
    3. Unzip the contents into:  data/raw/

Expected files in data/raw/:
    races.csv, results.csv, qualifying.csv,
    drivers.csv, constructors.csv, circuits.csv, status.csv
"""

import pandas as pd
import numpy as np
import os

_HERE       = os.path.dirname(os.path.abspath(__file__))
_ROOT       = os.path.dirname(_HERE)          # 06_gp_winner_prediction/
RAW_DIR     = os.path.join(_ROOT, "data", "raw")
OUTPUT_PATH = os.path.join(_ROOT, "data", "f1_dataset.parquet")

SEASONS = list(range(2018, 2024))   # 2018 – 2023

STREET_CIRCUITS = [
    "Monaco", "Azerbaijan", "Singapore",
    "Saudi Arabia", "Las Vegas", "Miami", "Baku"
]

def _load_csvs():
    """Load and lightly clean every Kaggle CSV."""
    def read(name):
        path = os.path.join(RAW_DIR, name)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing: {path}\n"
                f"Please download the Kaggle dataset and unzip to {RAW_DIR}"
            )
        df = pd.read_csv(path, na_values=["\\N", "N", ""])
        return df

    races        = read("races.csv")
    results      = read("results.csv")
    qualifying   = read("qualifying.csv")
    drivers      = read("drivers.csv")
    constructors = read("constructors.csv")
    circuits     = read("circuits.csv")
    status       = read("status.csv")

    return races, results, qualifying, drivers, constructors, circuits, status

def build_dataset() -> pd.DataFrame:
    print("📂 Loading Kaggle CSV files…")
    races, results, qualifying, drivers, constructors, circuits, status = _load_csvs()

    races = races[races["year"].isin(SEASONS)].copy()
    raceIds = races["raceId"].unique()

    results    = results[results["raceId"].isin(raceIds)].copy()
    qualifying = qualifying[qualifying["raceId"].isin(raceIds)].copy()

    results = results.merge(status[["statusId", "status"]], on="statusId", how="left")

    drivers["driverRef"] = drivers["code"].fillna(drivers["driverRef"]).str.upper()
    results = results.merge(
        drivers[["driverId", "driverRef", "surname"]],
        on="driverId", how="left"
    )

    results = results.merge(
        constructors[["constructorId", "name"]].rename(columns={"name": "Team"}),
        on="constructorId", how="left"
    )

    races = races.merge(circuits[["circuitId", "name", "country"]], on="circuitId", how="left", suffixes=("", "_circuit"))
    races["IsStreetCircuit"] = races["name_circuit"].apply(
        lambda n: int(any(s.lower() in str(n).lower() for s in STREET_CIRCUITS))
    )

    def to_seconds(t):
        """Convert 'M:SS.mmm' string to float seconds."""
        try:
            if pd.isna(t) or str(t).strip() == "":
                return np.nan
            parts = str(t).strip().split(":")
            if len(parts) == 2:
                return float(parts[0]) * 60 + float(parts[1])
            return float(parts[0])
        except Exception:
            return np.nan

    for col in ["q1", "q2", "q3"]:
        qualifying[f"{col}_sec"] = qualifying[col].apply(to_seconds)

    qualifying["BestQualiTime"] = qualifying[["q1_sec", "q2_sec", "q3_sec"]].min(axis=1)

    pole = qualifying.groupby("raceId")["BestQualiTime"].min().rename("PoleTime")
    qualifying = qualifying.merge(pole, on="raceId", how="left")
    qualifying["PoleGapPct"] = (
        (qualifying["BestQualiTime"] - qualifying["PoleTime"]) /
        (qualifying["PoleTime"] + 1e-9) * 100
    )

    merged = results.merge(
        qualifying[["raceId", "driverId", "BestQualiTime", "PoleGapPct"]],
        on=["raceId", "driverId"], how="left"
    )

    merged = merged.merge(
        races[["raceId", "year", "name", "IsStreetCircuit"]].rename(
            columns={"name": "EventName", "year": "Year"}
        ),
        on="raceId", how="left"
    )

    merged["GridPosition"]   = pd.to_numeric(merged["grid"],         errors="coerce").clip(lower=1)
    merged["FinishPosition"] = pd.to_numeric(merged["positionOrder"], errors="coerce")
    merged["Points"]         = pd.to_numeric(merged["points"],        errors="coerce")
    merged["IsWinner"]       = (merged["FinishPosition"] == 1).astype(int)
    merged["IsDNF"]          = merged["status"].apply(
        lambda s: 0 if ("Finished" in str(s) or "+" in str(s)) else 1
    )

    df = merged[[
        "Year", "EventName", "IsStreetCircuit",
        "driverRef", "Team",
        "GridPosition", "FinishPosition", "Points",
        "status", "IsDNF",
        "BestQualiTime", "PoleGapPct",
        "IsWinner"
    ]].rename(columns={"driverRef": "Driver", "status": "Status"})

    df = df.dropna(subset=["FinishPosition"]).copy()
    df["FinishPosition"] = df["FinishPosition"].astype(int)
    df = df.sort_values(["Year", "EventName", "FinishPosition"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)

    print(f"\n✅ Dataset saved → {OUTPUT_PATH}")
    print(f"   Shape:   {df.shape}")
    print(f"   Seasons: {sorted(df['Year'].unique())}")
    print(f"   Races:   {df['EventName'].nunique()} unique events")
    print(f"   Drivers: {df['Driver'].nunique()} unique drivers")
    print(f"   Winners: {df['IsWinner'].sum()} (ratio: {df['IsWinner'].mean():.3f})")

    return df

if __name__ == "__main__":
    df = build_dataset()
    print(df.head())
