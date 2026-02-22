"""
feature_engineering.py
=======================
All feature engineering logic for the F1 winner prediction project.
Designed to be imported in notebook 02 and 03.

Key design principle: ALL features are computed using only past data
to prevent data leakage. Sorting and groupby operations respect
temporal ordering.
"""

import pandas as pd
import numpy as np

def add_driver_form(df: pd.DataFrame, windows: list = [3, 5, 10]) -> pd.DataFrame:
    """
    For each driver, compute rolling statistics BEFORE the current race:
    - Win rate over last N races
    - Average points over last N races
    - Average finish position over last N races
    """
    df = df.sort_values(["Driver", "Year", "EventName"]).copy()

    for w in windows:
        df[f"DriverWinRate_{w}"] = (
            df.groupby("Driver")["IsWinner"]
            .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
        )
        df[f"DriverAvgPoints_{w}"] = (
            df.groupby("Driver")["Points"]
            .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
        )
        df[f"DriverAvgFinish_{w}"] = (
            df.groupby("Driver")["FinishPosition"]
            .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
        )

    return df

def add_team_form(df: pd.DataFrame, windows: list = [3, 5]) -> pd.DataFrame:
    """Rolling team-level performance metrics."""
    df = df.sort_values(["Team", "Year", "EventName"]).copy()

    for w in windows:
        df[f"TeamAvgPoints_{w}"] = (
            df.groupby("Team")["Points"]
            .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
        )
        df[f"TeamWinRate_{w}"] = (
            df.groupby("Team")["IsWinner"]
            .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
        )

    return df

def add_team_reliability(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """
    Rolling DNF rate per team — a proxy for mechanical reliability.
    High DNF rate → less reliable car.
    """
    df = df.sort_values(["Team", "Year", "EventName"]).copy()
    df["TeamDNFRate"] = (
        df.groupby("Team")["IsDNF"]
        .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    )
    return df

def add_circuit_history(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each driver × circuit pair, compute:
    - Historical win rate at this specific circuit (prior races only)
    - Number of starts at this circuit (experience)
    - Historical avg finish at this circuit
    """
    df = df.sort_values(["Driver", "Year", "EventName"]).copy()

    win_rates, avg_finishes, experience = [], [], []

    for idx, row in df.iterrows():
        past = df[
            (df["Driver"] == row["Driver"]) &
            (df["EventName"] == row["EventName"]) &
            (
                (df["Year"] < row["Year"]) |
                ((df["Year"] == row["Year"]) & (df.index < idx))
            )
        ]
        if len(past) == 0:
            win_rates.append(np.nan)
            avg_finishes.append(np.nan)
            experience.append(0)
        else:
            win_rates.append(past["IsWinner"].mean())
            avg_finishes.append(past["FinishPosition"].mean())
            experience.append(len(past))

    df["CircuitWinRate"]    = win_rates
    df["CircuitAvgFinish"]  = avg_finishes
    df["CircuitExperience"] = experience

    return df

def add_championship_standing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cumulative driver championship standing before each race.
    Normalized to [0, 1] within each race (rank by points).
    """
    df = df.sort_values(["Year", "EventName", "Driver"]).copy()

    df["CumPoints"] = (
        df.groupby(["Year", "Driver"])["Points"]
        .transform(lambda x: x.shift(1).cumsum().fillna(0))
    )

    df["ChampStandingNorm"] = (
        df.groupby(["Year", "EventName"])["CumPoints"]
        .transform(lambda x: x.rank(ascending=False, pct=True))
    )

    return df

def add_quali_trend(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    Rolling trend of PoleGapPct — measures whether a driver is
    improving or degrading in qualifying relative to pole.
    Negative slope = improving (closing gap to pole).
    """
    df = df.sort_values(["Driver", "Year", "EventName"]).copy()

    def rolling_slope(series, w):
        """Rolling OLS slope of last w observations."""
        slopes = [np.nan] * len(series)
        vals = series.values
        for i in range(w, len(vals)):
            y = vals[i-w:i]
            if np.isnan(y).sum() > w // 2:
                slopes[i] = np.nan
            else:
                x = np.arange(w)
                valid = ~np.isnan(y)
                if valid.sum() > 1:
                    slopes[i] = np.polyfit(x[valid], y[valid], 1)[0]
        return slopes

    df["QualiTrend"] = (
        df.groupby("Driver")["PoleGapPct"]
        .transform(lambda x: rolling_slope(x.shift(1), window))
    )

    return df

def add_grid_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derived grid position features:
    - IsPole: starting from P1
    - IsFrontRow: P1 or P2
    - IsTop5Grid: P1–P5
    - GridPositionNorm: normalized within race [0,1]
    """
    df["IsPole"]          = (df["GridPosition"] == 1).astype(int)
    df["IsFrontRow"]      = (df["GridPosition"] <= 2).astype(int)
    df["IsTop5Grid"]      = (df["GridPosition"] <= 5).astype(int)

    df["GridPositionNorm"] = (
        df.groupby(["Year", "EventName"])["GridPosition"]
        .transform(lambda x: (x - x.min()) / (x.max() - x.min() + 1e-9))
    )

    return df

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the full feature engineering pipeline in the correct order.
    All temporal features respect leakage-free ordering.
    """
    print("🔧 Running feature engineering pipeline...")

    df = add_grid_features(df)
    print("  ✅ Grid features")

    df = add_driver_form(df)
    print("  ✅ Driver rolling form")

    df = add_team_form(df)
    print("  ✅ Team rolling form")

    df = add_team_reliability(df)
    print("  ✅ Team reliability")

    df = add_championship_standing(df)
    print("  ✅ Championship standings")

    df = add_quali_trend(df)
    print("  ✅ Qualifying trend")

    print("  ⏳ Circuit history (this may take a few minutes)...")
    df = add_circuit_history(df)
    print("  ✅ Circuit history")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    print(f"\n✅ Feature engineering complete. Shape: {df.shape}")
    return df

FEATURE_COLS = [
    "GridPosition", "GridPositionNorm", "IsPole", "IsFrontRow", "IsTop5Grid",
    "PoleGapPct", "QualiTrend",
    "DriverWinRate_3", "DriverWinRate_5", "DriverWinRate_10",
    "DriverAvgPoints_3", "DriverAvgPoints_5", "DriverAvgPoints_10",
    "DriverAvgFinish_3", "DriverAvgFinish_5", "DriverAvgFinish_10",
    "TeamAvgPoints_3", "TeamAvgPoints_5",
    "TeamWinRate_3", "TeamWinRate_5",
    "TeamDNFRate",
    "CumPoints", "ChampStandingNorm",
    "CircuitWinRate", "CircuitAvgFinish", "CircuitExperience",
    "IsStreetCircuit",
]

TARGET_COL = "IsWinner"
