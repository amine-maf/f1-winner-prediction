"""
fastf1_2025.py
==============
Appends the 2025 season to the Kaggle dataset using the FastF1 API.
Demonstrates the MLOps capability of switching from a static historical 
dataset to a live API-driven pipeline for recent/future years.
"""

import fastf1
import pandas as pd
import numpy as np
import os
import time
import warnings

warnings.filterwarnings("ignore")

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
CACHE_DIR = os.path.join(_ROOT, "..", "cache")
OUTPUT_PATH = os.path.join(_ROOT, "data", "f1_dataset.parquet")

STREET_CIRCUITS = ["Monaco", "Azerbaijan", "Singapore", "Saudi Arabia", "Las Vegas", "Miami", "Baku"]

SLEEP_BETWEEN_SESSIONS = 2
MAX_RETRIES = 3
RETRY_BACKOFF = 10

def _load_with_retry(year, event_name, session_type):
    wait = RETRY_BACKOFF
    for attempt in range(MAX_RETRIES):
        try:
            session = fastf1.get_session(year, event_name, session_type)
            session.load(telemetry=False, weather=False, messages=False)
            time.sleep(SLEEP_BETWEEN_SESSIONS)
            return session
        except Exception as e:
            msg = str(e).lower()
            if "ratelimit" in msg or "429" in msg or "too many" in msg:
                if attempt < MAX_RETRIES - 1:
                    print(f"    ⏳ Rate-limit. Wait {wait}s...")
                    time.sleep(wait)
                    wait *= 2
                else:
                    raise
            else:
                raise

def _best_quali_time(row):
    for col in ["Q3", "Q2", "Q1"]:
        if pd.notna(row[col]):
            return row[col].total_seconds()
    return np.nan

def collect_2025():
    fastf1.Cache.enable_cache(os.path.abspath(CACHE_DIR))
    year = 2025
    records = []
    
    try:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
    except Exception as e:
        print(f"Could not load 2025 schedule: {e}")
        return pd.DataFrame()

    race_events = schedule[schedule["EventFormat"].isin(["conventional", "sprint", "sprint_shootout"])]

    for _, event in race_events.iterrows():
        event_name = event["EventName"]
        print(f"  → {year} | {event_name}", end="", flush=True)

        try:
            race = _load_with_retry(year, event_name, "R")
            results = race.results.copy()
            if results.empty:
                print(" [no results]")
                continue

            results["Position"] = pd.to_numeric(results["Position"], errors="coerce")
            results.dropna(subset=["Position"], inplace=True)
            results["Position"] = results["Position"].astype(int)

            try:
                quali = _load_with_retry(year, event_name, "Q")
                q_raw = quali.results[["Abbreviation", "Q1", "Q2", "Q3"]].copy()
                q_raw["BestQualiTime"] = q_raw.apply(_best_quali_time, axis=1)
                pole = q_raw["BestQualiTime"].min()
                q_raw["PoleGapPct"] = (q_raw["BestQualiTime"] - pole) / (pole + 1e-9) * 100
                q_clean = q_raw[["Abbreviation", "BestQualiTime", "PoleGapPct"]]
            except Exception:
                q_clean = pd.DataFrame(columns=["Abbreviation", "BestQualiTime", "PoleGapPct"])

            merged = results.merge(q_clean, on="Abbreviation", how="left")

            for _, row in merged.iterrows():
                records.append({
                    "Year": year,
                    "EventName": event_name,
                    "IsStreetCircuit": int(any(s.lower() in event_name.lower() for s in STREET_CIRCUITS)),
                    "Driver": row["Abbreviation"],
                    "Team": row["TeamName"],
                    "GridPosition": pd.to_numeric(row.get("GridPosition"), errors="coerce"),
                    "FinishPosition": row["Position"],
                    "Points": pd.to_numeric(row.get("Points"), errors="coerce"),
                    "Status": str(row.get("Status", "")),
                    "BestQualiTime": row.get("BestQualiTime", np.nan),
                    "PoleGapPct": row.get("PoleGapPct", np.nan),
                    "IsWinner": int(row["Position"] == 1),
                })
            print(f" ✅ ({len(merged)})")
        except Exception as e:
            print(f" ⚠️ error: {e}")

    df_2025 = pd.DataFrame(records)
    if not df_2025.empty:
        df_2025["GridPosition"] = df_2025["GridPosition"].clip(lower=1)
        df_2025["IsDNF"] = df_2025["Status"].apply(lambda s: 0 if ("Finished" in s or "+" in s) else 1)
        
        # Match Kaggle column types and format
        df_2025 = df_2025[[
            "Year", "EventName", "IsStreetCircuit", "Driver", "Team",
            "GridPosition", "FinishPosition", "Points", "Status", "IsDNF",
            "BestQualiTime", "PoleGapPct", "IsWinner"
        ]]
        
    return df_2025

if __name__ == "__main__":
    print("Loading existing dataset...")
    df_kaggle = pd.read_parquet(OUTPUT_PATH)
    
    if 2025 in df_kaggle["Year"].values:
        print("2025 data already exists in the parquet file!")
    else:
        print("Fetching 2025 from FastF1...")
        df_2025 = collect_2025()
        
        if not df_2025.empty:
            df_combined = pd.concat([df_kaggle, df_2025], ignore_index=True)
            df_combined.to_parquet(OUTPUT_PATH, index=False)
            print(f"✅ Appended {len(df_2025)} rows to dataset.")
            print(f"   New Shape: {df_combined.shape}")
            print(f"   Seasons: {sorted(df_combined['Year'].unique())}")
        else:
            print("❌ Failed to fetch 2025 data.")
