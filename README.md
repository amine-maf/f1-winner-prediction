# 🏎️ F1 Grand Prix Winner Prediction

A **production-grade ML pipeline** to predict the winner of each Formula 1 Grand Prix, designed to showcase Data Scientist skills for F1 team applications.

---

## 📂 Project Structure

```
06_gp_winner_prediction/
├── src/
│   ├── data_collector.py        # FastF1 multi-season data pipeline
│   └── feature_engineering.py  # Modular FE library (20+ features)
├── data/
│   ├── f1_dataset.parquet       # Raw collected dataset (2018–2023)
│   └── f1_features.parquet      # Engineered feature dataset
├── models/
│   └── lightgbm.pkl             # Best trained model
├── images/                      # All generated charts
├── 01_EDA.ipynb                 # Full Exploratory Data Analysis
├── 02_feature_engineering.ipynb # Feature derivation & analysis
└── 03_modeling.ipynb            # Model training & SHAP explainability
```

---

## 🧠 Methodology

### Data (FastF1 API, 2018–2023)
- Race results: grid position, finish position, DNF status
- Qualifying: Q1/Q2/Q3 times, gap to pole
- 6 seasons × ~22 races × 20 drivers ≈ **2,600+ race entries**

### Feature Engineering (Leakage-Free)
All features computed exclusively from **past data**, strictly respecting temporal ordering:

| Feature | Type |
|---|---|
| `GridPosition` / `PoleGapPct` | Race weekend |
| `DriverWinRate_3/5/10` | Rolling form |
| `DriverAvgPoints_3/5/10` | Rolling form |
| `TeamWinRate_3/5` | Team performance |
| `TeamDNFRate` | Reliability |
| `ChampStandingNorm` | Championship context |
| `CircuitWinRate` | Circuit-specific history |
| `CircuitExperience` | Driver experience |
| `IsStreetCircuit` | Track characteristic |
| `QualiTrend` | Improvement / decline slope |

### Models
| Model | Role |
|---|---|
| Logistic Regression | Interpretable baseline |
| Random Forest | Robust ensemble |
| XGBoost | Gradient boosting |
| **LightGBM** | **Best performer** |

### Validation Strategy
> **Time-series split:** Train on 2018–2022, test on 2023.  
> This prevents data leakage and simulates real-world deployment.

### Metrics
- **ROC-AUC** — general ranking ability
- **Top-1 Accuracy** — % of races where the model correctly identifies the winner (F1-specific)
- **SHAP values** — per-prediction explainability

---

## 🚀 How to Run

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Collect raw data (once, ~10 min)
python src/data_collector.py

# 3. Run notebooks in order
jupyter notebook
```

Then open: `01_EDA.ipynb` → `02_feature_engineering.ipynb` → `03_modeling.ipynb`

---

## 🔭 Future Improvements
- Add real-time **weather data** (rain = major upset predictor)
- Predict **Top-3 podium** using RankNet (Learning-to-Rank)
- Add **Safety Car probability** as a strategic feature
- Build an interactive **Streamlit dashboard**
