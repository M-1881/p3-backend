"""
P3 Ultimate: SaaS API (FastAPI Edition).
Deployable to Render/AWS. Removes Streamlit entirely.
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import os
import xgboost as xgb
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# --- LOCAL MODULES ---
from config import *
import features
import data_generator

# --- API SETUP ---
app = FastAPI(
    title="P3 Ultimate API",
    description="AI Valuation Engine for UAE Car Plates",
    version="1.0.0"
)

# Enable CORS (Allows your frontend/mobile app to talk to this API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- DATA MODELS ---
class PlateInput(BaseModel):
    emirate: str = "Dubai" # Default to Dubai if not specified
    plate_code: str
    plate_number: int
    price: float

# --- HELPER: LIQUIDITY LOGIC ---
def calculate_liquidity_score(row, predicted_price):
    """Calculates 0-100 score for sales velocity."""
    score = 100
    
    # 1. Price Penalty
    if predicted_price > 1_000_000: score -= 40
    elif predicted_price > 200_000: score -= 20
    elif predicted_price > 50_000: score -= 5
    
    # 2. Emirate Penalty
    em = row[COL_EMIRATE].iloc[0]
    if em == "Dubai": pass
    elif em == "Abu Dhabi": score -= 10
    else: score -= 25 
    
    # 3. Visual Bonus
    if row['Is_Visually_Pure'].iloc[0] == 1: score += 10
    if row['Is_Sequential'].iloc[0] == 1: score += 15
    
    return max(min(score, 100), 10)

# --- HELPER: HEADLESS TRAINER ---
def train_model_headless():
    """Trains the model without UI interaction (for server startup)."""
    print("⚙️ Starting Headless Training...")
    if not os.path.exists(TRAINING_DATA_FILE):
        print("⚠️ Data file missing during training attempt.")
        return None

    df = pd.read_csv(TRAINING_DATA_FILE)
    
    # 1. Feature Pipeline
    df, encoders = features.process_pipeline(df)
    
    # 2. Log-Space Prep
    df = df[df[COL_SALE_PRICE] > 0]
    y_log = np.log1p(df[COL_SALE_PRICE]) 
    w = df['Recency_Weight']
    
    # 3. Composite Target Encoding
    comp_map = df.groupby('Composite_Key')[COL_SALE_PRICE].median().to_dict()
    df['Composite_Value_Score'] = df['Composite_Key'].map(comp_map)
    encoders['comp_map'] = comp_map
    
    # 4. KNN Layer
    knn_cols = ['Length', 'Zero_Count', 'Structure_Encoded', 'Is_Birth_Year', 'Ends_With_0']
    scaler = StandardScaler()
    X_knn = scaler.fit_transform(df[knn_cols])
    knn_model = NearestNeighbors(n_neighbors=5).fit(X_knn)
    dist, ind = knn_model.kneighbors(X_knn)
    df['Neighbor_Price_Avg'] = [df.iloc[ind[i]][COL_SALE_PRICE].mean() for i in range(len(df))]
    
    # 5. XGBoost Training with Physics
    active_features = FEATURES_USED
    X = df[active_features]
    # Monotonic Constraints: Length (-1) -> As length goes up, price goes down
    constraints = "(" + ",".join(["-1" if f == "Length" else "0" for f in active_features]) + ")"
    
    model_fair = xgb.XGBRegressor(n_estimators=800, learning_rate=0.03, max_depth=6, monotone_constraints=constraints, n_jobs=-1)
    model_fair.fit(X, y_log, sample_weight=w)
    
    model_safe = xgb.XGBRegressor(objective='reg:quantileerror', quantile_alpha=0.15, n_estimators=500, monotone_constraints=constraints)
    model_safe.fit(X, y_log, sample_weight=w)
    
    model_moon = xgb.XGBRegressor(objective='reg:quantileerror', quantile_alpha=0.85, n_estimators=500, monotone_constraints=constraints)
    model_moon.fit(X, y_log, sample_weight=w)
    
    bundle = {
        "fair": model_fair, "safe": model_safe, "moon": model_moon,
        "knn": knn_model, "scaler": scaler,
        "encoders": encoders, "raw": df, "features": active_features
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH)
    print("✅ Model Trained & Saved.")

# --- STARTUP EVENT ---
@app.on_event("startup")
def startup_event():
    """
    Ensures the AI is ready before the server accepts requests.
    Self-Healing: Generates data and trains if model is missing.
    """
    if not os.path.exists(MODEL_BUNDLE_PATH):
        print("⚡ Model bundle not found.")
        if not os.path.exists(TRAINING_DATA_FILE):
            print("⚡ Generating Initial Data...")
            data_generator.generate_realistic_data()
        
        print("⚡ Training Initial Model...")
        train_model_headless()

    print("🧠 Loading AI Brain...")
    app.state.model = joblib.load(MODEL_BUNDLE_PATH)
    print("🚀 P3 Ultimate API Ready.")

# --- ENDPOINT: ANALYZE ---
@app.post("/analyze")
def analyze_plate(input_data: PlateInput):
    bundle = app.state.model
    
    # 1. Prepare Data Frame
    row = pd.DataFrame([{
        COL_EMIRATE: input_data.emirate,
        COL_CODE: input_data.plate_code,
        COL_NUMBER: input_data.plate_number
    }])
    
    # 2. Feature Pipeline
    try:
        row_proc, _ = features.process_pipeline(row, encoders=bundle['encoders'])
        
        # Apply Composite Map
        default_val = np.mean(list(bundle['encoders']['comp_map'].values()))
        comp_key = row_proc['Composite_Key'].iloc[0]
        row_proc['Composite_Value_Score'] = bundle['encoders']['comp_map'].get(comp_key, default_val)
        
        # KNN Lookup
        knn_cols = ['Length', 'Zero_Count', 'Structure_Encoded', 'Is_Birth_Year', 'Ends_With_0']
        X_knn = bundle['scaler'].transform(row_proc[knn_cols])
        dist, ind = bundle['knn'].kneighbors(X_knn)
        
        neighbor_prices = bundle['raw'].iloc[ind[0]][COL_SALE_PRICE].values
        row_proc['Neighbor_Price_Avg'] = np.mean(neighbor_prices)
        
        # 3. Predictions (Inverse Log)
        feat_cols = bundle['features']
        fair = float(np.expm1(bundle['fair'].predict(row_proc[feat_cols])[0]))
        safe = float(np.expm1(bundle['safe'].predict(row_proc[feat_cols])[0]))
        moon = float(np.expm1(bundle['moon'].predict(row_proc[feat_cols])[0]))
        
        # 4. Metadata Extraction
        profit = fair - input_data.price
        liquidity_score = calculate_liquidity_score(row_proc, fair)
        
        tags = []
        if row_proc['Is_Visually_Pure'].iloc[0]: tags.append("Visually Pure")
        if row_proc['Is_Sequential'].iloc[0]: tags.append("Sequential")
        if row_proc['Is_UAE_Founding'].iloc[0]: tags.append("Founding Year")
        if row_proc['Is_Sandwich'].iloc[0]: tags.append("Sandwich")
        
        return {
            "valuation": {
                "fair_value": int(fair),
                "safe_floor": int(safe),
                "moonshot": int(moon)
            },
            "financials": {
                "input_price": input_data.price,
                "projected_profit": int(profit),
                "roi_percent": round((profit / input_data.price) * 100, 1) if input_data.price > 0 else 0
            },
            "liquidity": {
                "score": liquidity_score,
                "rating": "High" if liquidity_score > 70 else "Medium" if liquidity_score > 40 else "Low"
            },
            "dna": {
                "tags": tags,
                "structure": row_proc['Structure_Raw'].iloc[0]
            },
            "comps": [int(x) for x in neighbor_prices.tolist()]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing Error: {str(e)}")

# --- HEALTH CHECK ---
@app.get("/")
def read_root():
    return {"status": "active", "model_loaded": True}