"""
Configuration for P3 Ultimate (7 Emirates Edition).
"""
import os

# --- PATHS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_DATA_FILE = "historical_sales_data.csv"
MARKET_LISTINGS_FILE = "current_market_listings.csv" 
MODEL_BUNDLE_PATH = "p3_ultimate_bundle.joblib" 

# --- COLUMNS ---
COL_EMIRATE = "Emirate" # [NEW]
COL_CODE = "Plate Code" # Stores 'A' (Dubai) or 'Category 5' (AD)
COL_NUMBER = "Plate Number"
COL_SALE_PRICE = "Sale Price"
COL_SALE_DATE = "Sale Date"
COL_PURCHASE_DATE = "Purchase Date"
COL_ASKING_PRICE = "Asking Price"

# --- SETTINGS ---
EMIRATE_LIST = ["Dubai", "Abu Dhabi", "Sharjah", "Ajman", "Umm Al Quwain", "Ras Al Khaimah", "Fujairah"]

# --- FEATURES LIST ---
FEATURES_USED = [
    'Length', 'Has_One', 'Has_Zero', 'Zero_Count', 
    'Is_Sandwich', 'Ends_With_0', 'Ends_With_00', 'Is_Visually_Pure',
    'Is_UAE_Founding', 'Is_Birth_Year', 'Is_Expo',
    'Composite_Value_Score', 'Structure_Encoded', 'Neighbor_Price_Avg', # [NEW] Composite replaces Code
    'Is_Sequential'
]