import pandas as pd
import numpy as np
from config import *

# --- 1. DNA ENGINE ---
def get_structure_pattern(plate_str):
    mapping = {}
    pattern = ""
    next_char = 'A' 
    for char in plate_str:
        if char not in mapping:
            mapping[char] = next_char
            next_char = chr(ord(next_char) + 1)
        pattern += mapping[char]
    return pattern

def is_sequential(s):
    if len(s) < 3: return 0
    fwd = "0123456789"; rev = "9876543210"
    if s in fwd or s in rev: return 1
    return 0

def extract_dna(row):
    p_num = str(row[COL_NUMBER])
    features = {}
    features['Length'] = len(p_num)
    features['Zero_Count'] = p_num.count('0')
    features['Has_One'] = 1 if '1' in p_num else 0
    features['Has_Zero'] = 1 if '0' in p_num else 0
    
    features['Is_Sandwich'] = 0
    if len(p_num) > 2 and len(set(p_num)) > 1:
        if p_num[0] == p_num[-1]: features['Is_Sandwich'] = 1
    
    features['Is_Sequential'] = is_sequential(p_num)
    features['Ends_With_0'] = 1 if p_num.endswith('0') else 0
    features['Ends_With_00'] = 1 if p_num.endswith('00') else 0
    
    rounds = sum(p_num.count(c) for c in ['0','8','6','9','5'])
    straights = sum(p_num.count(c) for c in ['1','7'])
    features['Is_Visually_Pure'] = 1 if (rounds == len(p_num) or straights == len(p_num)) else 0

    val = int(p_num) if p_num.isdigit() else 0
    features['Is_UAE_Founding'] = 1 if val == 1971 else 0
    features['Is_Birth_Year'] = 1 if (1970 <= val <= 2025 and val != 1971) else 0
    features['Is_Expo'] = 1 if val == 2020 else 0

    features['Structure_Raw'] = get_structure_pattern(p_num)
    return pd.Series(features)

# --- 2. PIPELINE ---
def process_pipeline(df, encoders=None):
    df = df.copy()
    
    # Extract DNA
    dna_features = df.apply(extract_dna, axis=1)
    df = pd.concat([df, dna_features], axis=1)
    
    # [CRITICAL] Composite Key: Emirate + Code
    # This creates "Dubai_A", "Abu Dhabi_1", "Sharjah_1"
    df['Composite_Key'] = df[COL_EMIRATE] + "_" + df[COL_CODE].astype(str)
    
    if encoders is None:
        from sklearn.preprocessing import LabelEncoder
        le_struct = LabelEncoder()
        df['Structure_Encoded'] = le_struct.fit_transform(df['Structure_Raw'])
        encoders = {'struct': le_struct}
    else:
        def safe_transform(le, val):
            try: return le.transform([val])[0]
            except: return -1
        df['Structure_Encoded'] = df['Structure_Raw'].apply(lambda x: safe_transform(encoders['struct'], x))
        
    # Recency Weights
    if COL_SALE_DATE in df.columns:
        df[COL_SALE_DATE] = pd.to_datetime(df[COL_SALE_DATE], errors='coerce').fillna(pd.Timestamp.now())
        max_date = df[COL_SALE_DATE].max()
        df['Recency_Weight'] = df[COL_SALE_DATE].apply(lambda x: 1.0 / (1.0 + 0.001 * (max_date - x).days))
    else:
        df['Recency_Weight'] = 1.0
        
    return df, encoders