"""
Data Generator P3 Ultimate (7 Emirates Edition).
Simulates market hierarchies (AD > Dubai > Sharjah > Others).
"""
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
from config import *

def generate_plate_value(emirate, code, num):
    base_price = 5000
    s_num = str(num)
    length = len(s_num)
    
    # 1. INTRINSIC LENGTH VALUE
    if length == 1: base_price += 5_000_000
    elif length == 2: base_price += 1_800_000
    elif length == 3: base_price += 120_000
    elif length == 4: base_price += 12_000
    
    # 2. EMIRATE MULTIPLIERS (The Market Hierarchy)
    # Dubai/AD are Tier 1. Sharjah Tier 2. Others Tier 3.
    tiers = {
        "Dubai": 1.0, "Abu Dhabi": 1.15, 
        "Sharjah": 0.55, "Ajman": 0.3, 
        "Umm Al Quwain": 0.25, "Ras Al Khaimah": 0.35, "Fujairah": 0.25
    }
    multiplier = tiers.get(emirate, 0.3)
    
    # Abu Dhabi Category Logic (Lower Category = Higher Value)
    if emirate == "Abu Dhabi":
        try:
            cat = int(code)
            if cat == 1: multiplier *= 3.0 # The "Red Band"
            elif cat <= 6: multiplier *= 1.5
            elif cat == 50: multiplier *= 1.2
        except: pass
        
    base_price *= multiplier

    # 3. VISUAL BONUSES
    rounds = sum(s_num.count(c) for c in ['0','8','6','9','5'])
    straights = sum(s_num.count(c) for c in ['1','7'])
    if rounds == length or straights == length: base_price *= 1.35
        
    if s_num.endswith('0'): base_price *= 1.2
    if s_num.endswith('00'): base_price *= 1.5
    
    # 4. SPECIAL EVENTS
    if num == 1971: base_price += (200000 * multiplier)
    elif num == 2020: base_price += (50000 * multiplier)
    
    return int(base_price)

def generate_realistic_data(num_rows=3000):
    print("Generating Pan-UAE Data...")
    data = []
    
    for _ in range(num_rows):
        # Pick Emirate based on market volume
        emirate = random.choices(EMIRATE_LIST, weights=[0.40, 0.30, 0.15, 0.05, 0.03, 0.04, 0.03])[0]
        
        # Generate Code based on Emirate Rules
        if emirate == "Abu Dhabi":
            code = str(random.choice([1, 4, 5, 6, 7, 8, 9, 10, 11, 17, 50]))
        elif emirate == "Sharjah":
            code = str(random.randint(1, 4))
        else:
            code = random.choice(['A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z'])

        # Generate Number
        r = random.random()
        if r < 0.02: num = 1971
        elif r < 0.10: num = int("8" * random.randint(1,5)) 
        elif r < 0.30: num = random.randint(10,99) * 100
        else: num = random.randint(10, 99999)
        
        true_value = generate_plate_value(emirate, code, num)
        price = int(true_value * random.uniform(0.9, 1.1))
        
        sale_date = datetime.today() - timedelta(days=random.randint(1, 700))
        purchase_date = sale_date - timedelta(days=random.randint(1, 180))
        
        data.append([emirate, code, num, price, sale_date.date(), purchase_date.date()])
        
    df = pd.DataFrame(data, columns=[COL_EMIRATE, COL_CODE, COL_NUMBER, COL_SALE_PRICE, COL_SALE_DATE, COL_PURCHASE_DATE])
    df.to_csv(TRAINING_DATA_FILE, index=False)
    print("✅ Pan-UAE Data Ready.")

if __name__ == "__main__":
    generate_realistic_data()