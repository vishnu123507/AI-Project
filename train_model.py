import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def generate_synthetic_data(num_samples=2000):
    np.random.seed(42)
    
    # Generate random features
    bedrooms = np.random.randint(1, 7, size=num_samples)
    bathrooms = np.random.randint(1, 5, size=num_samples)
    sqft_living = np.random.randint(500, 8001, size=num_samples)
    # Ensure lot size is always larger than or equal to living area
    sqft_lot = sqft_living + np.random.randint(500, 42001, size=num_samples)
    floors = np.random.randint(1, 31, size=num_samples)
    
    # Probabilistic features (not just 50/50)
    waterfront = np.random.choice([0, 1], p=[0.9, 0.1], size=num_samples)
    pool = np.random.choice([0, 1], p=[0.8, 0.2], size=num_samples)
    garage = np.random.randint(0, 4, size=num_samples)
    
    condition = np.random.randint(1, 6, size=num_samples)
    grade = np.random.randint(3, 13, size=num_samples)
    year_built = np.random.randint(1900, 2025, size=num_samples)
    
    locations = ['Beachfront', 'City Center', 'Downtown', 'Uptown', 'Suburbs', 'Rural', 'Boundary']
    location_choices = np.random.choice(locations, size=num_samples)
    
    # Define multipliers
    location_multipliers = {
        'Beachfront': 1.8,
        'City Center': 2.2,
        'Downtown': 1.4,
        'Uptown': 1.3,
        'Suburbs': 1.0,
        'Rural': 0.7,
        'Boundary': 0.55
    }
    
    # Mapping for encoding
    location_mapping = {loc: idx for idx, loc in enumerate(locations)}
    location_encoded = np.array([location_mapping[loc] for loc in location_choices])
    
    # Cities list
    cities = ['Chennai', 'Mumbai', 'Kochi', 'Goa', 'Bengaluru', 'Delhi', 'Pune', 'Hyderabad', 'Kolkata', 'Ahmedabad', 'Jaipur', 'Lucknow', 'Chandigarh', 'Surat', 'Visakhapatnam', 'Patna']
    city_choices = np.random.choice(cities, size=num_samples)
    
    city_multipliers = {
        'Mumbai': 2.5,
        'Delhi': 2.0,
        'Bengaluru': 1.8,
        'Chennai': 1.5,
        'Pune': 1.4,
        'Hyderabad': 1.4,
        'Kolkata': 1.3,
        'Ahmedabad': 1.2,
        'Goa': 1.2,
        'Kochi': 1.1,
        'Jaipur': 1.0,
        'Lucknow': 1.0,
        'Chandigarh': 1.1,
        'Surat': 1.0,
        'Visakhapatnam': 0.9,
        'Patna': 0.8
    }
    
    city_mapping = {c: idx for idx, c in enumerate(cities)}
    city_encoded = np.array([city_mapping[c] for c in city_choices])
    
    # Property Types
    property_types = ['Independent House', 'Apartment', 'Penthouse', 'Villa']
    ptype_choices = np.random.choice(property_types, size=num_samples)
    
    ptype_multipliers = {
        'Villa': 1.6,
        'Penthouse': 1.4,
        'Independent House': 1.1,
        'Apartment': 0.9
    }
    
    ptype_mapping = {ptype: idx for idx, ptype in enumerate(property_types)}
    ptype_encoded = np.array([ptype_mapping[ptype] for ptype in ptype_choices])
    
    # Calculate base price based on formula
    # age is relative to current year 2026
    age = 2026 - year_built
    
    prices = []
    for i in range(num_samples):
        base_val = (
            sqft_living[i] * 1200 +
            bedrooms[i] * 200000 +
            bathrooms[i] * 150000 +
            grade[i] * 300000 +
            condition[i] * 100000 +
            waterfront[i] * 2000000 +
            pool[i] * 500000 +
            garage[i] * 250000 -
            age[i] * 5000
        )
        multiplier = location_multipliers[location_choices[i]] * city_multipliers[city_choices[i]] * ptype_multipliers[ptype_choices[i]]
        price = base_val * multiplier
        
        # Add 5% normal noise for realism
        noise = np.random.normal(0, price * 0.05)
        price_with_noise = max(50000, price + noise)  # Ensure price is at least 50k
        prices.append(price_with_noise)
        
    df = pd.DataFrame({
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'sqft_living': sqft_living,
        'sqft_lot': sqft_lot,
        'floors': floors,
        'waterfront': waterfront,
        'condition': condition,
        'grade': grade,
        'year_built': year_built,
        'location': location_encoded,
        'city': city_encoded,
        'property_type': ptype_encoded,
        'garage': garage,
        'pool': pool,
        'price': prices
    })
    
    return df, locations, cities, property_types

def train_and_save():
    print("Generating synthetic data...")
    df, locations, cities, property_types = generate_synthetic_data(2000)
    
    X = df.drop('price', axis=1)
    y = df['price']
    
    # Features details
    feature_names = list(X.columns)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # RandomForestRegressor
    print("Training RandomForestRegressor model...")
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluation
    predictions = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print(f"Model performance metrics:")
    print(f"  RMSE: INR {rmse:.2f}")
    print(f"  MAE:  INR {mae:.2f}")
    print(f"  R2 Score: {r2:.4f}")
    
    # Feature Importances
    importances = model.feature_importances_
    feat_importance_dict = dict(zip(feature_names, importances))
    print("\nFeature Importances:")
    for feat, imp in sorted(feat_importance_dict.items(), key=lambda x: x[1], reverse=True):
        print(f"  {feat}: {imp:.4f}")
        
    # Ensure directory exists
    os.makedirs('models', exist_ok=True)
    
    # Save outputs
    print("\nSaving models and metadata to models/...")
    joblib.dump(model, 'models/rf_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(feat_importance_dict, 'models/feature_importance.pkl')
    
    metadata = {
        'rmse': float(rmse),
        'mae': float(mae),
        'r2': float(r2),
        'features': feature_names,
        'locations': locations,
        'cities': cities,
        'property_types': property_types
    }
    joblib.dump(metadata, 'models/metadata.pkl')
    print("Model assets successfully serialized!")

if __name__ == '__main__':
    train_and_save()
