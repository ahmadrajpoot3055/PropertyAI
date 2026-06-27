import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# 1. Create directory for storage if it doesn't exist
os.makedirs('data', exist_ok=True)

# Set random seed for reproducibility
np.random.seed(42)

print("Step 1: Generating synthetic real estate dataset...")
# 2. Generate synthetic data (1,000 records)
n_samples = 1000

location_score = np.random.uniform(1.0, 10.0, n_samples)
square_footage = np.random.uniform(500, 5000, n_samples)
crime_rate = np.random.uniform(0.0, 10.0, n_samples)
price_per_sqft = np.random.uniform(100, 1000, n_samples)
macroeconomic_index = np.random.uniform(1.0, 10.0, n_samples)

# Create DataFrame
df = pd.DataFrame({
    'location_score': location_score,
    'square_footage': square_footage,
    'crime_rate': crime_rate,
    'price_per_sqft': price_per_sqft,
    'macroeconomic_index': macroeconomic_index
})

# Define a scoring function to label the investment rating logically
# Good: high location, high square footage, high macro, low crime, low price_per_sqft
# Poor: low location, low square footage, low macro, high crime, high price_per_sqft
# Fair: average values
def calculate_investment_score(row):
    # Normalize features to 0-1 scale for score calculation
    loc_norm = row['location_score'] / 10.0
    sqft_norm = (row['square_footage'] - 500) / 4500.0
    crime_norm = 1.0 - (row['crime_rate'] / 10.0) # Lower crime is better
    price_norm = 1.0 - ((row['price_per_sqft'] - 100) / 900.0) # Lower price/sqft is better
    macro_norm = row['macroeconomic_index'] / 10.0
    
    # Weighted average score (adds up to 1.0)
    score = (
        loc_norm * 0.30 +
        sqft_norm * 0.15 +
        crime_norm * 0.20 +
        price_norm * 0.20 +
        macro_norm * 0.15
    )
    
    # Introduce small random noise to simulate real-world variance
    noise = np.random.normal(0, 0.05)
    final_score = score + noise
    
    if final_score >= 0.65:
        return 'Good'
    elif final_score >= 0.45:
        return 'Fair'
    else:
        return 'Poor'

# Apply labeling function
df['investment_rating'] = df.apply(calculate_investment_score, axis=1)

# Check class distribution
print(f"Dataset generated. Class distribution:\n{df['investment_rating'].value_counts()}\n")

# Save synthetic dataset to CSV for portfolio showcase
csv_path = 'data/synthetic_properties.csv'
df.to_csv(csv_path, index=False)
print(f"Synthetic dataset saved to {csv_path}")

# 3. Preprocess Features
X = df[['location_score', 'square_footage', 'crime_rate', 'price_per_sqft', 'macroeconomic_index']]
y = df['investment_rating']

# Split data into train/test sets (80/20 split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Step 2: Preprocessing and scaling features...")
# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train Model
print("Step 3: Training Random Forest Classifier...")
rf_classifier = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    min_samples_split=4,
    random_state=42,
    n_jobs=-1
)
rf_classifier.fit(X_train_scaled, y_train)

# 5. Evaluate Model
y_pred = rf_classifier.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Performance Metrics:")
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Print feature importances
importances = rf_classifier.feature_importances_
feature_names = X.columns
print("Feature Importances:")
for name, importance in zip(feature_names, importances):
    print(f"- {name}: {importance:.4f}")

# 6. Save Model and Scaler Artifacts
model_path = 'data/model.joblib'
scaler_path = 'data/scaler.joblib'

joblib.dump(rf_classifier, model_path)
joblib.dump(scaler, scaler_path)

print(f"\nSuccessfully saved trained model to {model_path}")
print(f"Successfully saved scaler to {scaler_path}")
