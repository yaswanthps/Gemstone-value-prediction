import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

print("Starting training process...")

# 1. Load Data
csv_path = os.path.join(os.path.dirname(__file__), 'gemstone.csv')
df = pd.read_csv(csv_path)

if 'id' in df.columns:
    df = df.drop('id', axis=1)

# 2. Preprocess Categorical Data using exact notebook mappings
value_order = {'Premium': 5, 'Ideal': 4, 'Very Good': 3, 'Good': 2, 'Fair': 1}
map_value_color = {'E': 0, 'D': 2, 'F': 3, 'J': 4, 'I': 5, 'G': 6, 'H': 7}
map_value_clarity = {'VVS1': 0, 'IF': 1, 'VVS2': 2, 'I1': 3, 'VS1': 4, 'SI1': 5, 'SI2': 6, 'VS2': 7}

df['cut'] = df['cut'].map(value_order)
df['color'] = df['color'].map(map_value_color)
df['clarity'] = df['clarity'].map(map_value_clarity)

# 3. Handle outliers exactly as done in Notebook (Optional but good for training accuracy)
cols_for_outliers = ['carat', 'depth', 'table', 'x', 'y', 'z']
for col in cols_for_outliers:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_whisker = Q1 - 1.5 * IQR
    upper_whisker = Q3 + 1.5 * IQR
    df = df[(df[col] <= upper_whisker) & (df[col] >= lower_whisker)]

print(f"Data shape after outlier removal: {df.shape}")

# 4. Train Model
X = df.drop('price', axis=1)
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Random Forest Regressor (this may take a few seconds)...")
model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

score = model.score(X_test, y_test)
print(f"Model Training completed! R^2 Score on Test Data: {score:.4f}")

# 5. Export Model
model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
joblib.dump(model, model_path)
print(f"Model successfully saved to {model_path}")
