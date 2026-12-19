"""Train a house-price regression pipeline from Housingdataset.csv."""
from pathlib import Path
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = Path('Housingdataset.csv')
MODEL_PATH = Path('house_model.pkl')
TARGET = 'price'

if not DATA_PATH.exists():
    raise FileNotFoundError('Place Housingdataset.csv in this folder before training.')

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip().str.lower()
if TARGET not in df.columns:
    raise ValueError("Dataset must contain a 'price' column.")
df = df.drop_duplicates().copy()
df[TARGET] = pd.to_numeric(df[TARGET], errors='coerce')
df = df.dropna(subset=[TARGET])
X = df.drop(columns=[TARGET])
y = df[TARGET]

num_cols = X.select_dtypes(include='number').columns.tolist()
cat_cols = X.select_dtypes(exclude='number').columns.tolist()
preprocess = ColumnTransformer([
    ('numeric', SimpleImputer(strategy='median'), num_cols),
    ('categorical', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ]), cat_cols)
])
model = Pipeline([('preprocess', preprocess), ('regressor', LinearRegression())])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse = mean_squared_error(y_test, pred) ** 0.5
r2 = r2_score(y_test, pred)
joblib.dump(model, MODEL_PATH)
print(f'Rows used: {len(df)}')
print(f'Features used: {len(X.columns)}')
print(f'MAE: {mae:,.2f}')
print(f'RMSE: {rmse:,.2f}')
print(f'R2: {r2:.4f}')
print(f'Saved model to: {MODEL_PATH}')
