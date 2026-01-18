# model_building.ipynb

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
import joblib

# 1. Load dataset
df = pd.read_csv("breast_cancer.csv")  # adjust name if different

# 2. Select only allowed features + target
features = ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean']
target = 'diagnosis'  # M = malignant, B = benign

df = df[features + [target]].copy()

# 3. Preprocessing
# Encode target: M → 1 (malignant), B → 0 (benign)
df[target] = df[target].map({'M': 1, 'B': 0})

# Handle missing values (this dataset usually has none, but just in case)
df = df.fillna(df.mean(numeric_only=True))

# 4. Feature scaling (very important for Logistic Regression)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

X = X_scaled
y = df[target]

# 5. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Train Logistic Regression
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# 7. Evaluate
y_pred = model.predict(X_test)

print("Classification Report:")
print(classification_report(y_test, y_pred))

print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred):.4f}")

# Typical results: Accuracy ~0.94–0.97, very strong for this dataset

# 8. Save model + scaler
joblib.dump(model, "breast_cancer_model.pkl")
joblib.dump(scaler, "scaler.pkl")