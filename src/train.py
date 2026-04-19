# ==============================
# 1. Import Libraries
# ==============================
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ==============================
# 2. Create models folder
# ==============================
os.makedirs("models", exist_ok=True)

# ==============================
# 3. Load Dataset
# ==============================
df = pd.read_csv("data/titanic.csv")

print("🔹 Columns in dataset:")
print(df.columns)

# ==============================
# 4. Data Cleaning
# ==============================
# Fill missing Age
if "Age" in df.columns:
    df["Age"].fillna(df["Age"].median(), inplace=True)

# ==============================
# 5. Encoding
# ==============================
le = LabelEncoder()

if "Sex" in df.columns:
    df["Sex"] = le.fit_transform(df["Sex"])

# ==============================
# 6. Feature Selection
# ==============================
features = ["Pclass", "Sex", "Age", "Fare"]

X = df[features]
y = df["Survived"]

# ==============================
# 7. Train-Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 8. Model Training
# ==============================
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# ==============================
# 9. Evaluation
# ==============================
y_pred = model.predict(X_test)

print("\n🔹 Accuracy:", accuracy_score(y_test, y_pred))
print("\n🔹 Classification Report:\n", classification_report(y_test, y_pred))

# ==============================
# 10. Save Model
# ==============================
joblib.dump(model, "models/model.pkl")

print("\n✅ Model trained and saved successfully!")