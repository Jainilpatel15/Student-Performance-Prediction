import pandas as pd
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

# -------------------------------
# 1. Load Dataset
# -------------------------------
data = pd.read_csv("Student_Performance.csv")

print("📊 Columns in dataset:", data.columns)

# -------------------------------
# 2. Data Cleaning
# -------------------------------
# Agar student_id ho to drop karo
if "student_id" in data.columns:
    data = data.drop("student_id", axis=1)

# -------------------------------
# 3. Target Define
# -------------------------------
target_column = "overall_score"

# Check karo target exist karta hai ya nahi
if target_column not in data.columns:
    raise Exception(f"❌ Target column '{target_column}' not found in dataset")

# -------------------------------
# 4. Features & Labels
# -------------------------------
X = data.drop(target_column, axis=1)
y = data[target_column]

# -------------------------------
# 5. Encoding (categorical → numeric)
# -------------------------------
X = pd.get_dummies(X, drop_first=True)

# -------------------------------
# 6. Feature Columns Save
# -------------------------------
# Convert to regular strings to avoid StringDtype issues
feature_columns = [str(col) for col in X.columns]

# -------------------------------
# 7. Split Data for Evaluation
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# -------------------------------
# 8. Train Model for Evaluation
# -------------------------------
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# -------------------------------
# 9. Evaluate Model
# -------------------------------
y_pred = model.predict(X_test)

r2_value = float(r2_score(y_test, y_pred))
mae_value = float(mean_absolute_error(y_test, y_pred))
rmse_value = float(mean_squared_error(y_test, y_pred) ** 0.5)
accuracy_percent = max(0.0, min(100.0, r2_value * 100.0))

metrics_payload = {
    "model": "RandomForestRegressor",
    "dataset": "Student_Performance.csv",
    "samples": int(len(y_test)),
    "metrics": {
        "accuracy_percent": round(accuracy_percent, 2),
        "r2_score": round(r2_value, 4),
        "mae": round(mae_value, 4),
        "rmse": round(rmse_value, 4),
    },
    "notes": "Metrics are calculated on a holdout test split (20%).",
}

# -------------------------------
# 10. Refit on Full Data
# -------------------------------
model.fit(X, y)

# -------------------------------
# 11. Save Model + Features + Metrics
# -------------------------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(feature_columns, open("features.pkl", "wb"))
with open("model_metrics.json", "w", encoding="utf-8") as metrics_file:
    json.dump(metrics_payload, metrics_file, indent=2)

print("✅ Model trained & saved successfully!")
print("📁 Files created: model.pkl, features.pkl, model_metrics.json")
print(f"📈 Accuracy (R2%): {metrics_payload['metrics']['accuracy_percent']}")