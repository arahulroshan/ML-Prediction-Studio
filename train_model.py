
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Generate sample student data
np.random.seed(42)

n = 1000

data = pd.DataFrame({
    "study_hours": np.random.uniform(1, 10, n),
    "attendance": np.random.uniform(40, 100, n),
    "previous_marks": np.random.uniform(30, 100, n),
    "assignment_score": np.random.uniform(30, 100, n),
    "sleep_hours": np.random.uniform(4, 10, n)
})

# Calculate sample exam scores
noise = np.random.normal(0, 5, n)

data["exam_score"] = (
    data["study_hours"] * 3
    + data["attendance"] * 0.15
    + data["previous_marks"] * 0.35
    + data["assignment_score"] * 0.15
    + data["sleep_hours"] * 1.2
    + noise
).clip(0, 100)

# Separate features and target
X = data.drop("exam_score", axis=1)
y = data["exam_score"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest model
model = RandomForestRegressor(
    n_estimators=150,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

# Save model
joblib.dump({
    "model": model,
    "feature_names": list(X.columns),
    "mae": mae,
    "r2": r2
}, "model.pkl")

print("Model trained successfully!")
print("MAE:", round(mae, 2))
print("R2 Score:", round(r2, 2))
print("Model saved as model.pkl")
