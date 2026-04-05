import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# Path to dataset
csv_path = "data/user_behavior_data.csv"
#csv_path = "../data/user_behavior_data.csv"

# Check if file exists
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Dataset not found! Make sure {csv_path} exists.")



# Load dataset
data = pd.read_csv("data/user_behavior_data.csv")

# Preview data (optional)
print(data.head())

# Define features (X) and target (y)
X = data.drop("label", axis=1)
y = data["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling (optional but often beneficial)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# Test model
predictions = model.predict(X_test_scaled)

# Evaluation
print("Accuracy:", accuracy_score(y_test, predictions))
print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))
print("Classification Report:\n", classification_report(y_test, predictions))

# Make a prediction example
new_session = [[5, 12, 3, 1]]  # Example feature vector
new_session_scaled = scaler.transform(new_session)
prediction = model.predict(new_session_scaled)

print("Prediction for example session:", "Suspicious" if prediction[0] == 1 else "Normal")
