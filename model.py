import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import mlflow
import mlflow.sklearn

# ----------------------------
# Load Dataset
# ----------------------------
data = pd.read_csv("data/user_behavior_data.csv")  # make sure path is correct

X = data.drop("label", axis=1)
y = data["label"]

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------
# Set MLflow Experiment
# ----------------------------
mlflow.set_experiment("suspicious_login_detection")

with mlflow.start_run():  # Start MLflow tracking run

    # ----------------------------
    # Model Training
    # ----------------------------
    model = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
    model.fit(X_train, y_train)

    # ----------------------------
    # Model Evaluation
    # ----------------------------
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    conf_matrix = confusion_matrix(y_test, predictions)
    class_report = classification_report(y_test, predictions)

    print("Accuracy:", acc)
    print("Confusion Matrix:\n", conf_matrix)
    print("Classification Report:\n", class_report)

    # ----------------------------
    # MLflow Logging
    # ----------------------------
    mlflow.log_param("model_type", "RandomForest")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", None)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_artifact("data/user_behavior_data.csv")  # log dataset used

    # Log the trained model
    mlflow.sklearn.log_model(model, "suspicious_login_model")

    # ----------------------------
    # Example Predictions
    # ----------------------------
    example_sessions = [
        [9, 151, 180, 14],  # likely attack
        [1, 11, 23, 1]      # likely normal
    ]

    for idx, session in enumerate(example_sessions, start=1):
        pred = model.predict([session])
        print(f"Prediction for example session {idx}: {'Attack' if pred[0] == 1 else 'Normal'}")

    print("MLflow tracking complete. Open MLflow UI at http://localhost:5000 to view details.")
