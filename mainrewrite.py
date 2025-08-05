import pandas as pd
import numpy as np
import math
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Step 1: Load the dataset from file
file_path = '/storage/emulated/0/Download/Cleveland data.csv'
df = pd.read_csv(file_path)

# Step 2: Check if the target column exists
if 'target' not in df.columns:
    raise ValueError("'target' column not found in your dataset.")

# Step 3: Separate the features (X) from the target labels (y)
X = df.drop('target', axis=1)
y = df['target']

# Step 4: Identify which columns are numerical and which are categorical
categorical = []
numerical = []

for col in X.columns:
    if X[col].dtype == 'object' or X[col].nunique() <= 10:
        categorical.append(col)
    else:
        numerical.append(col)

# Step 5: Build a preprocessor to scale numeric data and encode categorical data
preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), numerical),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical)
])

# Step 6: Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Step 7: Set up a machine learning pipeline with preprocessing and a classifier
pipeline = Pipeline(steps=[
    ('preprocessing', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Step 8: Train the model using the training data
print("Training the model...")
pipeline.fit(X_train, y_train)

# Step 9: Use the trained model to make predictions on the test data
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]  # Get probabilities for class 1

# Step 10: Show classification results
print("\nModel Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Step 11: Show regression-style evaluation metrics based on predicted probabilities
mse = mean_squared_error(y_test, y_proba)
mae = mean_absolute_error(y_test, y_proba)
rmse = math.sqrt(mse)
r2 = r2_score(y_test, y_proba)

print("Evaluation of prediction confidence (probabilities):")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R² Score: {r2:.4f}")

# Step 12: Ask the user to enter their own values for prediction
print("\nNow you can enter your information to check your risk level:")

user_input = {}

for col in X.columns:
    dtype = float if col in numerical else str
    try:
        val = input(f"Enter value for '{col}' ({'number' if dtype == float else 'category'}): ")
        user_input[col] = dtype(val)
    except:
        print(f"Invalid input for '{col}', using default value.")
        user_input[col] = 0 if dtype == float else "unknown"

user_df = pd.DataFrame([user_input])

# Step 13: Make a prediction based on the user's input
try:
    prediction = pipeline.predict(user_df)[0]
    confidence = pipeline.predict_proba(user_df)[0][prediction] * 100

    # Step 14: Show the prediction result
    if prediction == 1:
        print(f"\nHigh risk of heart disease detected. Confidence: {confidence:.2f}%")
    else:
        print(f"\nNo heart disease detected. Confidence: {confidence:.2f}%")
except Exception as e:
    print("An error occurred while making the prediction:", str(e))