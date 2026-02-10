import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle

# Load the dataset
df = pd.read_csv('diabetes.csv')

print("Dataset shape:", df.shape)
print("\nFirst few rows:")
print(df.head())

# Separate features and target
X = df.drop('Outcome', axis=1)
y = df['Outcome']

print("\nFeatures:", X.columns.tolist())
print("Target distribution:")
print(y.value_counts())

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train the model
print("\nTraining RandomForestClassifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10, min_samples_split=10)
model.fit(X_train_scaled, y_train)

# Make predictions
y_pred_train = model.predict(X_train_scaled)
y_pred_test = model.predict(X_test_scaled)

# Evaluate the model
print("\n" + "="*50)
print("MODEL PERFORMANCE")
print("="*50)

print("\nTraining Set Metrics:")
print(f"Accuracy:  {accuracy_score(y_train, y_pred_train):.4f}")
print(f"Precision: {precision_score(y_train, y_pred_train):.4f}")
print(f"Recall:    {recall_score(y_train, y_pred_train):.4f}")
print(f"F1-Score:  {f1_score(y_train, y_pred_train):.4f}")

print("\nTesting Set Metrics:")
test_accuracy = accuracy_score(y_test, y_pred_test)
print(f"Accuracy:  {test_accuracy:.4f}")
print(f"Precision: {precision_score(y_test, y_pred_test):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred_test):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred_test):.4f}")

print("\nConfusion Matrix (Test Set):")
print(confusion_matrix(y_test, y_pred_test))

# Feature importance
print("\nFeature Importance:")
for idx, importance in enumerate(model.feature_importances_):
    print(f"{X.columns[idx]}: {importance:.4f}")

# Save the model and scaler
print("\n" + "="*50)
print("Saving model and scaler...")
pickle.dump(model, open('diabetes_model.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))
print("✅ Model saved as diabetes_model.pkl")
print("✅ Scaler saved as scaler.pkl")
print("="*50)
