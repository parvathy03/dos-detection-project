# model_training.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# Create trained_model directory if it doesn't exist
os.makedirs('trained_model', exist_ok=True)

# 1. Load the Dataset
print("Loading dataset...")
filename = 'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv' # UPDATE THIS NAME
try:
    df = pd.read_csv(filename, encoding='utf-8')
except UnicodeDecodeError:
    try:
        df = pd.read_csv(filename, encoding='latin-1')
    except UnicodeDecodeError:
        df = pd.read_csv(filename, encoding='ISO-8859-1')

# Clean column names by stripping whitespace
df.columns = df.columns.str.strip()

# 2. Preliminary Data Exploration
print("Dataset shape:", df.shape)
print("\nColumn names:\n", df.columns)
print("\nLabel value counts:\n", df['Label'].value_counts())

# 3. Data Preprocessing
# Drop rows with infinite or NaN values
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# For this example, we focus only on Benign and DoS traffic. Filter other attacks out.
df = df[df['Label'].str.contains('Benign|DDoS', na=False)]

# Encode labels: Benign -> 0, DDoS -> 1
label_encoder = LabelEncoder()
df['Label'] = label_encoder.fit_transform(df['Label'])
# 0 = Benign, 1 = DDoS

# Separate features (X) and target (y)
X = df.drop('Label', axis=1)
y = df['Label']

# Handle non-numeric columns by dropping them for simplicity
X_numeric = X.select_dtypes(include=[np.number])

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_numeric, y, test_size=0.3, random_state=42, stratify=y)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining set size: {X_train_scaled.shape}")
print(f"Testing set size: {X_test_scaled.shape}")

# 4. Train the Model
print("\nTraining Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42, verbose=1, n_jobs=-1)
model.fit(X_train_scaled, y_train)

# 5. Evaluate the Model
print("\nEvaluating model...")
y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Create and plot a confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Benign', 'DDoS'], yticklabels=['Benign', 'DDoS'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix - DoS Detection')
plt.savefig('model_performance.png') # Save the plot for your PPT
plt.show()

# 6. Save the Model and Scaler for the Dashboard
print("\nSaving model and scaler...")
joblib.dump(model, 'trained_model/dos_model.joblib')
joblib.dump(scaler, 'trained_model/scaler.joblib')

# Save the feature names for the web app
feature_names = X_numeric.columns.tolist()
print(f"\nNumber of features: {len(feature_names)}")
print("First 10 features:", feature_names[:10])
# 6. Save the Model and Scaler for the Dashboard
print("\nSaving model and scaler...")
joblib.dump(model, 'trained_model/dos_model.joblib')
joblib.dump(scaler, 'trained_model/scaler.joblib')

# Save the feature names for the web app (ADD THIS LINE)
joblib.dump(X_numeric.columns.tolist(), 'trained_model/feature_names.joblib')

print(f"\nNumber of features: {len(X_numeric.columns)}")
print("First 10 features:", X_numeric.columns.tolist()[:10])

print("Model training complete! Files saved to 'trained_model/' directory.")