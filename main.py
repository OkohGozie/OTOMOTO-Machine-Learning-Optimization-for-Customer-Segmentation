
# Otomoto ANN Optimization for Marketing Segmentation

# Step 1: Importing Required Packages
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import SGD, Adam, RMSprop


# Step 2: Load Dataset

df = pd.read_csv("teleconnect.csv")

print(df.head())

# Step 3: Exploratory Data Analysis (EDA)
# Understanding the dataset before training improves
# segmentation quality.
print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nChurn Distribution:")
print(df['Churn'].value_counts())

# Visualize Customer Churn Distribution
df['Churn'].value_counts().plot(kind='bar', color=['steelblue', 'salmon'])
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Step 4: Data Preprocessing
# Cleaning and preparing data improves ANN performance
# and stability.

# Convert TotalCharges to numeric (some entries may be blank strings)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Fill missing TotalCharges with median value
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

# Encode target variable: Yes -> 1, No -> 0
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# Drop customerID as it is not a useful feature
if 'customerID' in df.columns:
    df = df.drop('customerID', axis=1)

# Separate features and target
X = df.drop('Churn', axis=1)
y = df['Churn']

# Identify categorical and numeric columns
categorical_cols = X.select_dtypes(include='object').columns.tolist()
numeric_cols = X.select_dtypes(exclude='object').columns.tolist()

print("\nCategorical Columns:", categorical_cols)
print("Numeric Columns:", numeric_cols)

# Step 5: Encode Categorical Variables and Feature Scaling
# Using a ColumnTransformer Pipeline for clean preprocessing

# Numeric pipeline: impute missing values + scale
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical pipeline: impute missing + one-hot encode
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine both pipelines
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_cols),
    ('cat', categorical_transformer, categorical_cols)
])

# Apply preprocessing
X_processed = preprocessor.fit_transform(X)

print("\nProcessed Feature Shape:", X_processed.shape)

# Step 6: Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X_processed,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Set Size:", X_train.shape)
print("Test Set Size:", X_test.shape)

# Input dimension for ANN
input_dim = X_train.shape[1]

# Step 7: Recreate the Baseline ANN Model (Original Model)
# This is the existing model before optimization.

print("\n--- Baseline Model (Before Optimization) ---")

baseline_model = Sequential()
baseline_model.add(Input(shape=(input_dim,)))
baseline_model.add(Dense(32, activation='relu'))
baseline_model.add(Dense(1, activation='sigmoid'))

baseline_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

baseline_model.summary()

baseline_history = baseline_model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

baseline_loss, baseline_accuracy = baseline_model.evaluate(X_test, y_test)
print(f"\nBaseline Model Accuracy: {baseline_accuracy:.4f}")
print(f"Baseline Model Loss: {baseline_loss:.4f}")

# Step 8: Build the Optimized ANN Model
# Added an extra Dense layer and Dropout for regularization.
# Three optimizers will be compared: SGD, RMSprop, Adam.

def build_model(optimizer):
    model = Sequential()
    model.add(Input(shape=(input_dim,)))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

# Step 9: Apply and Compare Optimization Algorithms
# SGD, RMSprop, and Adam are applied to the optimized model.

optimizers = {
    "SGD":      SGD(learning_rate=0.01),
    "RMSprop":  RMSprop(learning_rate=0.001),
    "Adam":     Adam(learning_rate=0.001)
}

results = {}

for name, optimizer in optimizers.items():
    print(f"\n{'='*40}")
    print(f"Training with {name} Optimizer")
    print(f"{'='*40}")

    model = build_model(optimizer)

    history = model.fit(
        X_train,
        y_train,
        epochs=20,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

    y_pred = model.predict(X_test)
    y_pred = (y_pred > 0.5).astype(int)

    precision = precision_score(y_test, y_pred)
    recall    = recall_score(y_test, y_pred)
    f1        = f1_score(y_test, y_pred)

    results[name] = {
        'Accuracy':  accuracy,
        'Precision': precision,
        'Recall':    recall,
        'F1-Score':  f1,
        'Loss':      loss,
        'History':   history
    }

    print(f"\nClassification Report for {name}:")
    print(classification_report(y_test, y_pred))


# Step 10: Evaluate and Visualize Results
# --- Optimizer Performance Comparison (Accuracy) ---
optimizer_names = list(results.keys())
accuracies  = [results[opt]['Accuracy']  for opt in optimizer_names]
precisions  = [results[opt]['Precision'] for opt in optimizer_names]
recalls     = [results[opt]['Recall']    for opt in optimizer_names]
f1_scores   = [results[opt]['F1-Score']  for opt in optimizer_names]

x = np.arange(len(optimizer_names))
width = 0.2

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(x - 1.5*width, accuracies,  width, label='Accuracy',  color='steelblue')
ax.bar(x - 0.5*width, precisions,  width, label='Precision', color='salmon')
ax.bar(x + 0.5*width, recalls,     width, label='Recall',    color='mediumseagreen')
ax.bar(x + 1.5*width, f1_scores,   width, label='F1-Score',  color='mediumpurple')

ax.set_xlabel('Optimization Algorithm')
ax.set_ylabel('Score')
ax.set_title('Optimizer Performance Comparison')
ax.set_xticks(x)
ax.set_xticklabels(optimizer_names)
ax.legend()
ax.set_ylim(0, 1.1)
plt.tight_layout()
plt.show()

# --- Training Accuracy Curves per Optimizer ---
plt.figure(figsize=(12, 4))
for i, name in enumerate(optimizer_names):
    plt.subplot(1, 3, i + 1)
    plt.plot(results[name]['History'].history['accuracy'],     label='Train Accuracy')
    plt.plot(results[name]['History'].history['val_accuracy'], label='Val Accuracy')
    plt.title(f"{name} - Accuracy over Epochs")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
plt.tight_layout()
plt.show()

# --- Confusion Matrix for each Optimizer ---
for name, optimizer in optimizers.items():
    model = build_model(optimizer)
    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)
    y_pred = (model.predict(X_test) > 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

# --- Summary Results Table ---
print("\n" + "="*55)
print("         FINAL RESULTS SUMMARY")
print("="*55)
print(f"{'Optimizer':<12} {'Accuracy':>10} {'Precision':>10} {'Recall':>8} {'F1-Score':>10} {'Loss':>8}")
print("-"*55)
for name in optimizer_names:
    r = results[name]
    print(f"{name:<12} {r['Accuracy']:>10.4f} {r['Precision']:>10.4f} {r['Recall']:>8.4f} {r['F1-Score']:>10.4f} {r['Loss']:>8.4f}")
print("="*55)

# Baseline comparison
print(f"\nBaseline Model  Accuracy: {baseline_accuracy:.4f}  Loss: {baseline_loss:.4f}")