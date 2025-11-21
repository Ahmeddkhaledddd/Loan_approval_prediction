import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.svm import SVC
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

from imblearn.over_sampling import SMOTE  

# Load dataset
df = pd.read_csv("loan_approval_dataset.csv")
# Clean column names
df.columns = df.columns.str.strip()
# Drop ID column
df.drop(columns=["loan_id"], inplace=True)
df.fillna(method='ffill', inplace=True)
# Encode categorical variables
categorical_cols = ['education', 'self_employed', 'loan_status']
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
# Features and target
X = df.drop(columns=["loan_status"])
y = df["loan_status"]
# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, stratify=y, random_state=42)
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)
models = {
    "Logistic Regression (C=1)": LogisticRegression(
        class_weight='balanced',
        penalty='l2',
        C=1,
        solver='liblinear',
        max_iter=1000
    ),
    "SVM (C=1)": SVC(
        class_weight='balanced',
        C=1
    ),
    "Perceptron (alpha=0.002)": Perceptron(
        class_weight='balanced',
        penalty='l2',
        alpha=0.002,
        max_iter=1000
    )
}
# Train and evaluate all models
for name, model in models.items():
    print(f"\n{'='*20} {name} {'='*20}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Precision, Recall, F1
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {name}')
    plt.tight_layout()
    plt.show()
