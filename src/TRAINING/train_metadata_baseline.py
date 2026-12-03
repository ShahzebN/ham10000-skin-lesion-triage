import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def train_metadata_baseline():
    # 1. Locate paths relative to project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    train_csv = os.path.join(project_root, "data", "processed", "train_split.csv")
    val_csv = os.path.join(project_root, "data", "processed", "val_split.csv")

    print("Loading split CSVs for metadata baseline...")
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    # Define features and target
    categorical_features = ['sex', 'localization']
    numeric_features = ['age']
    target_column = 'dx'

    X_train = train_df[categorical_features + numeric_features]
    y_train = train_df[target_column]

    X_val = val_df[categorical_features + numeric_features]
    y_val = val_df[target_column]

    # 2. Build Preprocessing Pipelines (Learned STRICTLY from Training Data - Task C.iii)
    # Numeric pipeline: Impute missing values with median, then scale
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical pipeline: Impute missing with 'missing', then one-hot encode (ignoring unknown categories safely)
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Combine transformers into a ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    # 3. Combine Preprocessor and Classifier into a single Scikit-Learn Pipeline
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    # 4. Train on Training Data ONLY
    print("Training metadata baseline model...")
    model.fit(X_train, y_train)

    # 5. Evaluate on Validation Data
    y_pred = model.predict(X_val)
    val_acc = accuracy_score(y_val, y_pred)

    print(f"\n[SUCCESS] Metadata Baseline Validation Accuracy: {val_acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, zero_division=0))

    # 6. Save Model
    import joblib
    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "metadata_baseline_rf.pkl")
    joblib.dump(model, model_path)
    print(f"Metadata baseline model saved to {model_path}!")


if __name__ == "__main__":
    train_metadata_baseline()