import pickle
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


FILE_PATH = "data/psg_dataset.csv"
RANDOM_SEED = 42

METADATA_AND_TARGET_COLUMNS = [
    "osa_status",
    "subject_id",
    "study_type",
]

# 15 direct respiratory diagnostic features tied to AHI / RDI / event counts
DIAGNOSTIC_RESPIRATORY_COLUMNS = [
    "apnea_central_count",
    "apnea_obstructive_count",
    "apnea_mixed_count",
    "apnea_total_count",
    "hypopnea_count",
    "apnea_hypopnea_count",
    "rera_count",
    "ahi_tst",
    "ahi_rem",
    "ahi_nrem",
    "rdi_tst",
    "rdi_rem",
    "rdi_nrem",
    "apnea_index",
    "hypopnea_index",
]

# 4 oximetry desaturation event-rate / count features excluded in the conservative 55-feature set
DESATURATION_COLUMNS = [
    "desaturation_total",
    "desaturation_index",
    "desaturation_index_rem",
    "desaturation_index_nrem",
]

CLINICAL_ONLY_COLUMNS = DIAGNOSTIC_RESPIRATORY_COLUMNS + DESATURATION_COLUMNS


def main() -> None:
    """Run leakage-free dataset splitting and train-only preprocessing."""
    df = pd.read_csv(FILE_PATH)

    if df["subject_id"].duplicated().any():
        raise ValueError("Duplicate subject_id detected in dataset.")

    missing_clinical = [c for c in CLINICAL_ONLY_COLUMNS if c not in df.columns]
    if missing_clinical:
        raise ValueError(f"Expected clinical columns missing from CSV: {missing_clinical}")

    subject_ids = df["subject_id"].astype(str).str.strip().to_numpy()
    y_raw = df["osa_status"].astype(str).str.strip().to_numpy()

    columns_to_exclude = METADATA_AND_TARGET_COLUMNS + CLINICAL_ONLY_COLUMNS
    X = df.drop(columns=columns_to_exclude).copy()

    if X.shape[1] != 55:
        raise ValueError(f"Expected 55 safe input features, got {X.shape[1]}")

    overlap_excluded = set(X.columns) & set(columns_to_exclude)
    if overlap_excluded:
        raise ValueError(f"Excluded columns leaked into X: {sorted(overlap_excluded)}")

    # 1. Stratified split BEFORE fitting any imputer, encoder, or scaler
    (
        X_train_df,
        X_temp_df,
        y_train_raw,
        y_temp_raw,
        subj_train,
        subj_temp,
    ) = train_test_split(
        X,
        y_raw,
        subject_ids,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=y_raw,
    )

    (
        X_val_df,
        X_test_df,
        y_val_raw,
        y_test_raw,
        subj_val,
        subj_test,
    ) = train_test_split(
        X_temp_df,
        y_temp_raw,
        subj_temp,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=y_temp_raw,
    )

    # Verify zero subject overlap across splits
    set_train, set_val, set_test = set(subj_train), set(subj_val), set(subj_test)
    if (set_train & set_val) or (set_train & set_test) or (set_val & set_test):
        raise AssertionError("Subject overlap detected across train/val/test splits!")

    # 2. Fit categorical encoders ONLY on training data
    encoders = {}
    categorical_columns = list(
        X_train_df.select_dtypes(include=["object", "string", "category"]).columns
    )

    X_train_df = X_train_df.copy()
    X_val_df = X_val_df.copy()
    X_test_df = X_test_df.copy()

    for column in categorical_columns:
        encoder = LabelEncoder()
        X_train_df[column] = encoder.fit_transform(
            X_train_df[column].astype(str).str.strip()
        )
        X_val_df[column] = encoder.transform(
            X_val_df[column].astype(str).str.strip()
        )
        X_test_df[column] = encoder.transform(
            X_test_df[column].astype(str).str.strip()
        )
        encoders[column] = encoder

    # 3. Coerce numeric types and fit median imputer ONLY on training data
    X_train_num = X_train_df.apply(pd.to_numeric, errors="coerce")
    X_val_num = X_val_df.apply(pd.to_numeric, errors="coerce")
    X_test_num = X_test_df.apply(pd.to_numeric, errors="coerce")

    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train_num)
    X_val_imputed = imputer.transform(X_val_num)
    X_test_imputed = imputer.transform(X_test_num)

    # 4. Fit target encoder ONLY on training labels
    target_encoder = LabelEncoder()
    y_train = target_encoder.fit_transform(y_train_raw)
    y_val = target_encoder.transform(y_val_raw)
    y_test = target_encoder.transform(y_test_raw)

    # 5. Fit StandardScaler ONLY on training features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_imputed)
    X_val = scaler.transform(X_val_imputed)
    X_test = scaler.transform(X_test_imputed)

    # 6. Persist split arrays, subject traceability arrays, and fitted preprocessing objects
    np.save("X_train.npy", X_train)
    np.save("X_val.npy", X_val)
    np.save("X_test.npy", X_test)
    np.save("y_train.npy", y_train)
    np.save("y_val.npy", y_val)
    np.save("y_test.npy", y_test)
    np.save("subject_ids_train.npy", subj_train)
    np.save("subject_ids_val.npy", subj_val)
    np.save("subject_ids_test.npy", subj_test)

    with open("scaler.pkl", "wb") as file:
        pickle.dump(scaler, file)

    with open("encoders.pkl", "wb") as file:
        pickle.dump(encoders, file)

    with open("imputer.pkl", "wb") as file:
        pickle.dump(imputer, file)

    with open("target_encoder.pkl", "wb") as file:
        pickle.dump(target_encoder, file)

    with open("feature_columns.pkl", "wb") as file:
        pickle.dump(list(X.columns), file)

    with open("clinical_columns.pkl", "wb") as file:
        pickle.dump(CLINICAL_ONLY_COLUMNS, file)

    def label_counts(y_arr: np.ndarray) -> dict:
        labels = target_encoder.inverse_transform(y_arr)
        vals, cnts = np.unique(labels, return_counts=True)
        return dict(zip(vals.tolist(), cnts.tolist()))

    print("Leakage-free preprocessing completed!")
    print(f"Random Seed: {RANDOM_SEED}")
    print(f"Training shape:   {X_train.shape}, labels: {label_counts(y_train)}")
    print(f"Validation shape: {X_val.shape}, labels: {label_counts(y_val)}")
    print(f"Testing shape:    {X_test.shape}, labels: {label_counts(y_test)}")
    print(f"Target encoding:  {dict(zip(target_encoder.classes_.tolist(), range(len(target_encoder.classes_))))}")
    print(f"Features count:   {len(X.columns)} (excluded {len(CLINICAL_ONLY_COLUMNS)} clinical/diagnostic columns)")
    print(f"Subject overlap:  train&val={len(set_train & set_val)}, train&test={len(set_train & set_test)}, val&test={len(set_val & set_test)}")
    print(f"Scaler fitted on: {scaler.n_samples_seen_} training samples, {scaler.n_features_in_} features")
    print(f"Imputer fitted on:{len(imputer.statistics_)} training features")
    print("Saved: X_*.npy, y_*.npy, subject_ids_*.npy, scaler.pkl, encoders.pkl, imputer.pkl, target_encoder.pkl, feature_columns.pkl, clinical_columns.pkl")


if __name__ == "__main__":
    main()
