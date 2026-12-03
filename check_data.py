import os
import pandas as pd


FILE_PATH = "data/psg_dataset.csv"
EXTERNAL_XLSX_PATH = os.path.join(
    os.path.expanduser("~"),
    "Downloads",
    "PSG_Dataset_1500_Persons.xlsx",
)

METADATA_AND_TARGET = ["subject_id", "study_type", "osa_status"]
EXCLUDED_DIAGNOSTIC_FEATURES = [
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
EXCLUDED_DESATURATION_FEATURES = [
    "desaturation_total",
    "desaturation_index",
    "desaturation_index_rem",
    "desaturation_index_nrem",
]


def classify_ahi_severity(ahi: float) -> str:
    """Return AASM severity tier from AHI (events/hour)."""
    if ahi < 5.0:
        return "Normal (<5)"
    if ahi < 15.0:
        return "Mild (5-14.9)"
    if ahi < 30.0:
        return "Moderate (15-29.9)"
    return "Severe (>=30)"


def main() -> None:
    df = pd.read_csv(FILE_PATH)

    print("=== Primary Training Dataset Validation (data/psg_dataset.csv) ===")
    print("Dataset Shape:", df.shape)
    print("Unique subject_id count:", df["subject_id"].nunique())
    print("Duplicate rows:", int(df.duplicated().sum()))
    print("Duplicate subject_ids:", int(df["subject_id"].duplicated().sum()))
    print("Missing Values (total):", int(df.isnull().sum().sum()))

    print("\nOSA / Normal Distribution:")
    print(df["osa_status"].value_counts(dropna=False).to_string())

    print("\nAHI >= 5.0 vs osa_status Crosstab:")
    print(pd.crosstab(df["ahi_tst"] >= 5.0, df["osa_status"]))

    severity = df["ahi_tst"].apply(classify_ahi_severity)
    print("\nAASM AHI Severity Distribution:")
    print(severity.value_counts().to_string())

    spo2_inversions = int((df["spo2_min_tst"] > df["spo2_mean_tst"]).sum())
    apnea_mismatch = int(
        (
            df["apnea_total_count"]
            != (
                df["apnea_central_count"]
                + df["apnea_obstructive_count"]
                + df["apnea_mixed_count"]
            )
        ).sum()
    )
    print("\nData Quality Checks (CSV):")
    print("  spo2_min_tst > spo2_mean_tst rows:", spo2_inversions)
    print("  apnea_total_count sum mismatch rows:", apnea_mismatch)

    excluded_all = set(
        METADATA_AND_TARGET
        + EXCLUDED_DIAGNOSTIC_FEATURES
        + EXCLUDED_DESATURATION_FEATURES
    )
    safe_features = [c for c in df.columns if c not in excluded_all]
    print("\nFeature Partition Summary:")
    print("  Total CSV columns:", len(df.columns))
    print("  Metadata & target columns:", len(METADATA_AND_TARGET))
    print("  Excluded diagnostic features:", len(EXCLUDED_DIAGNOSTIC_FEATURES))
    print("  Excluded desaturation features:", len(EXCLUDED_DESATURATION_FEATURES))
    print("  Safe model input features:", len(safe_features))

    if os.path.exists(EXTERNAL_XLSX_PATH):
        xl_raw = pd.read_excel(EXTERNAL_XLSX_PATH)
        has_label = "osa_status" in xl_raw["metric"].values
        ahi_rows = xl_raw[xl_raw["metric"] == "ahi_tst"]
        ahi_vals = pd.to_numeric(ahi_rows["value"], errors="coerce")
        spo2_rows = xl_raw[xl_raw["metric"].str.startswith("spo2_", na=False)]
        spo2_vals = pd.to_numeric(spo2_rows["value"], errors="coerce")
        print("\n=== External File Check (PSG_Dataset_1500_Persons.xlsx) ===")
        print("Raw shape:", xl_raw.shape)
        print("Contains osa_status label:", has_label)
        print("Subjects with ahi_tst < 5.0 (Normal):", int((ahi_vals < 5.0).sum()))
        print("SpO2 values > 100%:", int((spo2_vals > 100.0).sum()))
        print("Status: Excluded from model training; preserved untouched.")


if __name__ == "__main__":
    main()
