import json
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from model import OSA_Model


CHECKPOINT_PATH = "osa_medformer_bilstm.pth"
METRICS_JSON_PATH = "evaluation_metrics.json"
RESULTS_TXT_PATH = "evaluation_results.txt"


def main() -> None:
    X_test_np = np.load("X_test.npy")
    y_test_np = np.load("y_test.npy")

    input_features = int(X_test_np.shape[1])
    X_test = torch.tensor(X_test_np, dtype=torch.float32)

    model = OSA_Model(input_features=input_features)
    model.load_state_dict(
        torch.load(
            CHECKPOINT_PATH,
            map_location=torch.device("cpu"),
            weights_only=True,
        )
    )
    model.eval()

    with torch.no_grad():
        logits = model(X_test)
        probabilities = torch.sigmoid(logits).numpy().flatten()
        predictions = (probabilities >= 0.5).astype(int)

    y_true = y_test_np.flatten().astype(int)

    accuracy = float(accuracy_score(y_true, predictions))
    precision = float(precision_score(y_true, predictions, zero_division=0))
    recall = float(recall_score(y_true, predictions, zero_division=0))
    f1 = float(f1_score(y_true, predictions, zero_division=0))
    roc_auc = float(roc_auc_score(y_true, probabilities))
    cm = confusion_matrix(y_true, predictions)
    fpr, tpr, thresholds = roc_curve(y_true, probabilities)
    report_text = classification_report(
        y_true,
        predictions,
        target_names=["Normal", "OSA"],
        digits=4,
    )

    print("\nModel Evaluation Results (Test Set)")
    print("-----------------------------------")
    print(f"Input Features : {input_features}")
    print(f"Test Samples   : {len(y_true)}")
    print(f"Accuracy       : {accuracy:.4f}")
    print(f"Precision      : {precision:.4f}")
    print(f"Recall         : {recall:.4f}")
    print(f"F1-Score       : {f1:.4f}")
    print(f"ROC-AUC        : {roc_auc:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(report_text)

    # 1. Annotated Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "OSA"],
        yticklabels=["Normal", "OSA"],
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title(f"MedFormer-BiLSTM Confusion Matrix ({input_features} Features)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.close()

    # 2. ROC Curve
    plt.figure(figsize=(6.5, 5.5))
    plt.plot(fpr, tpr, color="#2f766d", linewidth=2, label=f"MedFormer-BiLSTM (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="#99a8a6", linestyle="--", linewidth=1.2, label="Random Baseline")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.02])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - Test Set ({input_features} Features)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=300)
    plt.close()

    # 3. Text & JSON Evaluation Artifacts
    scientific_note = (
        "Scientific Note: data/psg_dataset.csv appears to be a synthetic dataset; "
        "excluded 19 AHI/RDI/apnea/hypopnea/desaturation columns from model inputs. "
        "Test metrics reflect performance on this synthetic dataset and do not establish clinical validity."
    )

    with open(RESULTS_TXT_PATH, "w", encoding="utf-8") as file:
        file.write("MedFormer-BiLSTM Evaluation Results (55 Leakage-Free Features)\n")
        file.write("-------------------------------------------------------------\n")
        file.write(f"Test Samples : {len(y_true)}\n")
        file.write(f"Features     : {input_features}\n")
        file.write(f"Accuracy     : {accuracy:.4f}\n")
        file.write(f"Precision    : {precision:.4f}\n")
        file.write(f"Recall       : {recall:.4f}\n")
        file.write(f"F1-Score     : {f1:.4f}\n")
        file.write(f"ROC-AUC      : {roc_auc:.4f}\n")
        file.write("\nConfusion Matrix (rows=Actual [Normal, OSA], cols=Predicted):\n")
        file.write(str(cm) + "\n")
        file.write("\nClassification Report:\n")
        file.write(report_text + "\n")
        file.write(scientific_note + "\n")

    metrics_payload = {
        "model_name": "MedFormer-BiLSTM",
        "input_features": input_features,
        "test_samples": int(len(y_true)),
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1_score": round(f1, 6),
        "roc_auc": round(roc_auc, 6),
        "confusion_matrix": cm.tolist(),
        "labels": ["Normal", "OSA"],
        "roc_curve": {
            "fpr": [round(float(v), 6) for v in fpr],
            "tpr": [round(float(v), 6) for v in tpr],
        },
        "scientific_note": scientific_note,
    }
    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, indent=2)

    print("\nSaved evaluation artifacts:")
    print(f"  {RESULTS_TXT_PATH}")
    print(f"  {METRICS_JSON_PATH}")
    print("  confusion_matrix.png")
    print("  roc_curve.png")


if __name__ == "__main__":
    main()

