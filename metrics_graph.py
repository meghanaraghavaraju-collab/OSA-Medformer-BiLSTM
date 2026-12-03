import json
import matplotlib.pyplot as plt


METRICS_JSON_PATH = "evaluation_metrics.json"


def main() -> None:
    with open(METRICS_JSON_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    values = [
        data["accuracy"],
        data["precision"],
        data["recall"],
        data["f1_score"],
        data["roc_auc"],
    ]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(metrics, values, color=["#397f77", "#4f9189", "#65a59d", "#2c6b64", "#24544f"])

    plt.ylim(0, 1.12)
    plt.ylabel("Score")
    plt.xlabel("Evaluation Metrics")
    plt.title(f"MedFormer-BiLSTM Test Performance ({data['input_features']} Features)")

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.4f}",
            ha="center",
            fontweight="bold",
        )

    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig("model_performance.png", dpi=300)
    plt.close()

    print("Performance graph saved as model_performance.png")


if __name__ == "__main__":
    main()
