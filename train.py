import json
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from model import OSA_Model


SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 80
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 12
SCHEDULER_PATIENCE = 4
CHECKPOINT_PATH = "osa_medformer_bilstm.pth"
METADATA_PATH = "model_metadata.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_np = np.load("X_train.npy")
    X_val_np = np.load("X_val.npy")
    y_train_np = np.load("y_train.npy")
    y_val_np = np.load("y_val.npy")

    input_features = int(X_train_np.shape[1])
    if input_features != 55:
        raise ValueError(
            f"Expected 55 leakage-free features in X_train.npy, found {input_features}"
        )

    X_train = torch.tensor(X_train_np, dtype=torch.float32)
    X_val = torch.tensor(X_val_np, dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.float32).unsqueeze(1)
    y_val = torch.tensor(y_val_np, dtype=torch.float32).unsqueeze(1)

    train_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_generator,
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = OSA_Model(input_features=input_features).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=SCHEDULER_PATIENCE,
        min_lr=1e-5,
    )

    train_losses = []
    val_losses = []
    val_accuracies = []
    val_aucs = []
    learning_rates = []

    best_val_loss = float("inf")
    best_epoch = 0
    best_val_acc = 0.0
    best_val_auc = 0.0
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_len = X_batch.size(0)
            train_loss_sum += loss.item() * batch_len
            train_samples += batch_len

        model.eval()
        val_loss_sum = 0.0
        val_samples = 0
        val_probs_list = []
        val_targets_list = []

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                loss = criterion(logits, y_batch)

                batch_len = X_batch.size(0)
                val_loss_sum += loss.item() * batch_len
                val_samples += batch_len

                probs = torch.sigmoid(logits).cpu().numpy().flatten()
                val_probs_list.append(probs)
                val_targets_list.append(y_batch.cpu().numpy().flatten())

        train_loss = train_loss_sum / train_samples
        val_loss = val_loss_sum / val_samples
        val_probs = np.concatenate(val_probs_list)
        val_targets = np.concatenate(val_targets_list)
        val_preds = (val_probs >= 0.5).astype(int)

        val_acc = float(accuracy_score(val_targets, val_preds))
        val_auc = float(roc_auc_score(val_targets, val_probs))
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_losses.append(round(train_loss, 6))
        val_losses.append(round(val_loss, 6))
        val_accuracies.append(round(val_acc, 6))
        val_aucs.append(round(val_auc, 6))
        learning_rates.append(current_lr)

        scheduler.step(val_loss)

        print(
            f"Epoch [{epoch:02d}/{MAX_EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Val AUC: {val_auc:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            best_val_acc = val_acc
            best_val_auc = val_auc
            epochs_without_improvement = 0
            torch.save(model.state_dict(), CHECKPOINT_PATH)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print(
                    f"\nEarly stopping triggered at epoch {epoch}. "
                    f"Best epoch: {best_epoch} (Val Loss: {best_val_loss:.4f})"
                )
                break

    epochs_ran = list(range(1, len(train_losses) + 1))

    plt.figure(figsize=(8.5, 5))
    plt.plot(epochs_ran, train_losses, label="Training Loss", linewidth=2)
    plt.plot(epochs_ran, val_losses, label="Validation Loss", linewidth=2)
    plt.axvline(
        best_epoch,
        color="#2f766d",
        linestyle="--",
        linewidth=1.3,
        label=f"Best Checkpoint (Epoch {best_epoch})",
    )
    plt.xlabel("Epoch")
    plt.ylabel("BCEWithLogits Loss")
    plt.title("MedFormer-BiLSTM Training and Validation Loss (55 Features)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("training_validation_loss.png", dpi=300)
    plt.close()

    param_count = sum(p.numel() for p in model.parameters())
    metadata = {
        "model_name": "MedFormer-BiLSTM",
        "seed": SEED,
        "input_features": input_features,
        "parameter_count": param_count,
        "loss_function": "BCEWithLogitsLoss",
        "optimizer": "AdamW",
        "initial_lr": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "epochs_completed": len(train_losses),
        "best_epoch": best_epoch,
        "best_val_loss": round(float(best_val_loss), 6),
        "best_val_accuracy": round(float(best_val_acc), 6),
        "best_val_roc_auc": round(float(best_val_auc), 6),
        "train_samples": int(X_train_np.shape[0]),
        "val_samples": int(X_val_np.shape[0]),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accuracies": val_accuracies,
        "val_aucs": val_aucs,
        "learning_rates": learning_rates,
        "dataset_note": (
            "Trained on 55 non-diagnostic physiological features from data/psg_dataset.csv "
            "(synthetic dataset; excludes AHI, RDI, apnea, hypopnea, and desaturation columns)."
        ),
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\nTraining completed!")
    print(f"Best model saved as {CHECKPOINT_PATH} (epoch {best_epoch}, val_loss={best_val_loss:.4f})")
    print(f"Metadata saved as {METADATA_PATH}")
    print("Loss graph saved as training_validation_loss.png")


if __name__ == "__main__":
    main()
