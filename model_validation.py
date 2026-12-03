import copy
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def prepare_data(batch_size: int = 32, seed: int = 42):
    """
    Creates a synthetic dataset prone to overfitting.
    Replace this section with your own dataset loader if needed.
    """
    X, y = make_classification(
        n_samples=1500,
        n_features=60,
        n_informative=15,
        n_redundant=15,
        n_classes=3,
        flip_y=0.08,       
        class_sep=0.8,
        random_state=seed,
    )

    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=seed
    )

    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    def to_loader(features, labels, shuffle=False):
        dataset = TensorDataset(
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long),
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    train_loader = to_loader(X_train, y_train, shuffle=True)
    val_loader = to_loader(X_val, y_val, shuffle=False)
    test_loader = to_loader(X_test, y_test, shuffle=False)

    input_dim = X_train.shape[1]
    num_classes = len(np.unique(y))

    return train_loader, val_loader, test_loader, input_dim, num_classes



class TabularMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims=(256, 128, 64),
        dropout_rate: float = 0.0,
    ):
        super().__init__()
        layers = []
        in_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            if dropout_rate > 0.0:
                layers.append(nn.Dropout(p=dropout_rate))
            in_dim = h_dim

        layers.append(nn.Linear(in_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class EarlyStopping:
    """Stops training when validation loss stops improving and saves best weights."""
    def __init__(self, patience: int = 12, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.best_state_dict = None

    def step(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state_dict = copy.deepcopy(model.state_dict())
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience



def evaluate_loader(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            total_loss += loss.item() * X_batch.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    return avg_loss, acc, np.array(all_targets), np.array(all_preds)


def run_experiment(
    name: str,
    train_loader,
    val_loader,
    test_loader,
    input_dim: int,
    num_classes: int,
    epochs: int = 120,
    lr: float = 1e-3,
    dropout_rate: float = 0.0,
    weight_decay: float = 0.0,
    use_early_stopping: bool = False,
    patience: int = 12,
    seed: int = 42,
):
    set_seed(seed)

    model = TabularMLP(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dims=(256, 128, 64),
        dropout_rate=dropout_rate,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    # weight_decay applies L2 regularization (decoupled with AdamW)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    early_stopper = EarlyStopping(patience=patience) if use_early_stopping else None

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)
            correct += (torch.argmax(logits, dim=1) == y_batch).sum().item()

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = correct / len(train_loader.dataset)
        val_loss, val_acc, _, _ = evaluate_loader(model, val_loader, criterion)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if early_stopper is not None and early_stopper.step(val_loss, model):
            print(f"[{name}] Early stopping triggered at epoch {epoch}.")
            break

    
    if early_stopper is not None and early_stopper.best_state_dict is not None:
        model.load_state_dict(early_stopper.best_state_dict)

    
    final_val_loss, final_val_acc, _, _ = evaluate_loader(model, val_loader, criterion)
    test_loss, test_acc, y_true, y_pred = evaluate_loader(model, test_loader, criterion)

    return {
        "name": name,
        "model": model,
        "history": history,
        "epochs_run": len(history["train_loss"]),
        "final_train_acc": history["train_acc"][-1],
        "final_val_loss": final_val_loss,
        "final_val_acc": final_val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "y_true": y_true,
        "y_pred": y_pred,
    }



def plot_individual_curves(results):
    n = len(results)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 5 * rows), sharey=True)
    axes = np.array(axes).flatten()

    for idx, res in enumerate(results):
        ax = axes[idx]
        epochs = range(1, res["epochs_run"] + 1)
        ax.plot(epochs, res["history"]["train_loss"], label="Train Loss", linewidth=2)
        ax.plot(epochs, res["history"]["val_loss"], label="Val Loss", linewidth=2, linestyle="--")
        ax.set_title(f"{res['name']}\n(Test Acc: {res['test_acc']:.3f})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(alpha=0.3)
        ax.legend()

   
    for idx in range(len(results), len(axes)):
        axes[idx].axis("off")

    fig.suptitle("Training vs. Validation Loss per Model", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig("learning_curves_per_model.png", dpi=150)
    plt.show()


def plot_comparison_summary(results):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

   
    for res in results:
        epochs = range(1, res["epochs_run"] + 1)
        axes[0].plot(epochs, res["history"]["val_loss"], label=res["name"], linewidth=2)
    axes[0].set_title("Validation Loss Comparison")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

   
    for res in results:
        epochs = range(1, res["epochs_run"] + 1)
        axes[1].plot(epochs, res["history"]["val_acc"], label=res["name"], linewidth=2)
    axes[1].set_title("Validation Accuracy Comparison")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    
    names = [r["name"] for r in results]
    test_accs = [r["test_acc"] for r in results]
    bars = axes[2].bar(names, test_accs, color=plt.cm.Set2(np.linspace(0, 1, len(results))))
    axes[2].set_title("Held-Out Test Accuracy")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_ylim(0, 1.05)
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].grid(axis="y", alpha=0.3)

    for bar, acc in zip(bars, test_accs):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            acc + 0.02,
            f"{acc:.3f}",
            ha="center",
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig("regularization_comparison.png", dpi=150)
    plt.show()



def main():
    train_loader, val_loader, test_loader, input_dim, num_classes = prepare_data()

    experiments = [
        {
            "name": "Baseline (None)",
            "dropout_rate": 0.0,
            "weight_decay": 0.0,
            "use_early_stopping": False,
        },
        {
            "name": "Dropout (p=0.4)",
            "dropout_rate": 0.4,
            "weight_decay": 0.0,
            "use_early_stopping": False,
        },
        {
            "name": "L2 Weight Decay (1e-2)",
            "dropout_rate": 0.0,
            "weight_decay": 1e-2,
            "use_early_stopping": False,
        },
        {
            "name": "Early Stopping",
            "dropout_rate": 0.0,
            "weight_decay": 0.0,
            "use_early_stopping": True,
            "patience": 12,
        },
        {
            "name": "Combined (Drop+L2+ES)",
            "dropout_rate": 0.3,
            "weight_decay": 1e-2,
            "use_early_stopping": True,
            "patience": 12,
        },
    ]

    results = []
    for cfg in experiments:
        print(f"Running experiment: {cfg['name']}...")
        res = run_experiment(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            input_dim=input_dim,
            num_classes=num_classes,
            **cfg,
        )
        results.append(res)

    # Print Summary Table
    print("\n" + "=" * 86)
    print(f"{'Model Variant':<25} | {'Epochs':>6} | {'Val Loss':>9} | {'Test Loss':>9} | {'Test Acc':>8} | {'Train-Val Gap':>13}")
    print("-" * 86)
    for r in results:
        gap = r["final_train_acc"] - r["final_val_acc"]
        print(
            f"{r['name']:<25} | {r['epochs_run']:>6} | "
            f"{r['final_val_loss']:>9.4f} | {r['test_loss']:>9.4f} | "
            f"{r['test_acc']:>8.4f} | {gap:>+13.4f}"
        )
    print("=" * 86)

    # Detailed Classification Report for Best Model
    best_model = max(results, key=lambda x: x["test_acc"])
    print(f"\nBest Performing Model on Test Set: {best_model['name']}")
    print(classification_report(best_model["y_true"], best_model["y_pred"], digits=4))

    # Plot Results
    plot_individual_curves(results)
    plot_comparison_summary(results)


if __name__ == "__main__":
    main()
