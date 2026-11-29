import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

N_TASKS = 4
N_FEATURES = 12
N_CLASSES = 3
HIDDEN_SIZE = 64
N_LAYERS = 2
DROPOUT = 0.4
SEED = 2027


class CognitiveLoadBiLSTM(nn.Module):
    def __init__(
        self,
        n_features=N_FEATURES,
        n_classes=N_CLASSES,
        hidden_size=HIDDEN_SIZE,
        n_layers=N_LAYERS,
        dropout=DROPOUT,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=n_layers,
            dropout=dropout,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_size, n_classes)

    def forward(self, sequences):
        _, (final_hidden, _) = self.lstm(sequences)
        last_layer_both_directions = torch.cat((final_hidden[-2], final_hidden[-1]), dim=1)
        return self.classifier(self.dropout(last_layer_both_directions))

    def predict_proba(self, sequences):
        self.eval()
        with torch.no_grad():
            return torch.softmax(self(sequences), dim=1)


@dataclass
class TrainingConfig:
    epochs: int = 200
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    patience: int = 20
    max_grad_norm: float = 1.0
    seed: int = SEED


@dataclass
class TrainingHistory:
    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    val_accuracy: list = field(default_factory=list)
    best_epoch: int = 0


def as_tensors(sequences, labels):
    return (
        torch.as_tensor(np.asarray(sequences), dtype=torch.float32),
        torch.as_tensor(np.asarray(labels), dtype=torch.long),
    )


def class_weights(labels, n_classes=N_CLASSES):
    counts = torch.bincount(labels, minlength=n_classes).float()
    return counts.sum() / (n_classes * counts.clamp(min=1))


def train_one_epoch(model, loader, loss_function, optimizer, max_grad_norm):
    model.train()
    total_loss = 0.0
    for sequences, labels in loader:
        optimizer.zero_grad()
        loss = loss_function(model(sequences), labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)


def evaluate(model, sequences, labels, loss_function):
    model.eval()
    with torch.no_grad():
        logits = model(sequences)
        loss = loss_function(logits, labels).item()
        accuracy = (logits.argmax(dim=1) == labels).float().mean().item()
    return loss, accuracy


def train_model(model, train_sequences, train_labels, val_sequences, val_labels, config=None):
    config = config or TrainingConfig()
    torch.manual_seed(config.seed)
    train_x, train_y = as_tensors(train_sequences, train_labels)
    val_x, val_y = as_tensors(val_sequences, val_labels)

    loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    loss_function = nn.CrossEntropyLoss(weight=class_weights(train_y))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    history = TrainingHistory()
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(config.epochs):
        history.train_loss.append(
            train_one_epoch(model, loader, loss_function, optimizer, config.max_grad_norm)
        )
        val_loss, val_accuracy = evaluate(model, val_x, val_y, loss_function)
        history.val_loss.append(val_loss)
        history.val_accuracy.append(val_accuracy)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            history.best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    model.load_state_dict(best_state)
    return history
