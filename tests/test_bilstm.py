import numpy as np
import torch

from pupilad.model.bilstm import (
    N_CLASSES,
    N_FEATURES,
    N_TASKS,
    CognitiveLoadBiLSTM,
    TrainingConfig,
    train_model,
)


def separable_data(n_per_class, seed):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(N_CLASSES), n_per_class)
    sequences = rng.normal(size=(len(labels), N_TASKS, N_FEATURES))
    sequences[:, :, 0] += 2.0 * labels[:, None]
    return sequences, labels


def test_output_shape_and_probabilities():
    model = CognitiveLoadBiLSTM()
    sequences = torch.randn(5, N_TASKS, N_FEATURES)
    assert model(sequences).shape == (5, N_CLASSES)
    probabilities = model.predict_proba(sequences)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(5))


def test_architecture_matches_spec():
    lstm = CognitiveLoadBiLSTM().lstm
    assert lstm.num_layers == 2
    assert lstm.hidden_size == 64
    assert lstm.bidirectional
    assert lstm.dropout == 0.4


def test_training_learns_a_separable_signal():
    train_x, train_y = separable_data(60, seed=0)
    val_x, val_y = separable_data(30, seed=1)
    model = CognitiveLoadBiLSTM()
    history = train_model(
        model, train_x, train_y, val_x, val_y, TrainingConfig(epochs=60, patience=60)
    )
    assert history.val_loss[history.best_epoch] < history.val_loss[0]
    assert max(history.val_accuracy) > 0.8
