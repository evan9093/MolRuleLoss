"""Predict ChEMBL molecular weight across the 601 Da split."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader

from utils import load_json_file, set_random_seed


DATA_DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "molecular_weight"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = range(1024, 1029)
BATCH_SIZE = 256
MAX_EPOCHS = 2000
LEARNING_RATE = 0.03
COSINE_PERIOD = 15
RULE_LOSS_WEIGHT = 10.0


def load_data():
    frame = pd.read_csv(DATA_DIRECTORY / "chembl_molecular_weight.csv")
    metadata = load_json_file(DATA_DIRECTORY / "meta_data.json")
    element_indices = {symbol: index for index, symbol in enumerate(metadata["element_symbols"])}
    counts = np.zeros((len(frame), len(element_indices)), dtype=np.float32)
    for index, smiles in enumerate(frame.smiles):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        for atom in molecule.GetAtoms():
            counts[index, element_indices[atom.GetSymbol()]] += 1

    # Standardize element counts and molecular weight using dataset statistics.
    counts -= np.array(metadata["element_count_mean"], dtype=np.float32)
    counts /= np.array(metadata["element_count_std"], dtype=np.float32)
    standardized_labels = (frame.label - metadata["label_mean"]) / metadata["label_std"]
    partitions = {}
    for name in ("train", "validate", "test"):
        selected = frame.dataset_type == name
        partitions[name] = (
            torch.tensor(counts[selected], device=DEVICE),
            torch.tensor(standardized_labels[selected].to_numpy(), dtype=torch.float32, device=DEVICE)[
                :, None
            ],
            frame.loc[selected, "label"].to_numpy(),
        )
    return partitions, metadata


class MolecularWeightModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.prediction = nn.Sequential(nn.Linear(12, 12), nn.GELU(), nn.Linear(12, 1))
        self.adaptive_rule_matrix = nn.Parameter(torch.empty(12, 12))
        nn.init.xavier_uniform_(self.adaptive_rule_matrix)

    def forward(self, element_count_vector):
        return self.prediction(element_count_vector)


class MolRuleLoss(nn.Module):
    def forward(self, predicted_label, true_label, element_count_vector, adaptive_rule_matrix):
        gradient = torch.autograd.grad(predicted_label.sum(), element_count_vector, create_graph=True)[0]
        pairwise_difference = gradient.unsqueeze(2) - gradient.unsqueeze(1)
        rule_loss = functional.mse_loss(
            pairwise_difference, adaptive_rule_matrix.expand_as(pairwise_difference)
        )
        return functional.mse_loss(predicted_label, true_label) + RULE_LOSS_WEIGHT * rule_loss


@torch.no_grad()
def evaluate(model, partition, batches, metadata):
    model.eval()
    element_counts, _, true_label = partition
    predictions = []
    labels = []
    for indices in batches:
        predictions.append(model(element_counts[indices]))
        labels.append(true_label[indices.numpy()])
    true_label = np.concatenate(labels)
    prediction = torch.cat(predictions).flatten().cpu().numpy().astype(np.float64)
    predicted_label = prediction * metadata["label_std"] + metadata["label_mean"]
    errors = predicted_label - true_label
    return {
        "rmse": np.sqrt(np.mean(errors**2)),
        "mae": np.mean(np.abs(errors)),
        "r2": 1 - np.sum(errors**2) / np.sum((true_label - true_label.mean()) ** 2),
    }


def evaluate_rule_matrix(model, training_counts, metadata):
    # Pairwise differences determine the standardized slopes up to one common offset.
    # Fix that offset with the network's mean training gradient, independent of atomic masses.
    element_count_vector = training_counts.detach().requires_grad_()
    gradient = torch.autograd.grad(model(element_count_vector).sum(), element_count_vector)[0]
    matrix = model.adaptive_rule_matrix.detach().cpu().double().numpy()
    centered_slopes = (matrix.mean(axis=1) - matrix.mean(axis=0)) / 2
    slopes = centered_slopes + gradient.double().mean().item()
    masses = slopes * metadata["label_std"] / np.array(metadata["element_count_std"])
    physical_differences = masses[:, None] - masses[None, :]
    atomic_masses = np.array(metadata["atomic_masses_da"])
    true_differences = atomic_masses[:, None] - atomic_masses[None, :]

    # A second comparison keeps every matrix entry in its original coordinates.
    standardized_masses = atomic_masses * metadata["element_count_std"] / metadata["label_std"]
    standardized_differences = standardized_masses[:, None] - standardized_masses[None, :]
    return {
        "mae_da": np.mean(np.abs(physical_differences - true_differences)),
        "pearson_da": np.corrcoef(physical_differences.ravel(), true_differences.ravel())[0, 1],
        "mae_standardized": np.mean(np.abs(matrix - standardized_differences)),
        "pearson_standardized": np.corrcoef(matrix.ravel(), standardized_differences.ravel())[0, 1],
    }


def train_single_seed(seed, partitions, metadata):
    set_random_seed(seed)
    model = MolecularWeightModel().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=COSINE_PERIOD)
    criterion = MolRuleLoss()
    training_counts, training_labels, _ = partitions["train"]
    batches = {
        name: DataLoader(range(len(partition[0])), batch_size=BATCH_SIZE, shuffle=True)
        for name, partition in partitions.items()
    }
    best_validation_rmse = float("inf")

    for epoch in range(MAX_EPOCHS):
        model.train()
        for indices in batches["train"]:
            element_count_vector = training_counts[indices].requires_grad_()
            predicted_label = model(element_count_vector)
            loss = criterion(
                predicted_label,
                training_labels[indices],
                element_count_vector,
                model.adaptive_rule_matrix,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Select checkpoint by validation RMSE rounded to 0.001 Da.
        epoch_metrics = {
            name: evaluate(model, partition, batches[name], metadata)
            for name, partition in partitions.items()
        }
        validation_rmse = round(float(epoch_metrics["validate"]["rmse"]), 3)
        if validation_rmse < best_validation_rmse:
            best_validation_rmse = validation_rmse
            best_model_state = deepcopy(model.state_dict())
            best_epoch = epoch + 1
            best_metrics = epoch_metrics

    model.load_state_dict(best_model_state)
    results = best_metrics
    results["matrix"] = evaluate_rule_matrix(model, training_counts, metadata)
    print(f"Seed {seed}, best epoch {best_epoch}", flush=True)
    for name, metrics in results.items():
        print(name, " ".join(f"{key}={value:.12g}" for key, value in metrics.items()), flush=True)
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    partitions, metadata = load_data()
    results = [train_single_seed(seed, partitions, metadata) for seed in SEEDS]
    print("Five-seed mean ± population standard deviation")
    for name, metrics in results[0].items():
        for metric in metrics:
            values = [result[name][metric] for result in results]
            print(f"{name} {metric} {np.mean(values):.12g} ± {np.std(values):.12g}")
