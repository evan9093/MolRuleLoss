"""GEM + MolRuleLoss on the FreeSolv dataset."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch import nn
from torch.nn import functional
from torch.utils.data import Dataset

from GeoGNN import GeoGNN
from utils import load_json_file, load_pickle_file, set_random_seed


DATA_DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "freesolv"
PRETRAINED_WEIGHTS = Path(__file__).resolve().parents[1] / "weight" / "regression.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = range(1024, 1029)
BATCH_SIZE = 32
MAX_EPOCHS = 150
PATIENCE = 25
ENCODER_LAYERS = 4
ENCODER_DROPOUT = 0.2
HIDDEN_SIZE = 128
HEAD_DROPOUT = 0.3
LEARNING_RATE = 0.0019
ENCODER_LEARNING_RATE_RATIO = 0.5
WEIGHT_DECAY = 0.0005
GRADIENT_CLIP = 5.0
RULE_LOSS_WEIGHT = 0.0004
RULE_WARMUP_EPOCHS = 20
RBF_CENTERS = 8

ATOM_FEATURES = (
    "atomic_num",
    "formal_charge",
    "degree",
    "chiral_tag",
    "total_numHs",
    "is_aromatic",
    "hybridization",
)
BOND_FEATURES = ("bond_dir", "bond_type", "is_in_ring")


def count_substructures(smiles, patterns):
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    return [len(molecule.GetSubstructMatches(pattern)) for pattern in patterns]


class MoleculeDataset(Dataset):
    def __init__(self):
        self.split = pd.read_csv(
            DATA_DIRECTORY / "split.csv", keep_default_na=False, float_precision="round_trip"
        )
        self.rules = pd.read_csv(DATA_DIRECTORY / "rules.csv")
        self.vocabulary = load_json_file(DATA_DIRECTORY / "vocabulary.json")
        geometry = load_pickle_file(DATA_DIRECTORY / "geometry.pkl")
        self.geometry = []
        for smiles in self.split.smiles:
            molecule = geometry[smiles]
            graph = {
                name: torch.as_tensor(molecule[name], dtype=torch.long)
                for name in ATOM_FEATURES + BOND_FEATURES
            }
            for name in ("bond_length", "bond_angle"):
                graph[name] = torch.as_tensor(molecule[name], dtype=torch.float32)
            for name in ("edges", "BondAngleGraph_edges"):
                graph[name] = torch.as_tensor(molecule[name], dtype=torch.long).reshape(-1, 2)
            self.geometry.append(graph)

        patterns = [Chem.MolFromSmarts(smarts) for smarts in self.vocabulary]
        counts = np.array(
            [count_substructures(smiles, patterns) for smiles in self.split.smiles], dtype=np.float64
        )
        self.indices = {
            name: np.flatnonzero(self.split.part == name) for name in ("train", "val", "test")
        }
        training_indices = self.indices["train"]
        self.substructure_count_mean = counts[training_indices].mean(axis=0)
        self.substructure_count_std = counts[training_indices].std(axis=0)
        self.substructure_counts = torch.tensor(
            (counts - self.substructure_count_mean) / self.substructure_count_std, dtype=torch.float32
        )
        labels = self.split.raw_label.to_numpy()
        self.label_mean = labels[training_indices].mean()
        self.label_std = labels[training_indices].std()
        self.standardized_labels = torch.tensor(
            (labels - self.label_mean) / self.label_std, dtype=torch.float32
        )[:, None]

    def __len__(self):
        return len(self.split)

    def __getitem__(self, index):
        return self.geometry[index], self.substructure_counts[index], self.standardized_labels[index]

    def batches(self, indices):
        for start in range(0, len(indices), BATCH_SIZE):
            yield collate_fn([self[index] for index in indices[start : start + BATCH_SIZE]])


def collate_fn(molecules):
    geometries, counts, labels = zip(*molecules)
    graph = {
        name: torch.cat([molecule[name] for molecule in geometries])
        for name in ATOM_FEATURES + BOND_FEATURES + ("bond_length", "bond_angle")
    }
    atom_edges, angle_edges = [], []
    atom_graph_indices, bond_graph_indices = [], []
    atom_offset = bond_offset = 0
    for index, molecule in enumerate(geometries):
        atom_count = len(molecule["atomic_num"])
        bond_count = len(molecule["bond_length"])
        atom_edges.append(molecule["edges"] + atom_offset)
        angle_edges.append(molecule["BondAngleGraph_edges"] + bond_offset)
        atom_graph_indices.append(torch.full((atom_count,), index, dtype=torch.long))
        bond_graph_indices.append(torch.full((bond_count,), index, dtype=torch.long))
        atom_offset += atom_count
        bond_offset += bond_count
    graph["atom_bond_graph_edge"] = torch.cat(atom_edges).T.contiguous()
    graph["bond_angle_graph_edge"] = torch.cat(angle_edges).T.contiguous()
    graph["atom_bond_graph_id"] = torch.cat(atom_graph_indices)
    graph["bond_angle_graph_id"] = torch.cat(bond_graph_indices)
    graph = {name: values.to(DEVICE) for name, values in graph.items()}
    graph["batch_size"] = len(molecules)
    return graph, torch.stack(counts).to(DEVICE), torch.stack(labels).to(DEVICE)


class MolecularModel(nn.Module):
    def __init__(self, substructure_count):
        super().__init__()
        self.encoder = GeoGNN(PRETRAINED_WEIGHTS, ENCODER_LAYERS, nn.Tanh, ENCODER_DROPOUT)
        self.register_buffer("centers", torch.linspace(-2.5, 4.5, RBF_CENTERS))
        self.log_gamma = nn.Parameter(torch.zeros(()))
        self.radial_projection = nn.Linear(substructure_count * RBF_CENTERS, substructure_count)
        self.graph_prediction = nn.Sequential(
            nn.Linear(32, HIDDEN_SIZE),
            nn.LayerNorm(HIDDEN_SIZE),
            nn.Tanh(),
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.LayerNorm(HIDDEN_SIZE),
            nn.Tanh(),
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(HIDDEN_SIZE, 1),
        )
        self.joint_prediction = nn.Sequential(
            nn.Linear(32 + 2 * substructure_count, HIDDEN_SIZE),
            nn.LayerNorm(HIDDEN_SIZE),
            nn.Tanh(),
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.LayerNorm(HIDDEN_SIZE),
            nn.Tanh(),
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(HIDDEN_SIZE, 1),
        )

    def forward(self, graph, substructure_count_vector):
        _, graph_representation = self.encoder(graph)
        distances = substructure_count_vector.unsqueeze(-1) - self.centers
        radial_features = torch.exp(-self.log_gamma.exp() * distances.square()).flatten(1)
        encoded_counts = torch.cat(
            [substructure_count_vector, self.radial_projection(radial_features)], dim=1
        )
        combined_features = torch.cat([graph_representation, encoded_counts], dim=1)
        return self.joint_prediction(combined_features) + self.graph_prediction(graph_representation)


class MolRuleLoss(nn.Module):
    def __init__(self, dataset):
        super().__init__()
        self.label_std = dataset.label_std
        vocabulary_indices = {smiles: index for index, smiles in enumerate(dataset.vocabulary)}
        rules = dataset.rules
        self.register_buffer(
            "rule_from_indices",
            torch.tensor([vocabulary_indices[smiles] for smiles in rules.from_smiles]),
        )
        self.register_buffer(
            "rule_to_indices", torch.tensor([vocabulary_indices[smiles] for smiles in rules.to_smiles])
        )
        self.register_buffer(
            "rule_delta_values", torch.tensor(rules.avg.to_numpy(), dtype=torch.float32)
        )
        self.register_buffer(
            "gradient_scale",
            torch.tensor(self.label_std / dataset.substructure_count_std, dtype=torch.float32),
        )
        rule_weights = 1 / rules["std"].clip(lower=0.05).to_numpy() ** 2
        self.register_buffer(
            "rule_weights", torch.tensor(rule_weights / rule_weights.mean(), dtype=torch.float32)
        )

    def forward(self, predicted_label, true_label, substructure_count_vector, epoch):
        prediction_loss = functional.mse_loss(predicted_label, true_label)
        standardized_gradient = torch.autograd.grad(
            predicted_label.sum(), substructure_count_vector, create_graph=True
        )[0]
        physical_gradient = standardized_gradient * self.gradient_scale
        predicted_delta = (
            physical_gradient[:, self.rule_to_indices] - physical_gradient[:, self.rule_from_indices]
        )
        rule_error = (predicted_delta - self.rule_delta_values) / self.label_std
        huber_error = functional.huber_loss(rule_error, torch.zeros_like(rule_error), reduction="none")
        rule_loss = (huber_error * self.rule_weights).mean()
        warmup = min(1.0, (epoch + 1) / RULE_WARMUP_EPOCHS)
        return prediction_loss + RULE_LOSS_WEIGHT * warmup * rule_loss


@torch.no_grad()
def evaluate(model, dataset, partition):
    model.eval()
    indices = dataset.indices[partition]
    predictions = [model(graph, counts) for graph, counts, _ in dataset.batches(indices)]
    standardized_prediction = torch.cat(predictions).flatten().cpu().numpy().astype(np.float64)
    predicted_label = standardized_prediction * dataset.label_std + dataset.label_mean
    true_label = dataset.split.raw_label.to_numpy()[indices]
    errors = predicted_label - true_label
    return {
        "rmse": np.sqrt(np.mean(errors**2)),
        "mae": np.mean(np.abs(errors)),
        "r2": 1 - np.sum(errors**2) / np.sum((true_label - true_label.mean()) ** 2),
    }


def train_single_seed(seed, dataset, epochs=MAX_EPOCHS):
    set_random_seed(seed)
    shuffle = np.random.RandomState(seed)
    model = MolecularModel(len(dataset.vocabulary)).to(DEVICE)
    criterion = MolRuleLoss(dataset).to(DEVICE)
    encoder_learning_rate = LEARNING_RATE * ENCODER_LEARNING_RATE_RATIO
    prediction_parameters = [
        parameter for name, parameter in model.named_parameters() if not name.startswith("encoder.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": encoder_learning_rate},
            {"params": prediction_parameters, "lr": LEARNING_RATE},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=30)
    best_validation_rmse = float("inf")
    for epoch in range(epochs):
        model.train()
        for graph, substructure_count_vector, true_label in dataset.batches(
            shuffle.permutation(dataset.indices["train"])
        ):
            substructure_count_vector.requires_grad_()
            optimizer.zero_grad(set_to_none=True)
            predicted_label = model(graph, substructure_count_vector)
            loss = criterion(predicted_label, true_label, substructure_count_vector, epoch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
            optimizer.step()

        validation_rmse = evaluate(model, dataset, "val")["rmse"]
        if validation_rmse < best_validation_rmse:
            best_validation_rmse = validation_rmse
            best_epoch = epoch + 1
            best_model_state = deepcopy(model.state_dict())
        scheduler.step()
        if epoch + 1 - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_model_state)
    results = {partition: evaluate(model, dataset, partition) for partition in ("val", "test")}
    print(f"Seed {seed}, best epoch {best_epoch}")
    for partition, metrics in results.items():
        print(partition, " ".join(f"{name}={value:.8f}" for name, value in metrics.items()))
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    dataset = MoleculeDataset()
    results = [train_single_seed(seed, dataset) for seed in SEEDS]
    print("Five-seed mean ± population standard deviation")
    for partition, metrics in results[0].items():
        for metric in metrics:
            values = [result[partition][metric] for result in results]
            print(f"{partition} {metric} {np.mean(values):.8f} ± {np.std(values):.8f}")
