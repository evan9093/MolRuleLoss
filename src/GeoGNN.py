"""GEM atom–bond and bond–angle message passing with the regression checkpoint layout."""

import numpy as np
import torch
from rdkit import Chem
from torch import nn
from torch_geometric.nn import MessagePassing, global_mean_pool
from torch_geometric.utils import degree


ATOM_FEATURE_SIZES = {
    "atomic_num": 119,
    "formal_charge": 17,
    "degree": 12,
    "chiral_tag": 4,
    "total_numHs": 10,
    "is_aromatic": 2,
    "hybridization": 8,
}
BOND_FEATURE_SIZES = {
    "bond_dir": len(Chem.BondDir.values),
    "bond_type": len(Chem.BondType.values),
    "is_in_ring": 2,
}
EMBEDDING_SIZE = 32
PRETRAINED_LAYERS = 8


class CategoricalEmbedding(nn.Module):
    def __init__(self, feature_sizes):
        super().__init__()
        self.feature_names = tuple(feature_sizes)
        self.embed_list = nn.ModuleList()
        for size in feature_sizes.values():
            embedding = nn.Embedding(size + 5, EMBEDDING_SIZE)
            nn.init.xavier_uniform_(embedding.weight)
            self.embed_list.append(embedding)

    def forward(self, graph):
        return sum(
            embedding(graph[name]) for name, embedding in zip(self.feature_names, self.embed_list)
        )


class RadialBasisEmbedding(nn.Module):
    def __init__(self, feature_name, centers):
        super().__init__()
        self.feature_name = feature_name
        self.register_buffer("centers", torch.tensor(centers, dtype=torch.float32), persistent=False)
        self.linear_list = nn.ModuleList([nn.Linear(len(centers), EMBEDDING_SIZE)])

    def forward(self, graph):
        distances = graph[self.feature_name].view(-1, 1) - self.centers
        return self.linear_list[0](torch.exp(-10.0 * distances.square()))


class GINLayer(MessagePassing):
    def __init__(self, activation):
        super().__init__(aggr="add")
        self.mlp = nn.Sequential(
            nn.Linear(EMBEDDING_SIZE, EMBEDDING_SIZE * 2),
            activation(),
            nn.Linear(EMBEDDING_SIZE * 2, EMBEDDING_SIZE),
        )

    def forward(self, node_features, edge_index, edge_features):
        return self.propagate(edge_index, node_features=node_features, edge_features=edge_features)

    def message(self, node_features_j, edge_features):
        return node_features_j + edge_features

    def update(self, aggregated_messages):
        return self.mlp(aggregated_messages)


class GeoGNNBlock(nn.Module):
    def __init__(self, activation, dropout, final_layer):
        super().__init__()
        self.gnn = GINLayer(activation)
        self.norm = nn.LayerNorm(EMBEDDING_SIZE)
        self.activation = nn.Identity() if final_layer else activation()
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_features, edge_index, edge_features, graph_indices, batch_size):
        messages = self.gnn(node_features, edge_index, edge_features)
        graph_sizes = degree(graph_indices, num_nodes=batch_size, dtype=messages.dtype).clamp(min=1)
        normalized = self.norm(messages) / graph_sizes[graph_indices].sqrt().view(-1, 1)
        return self.dropout(self.activation(normalized)) + node_features


class GeoGNN(nn.Module):
    def __init__(self, pretrained_weights, num_layers, activation, dropout):
        super().__init__()
        self.init_atom_embedding = CategoricalEmbedding(ATOM_FEATURE_SIZES)
        self.init_bond_embedding = CategoricalEmbedding(BOND_FEATURE_SIZES)
        length_centers = np.arange(0, 2, 0.1)
        angle_centers = np.arange(0, np.pi, 0.1)
        self.init_bond_float_rbf = RadialBasisEmbedding("bond_length", length_centers)
        self.bond_embedding_list = nn.ModuleList()
        self.bond_float_rbf_list = nn.ModuleList()
        self.bond_angle_float_rbf_list = nn.ModuleList()
        self.atom_bond_block_list = nn.ModuleList()
        self.bond_angle_block_list = nn.ModuleList()

        # Load all pretrained encoder layers before trimming to num_layers.
        for layer_index in range(PRETRAINED_LAYERS):
            final_layer = layer_index == num_layers - 1
            self.bond_embedding_list.append(CategoricalEmbedding(BOND_FEATURE_SIZES))
            self.bond_float_rbf_list.append(RadialBasisEmbedding("bond_length", length_centers))
            self.bond_angle_float_rbf_list.append(RadialBasisEmbedding("bond_angle", angle_centers))
            self.atom_bond_block_list.append(GeoGNNBlock(activation, dropout, final_layer))
            self.bond_angle_block_list.append(GeoGNNBlock(activation, dropout, final_layer))
        self.load_state_dict(torch.load(pretrained_weights, map_location="cpu", weights_only=True))
        for blocks in (
            self.bond_embedding_list,
            self.bond_float_rbf_list,
            self.bond_angle_float_rbf_list,
            self.atom_bond_block_list,
            self.bond_angle_block_list,
        ):
            del blocks[num_layers:]

    def forward(self, graph):
        atom_features = self.init_atom_embedding(graph)
        bond_features = self.init_bond_embedding(graph) + self.init_bond_float_rbf(graph)
        for layer_index, atom_block in enumerate(self.atom_bond_block_list):
            atom_features = atom_block(
                atom_features,
                graph["atom_bond_graph_edge"],
                bond_features,
                graph["atom_bond_graph_id"],
                graph["batch_size"],
            )
            bond_features = self.bond_embedding_list[layer_index](graph) + self.bond_float_rbf_list[
                layer_index
            ](graph)
            angle_features = self.bond_angle_float_rbf_list[layer_index](graph)
            bond_features = self.bond_angle_block_list[layer_index](
                bond_features,
                graph["bond_angle_graph_edge"],
                angle_features,
                graph["bond_angle_graph_id"],
                graph["batch_size"],
            )
        graph_representation = global_mean_pool(
            atom_features, graph["atom_bond_graph_id"], size=graph["batch_size"]
        )
        return atom_features, graph_representation
