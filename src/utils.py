import json
import pickle
import random

import numpy as np
import torch


def set_random_seed(random_seed):
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)


def load_pickle_file(file_path):
    with open(file_path, "rb") as input_file:
        return pickle.load(input_file)


def save_pickle_file(file_path, data):
    with open(file_path, "wb") as output_file:
        pickle.dump(data, output_file)


def load_json_file(file_path):
    with open(file_path, encoding="utf-8") as input_file:
        return json.load(input_file)


def save_json_file(data, file_path):
    with open(file_path, "w", encoding="utf-8") as output_file:
        json.dump(data, output_file, indent=4)
