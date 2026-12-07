import os

from PIL.Image import item
import numpy as np
import torch
from torch.utils.data import Dataset
import pandas as pd
from pt.utils.constants import Constants


class BreastDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        # ⚠️ ADICIONE ESTE MÉTODO: Retorna o número total de itens/amostras do dataset
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 1. Carrega a imagem do disco
        # Se a imagem original for NumPy array em formato (H, W, C):
        config = Constants.get_config()
        project_root = Constants.get_absolute_project_path()
        full_path = os.path.join(
            project_root,
            config["io_dirs"].get("preprocess_prefix"),
            self.image_paths[idx]['npy'],
        )
        img_array = np.load(full_path)
        img_tensor = torch.from_numpy(img_array).permute(
            2, 0, 1
        )  # Equivalente ao Transposed([2, 0, 1])

        label = torch.tensor(self.labels[idx])

        # 2. Aplica o Compose
        if self.transform:
            img_tensor = self.transform(img_tensor)

        return img_tensor, label


class BreastDataset2Views(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.config = Constants.get_config()
        self.project_root = Constants.get_absolute_project_path()
        self.prefix_dir = os.path.join(self.project_root, self.config["io_dirs"].get("preprocess_prefix"))
        self.transform = transform

        # Índice rápido O(1): mapeia (patient_id, laterality, view) -> item
        self.lookup = {
            (item['patient_id'], item['laterality'], item['view']): item
            for item in self.image_paths
        }

    def __len__(self):
        # ⚠️ ADICIONE ESTE MÉTODO: Retorna o número total de itens/amostras do dataset
        return len(self.image_paths)

    def _load_tensor(self, npy_filename):
        full_path = os.path.join(self.prefix_dir, npy_filename)
        img_array = np.load(full_path)
        return torch.from_numpy(img_array).permute(2, 0, 1)
    
    def __getitem__(self, idx):
        item = self.image_paths[idx]
        key_base = (item['patient_id'], item['laterality'])

        # Busca direta das duas visões sem criar DataFrames nem usar .replace()
        item_cc = item if item['view'] == 'CC' else self.lookup[(*key_base, 'CC')]
        item_mlo = item if item['view'] == 'MLO' else self.lookup[(*key_base, 'MLO')]

        img_tensor_cc = self._load_tensor(item_cc['npy'])
        img_tensor_mlo = self._load_tensor(item_mlo['npy'])

        # 2. Aplica o Compose
        if self.transform:
            img_tensor_cc = self.transform(img_tensor_cc)
            img_tensor_mlo = self.transform(img_tensor_mlo)
        
        label = torch.tensor(self.labels[idx]) 

        return img_tensor_cc, img_tensor_mlo, label