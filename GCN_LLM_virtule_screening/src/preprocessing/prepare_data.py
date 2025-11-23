# data/prepare_data.py

from rdkit import Chem
import os
import pickle
import numpy as np
import torch
from torch_geometric.data import Dataset,Data
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split, KFold
from torch.utils.data import Subset
from src.config import load_model_params
from src.preprocessing.preprocess import get_data

# Define a custom Dataset class
def data_graph_list(x_encoded, edge_index_g, target,smiles):
 return [
    Data(
        x=torch.tensor(np.array(x_encoded[i])),
        edge_index=edge_index_g[i],
        y=target[i],
        smile_mol = torch.tensor(smiles[i], dtype=torch.float32).unsqueeze(0) if len(smiles[i].shape) == 1 else torch.tensor(smiles[i], dtype=torch.float32),
        num_nodes=x_encoded[i].shape[0]  # Set the num_nodes attribute
    )
    for i in range(len(x_encoded))
]

from torch_geometric.data import Data, DataLoader
from rdkit import Chem
from .encoding import extract_atom_all_features, fit_categorical_encoders

def mol_to_graph_data_obj_simple(mol):
    """
    将单个RDKit分子对象转换为PyTorch Geometric Data对象。
    这是一个简化版本，用于推理。
    """
    # 1. 原子特征
    atom_features_list = []
    for atom in mol.GetAtoms():
        # 注意：这里我们不调用fit_categorical_encoders，因为编码器应该已经从训练数据中拟合好了
        # 在实际应用中，您需要加载已保存的编码器来转换原子特征
        # 为简化起见，我们假设extract_atom_all_features可以直接返回数值型特征
        atom_features_list.append(extract_atom_all_features(atom))
    
    x = torch.tensor(np.array(atom_features_list), dtype=torch.float)

    # 2. 边（化学键）
    adj = Chem.GetAdjacencyMatrix(mol)
    edge_index = torch.tensor(np.array(np.where(adj)), dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, batch=torch.zeros(x.shape[0], dtype=torch.long))
    return data


def prepare_dataloaders(sd_file, sup_name, batch_size=32, test_size=0.2, val_size=0.2, random_state=42):
    model_params = load_model_params('././data/raw/model_graph_params.json')
    # Initialize dataset
    x, target, edge_indices, smile_encoded = get_data(sd_file, sup_name)
    dataset = data_graph_list(x, edge_indices, target, smile_encoded)
    
    # Split dataset indices into training, validation and testing
    train_indices, temp_indices = train_test_split(range(len(dataset)), test_size=test_size+val_size, random_state=random_state)
    val_indices, test_indices = train_test_split(temp_indices, test_size=test_size/(test_size+val_size), random_state=random_state)
    
    # Subset the dataset using the split indices
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)
    
    # Create DataLoader instances
    train_loader = DataLoader(train_dataset, batch_size=model_params['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=model_params['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=model_params['batch_size'], shuffle=False)
    
    print(f"数据集划分: 训练集={len(train_dataset)}, 验证集={len(val_dataset)}, 测试集={len(test_dataset)}")
    return train_loader, val_loader, test_loader

def kfold_cross_validation(sd_file, sup_name, n_splits=5, batch_size=32, random_state=42):
    """执行K折交叉验证"""
    model_params = load_model_params('././data/raw/model_graph_params.json')
    x, target, edge_indices, smile_encoded = get_data(sd_file, sup_name)
    dataset = data_graph_list(x, edge_indices, target, smile_encoded)
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    fold_results = []
    for fold, (train_indices, val_indices) in enumerate(kf.split(range(len(dataset)))):
        print(f"\n=== 第 {fold+1} 折交叉验证 ===")
        
        train_dataset = Subset(dataset, train_indices)
        val_dataset = Subset(dataset, val_indices)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        fold_results.append((train_loader, val_loader))
    
    return fold_results