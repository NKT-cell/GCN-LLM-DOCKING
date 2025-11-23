from rdkit import Chem
import torch
from rdkit.Chem import rdmolops
import numpy as np
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.preprocessing.encoding import encode_molecule_as_matrix, extract_targets, extract_atom_all_features, fit_categorical_encoders
from src.preprocessing.smiles_llm import LLM_Model, get_smiles_from_supplier, encode_smiles_batch


def get_data(sdf_file_path, sup_name):
    # 每次都新建supplier
    supplier = Chem.SDMolSupplier(sdf_file_path, sanitize=False, removeHs=False)
    # 过滤并标准化分子
    valid_mols = []
    valid_indices = []  # 记录有效分子的原始索引
    for i, mol in enumerate(supplier):
        if mol is not None:
            try:
                Chem.SanitizeMol(mol)
                valid_mols.append(mol)
                valid_indices.append(i)
            except Exception as e:
                print(f"分子 {i} 标准化失败，已跳过: {e}")
        else:
            print(f"分子 {i} 读取失败，已跳过")

    print(f"有效分子数量: {len(valid_mols)}")
    print(f"有效索引数量: {len(valid_indices)}")

    atom_features = extract_atom_all_features(valid_mols)
    categorical_encoders = fit_categorical_encoders(atom_features)

    x = [
         encode_molecule_as_matrix(mol, categorical_encoders, atom_features)
         for mol in valid_mols
    ]
    # 重新新建supplier用于提取标签
    supplier_for_label = Chem.SDMolSupplier(sdf_file_path, sanitize=False, removeHs=False)
    target = extract_targets(supplier_for_label)
    edge_indices = []
    for mol in valid_mols:
        rdmolops.GetAdjacencyMatrix(mol).nonzero()
        # 在 line 42 附近修改
        adj_matrix = rdmolops.GetAdjacencyMatrix(mol)
        nonzero_indices = np.array(adj_matrix.nonzero())  # 先转为 numpy 数组
        nonzero_indices = torch.tensor(nonzero_indices, dtype=torch.long)
        edge_indices.append(nonzero_indices)
    
    # 尝试加载预生成的smile_encoded，如果不存在则动态生成
    smile_encode_path = f'././data/raw/smile_dic/{sup_name}/smile_encode.npy'
    if os.path.exists(smile_encode_path):
        print(f"加载预生成的SMILES编码: {smile_encode_path}")
        full_smile_encoded = np.load(smile_encode_path, allow_pickle=True)
        smile_encoded = full_smile_encoded[valid_indices]
    else:
        print("预生成的SMILES编码不存在，正在动态生成...")
        smiles_list = get_smiles_from_supplier(valid_mols)
        print(f"提取到 {len(smiles_list)} 个有效SMILES")
        print("正在加载ChemBERTa模型...")
        model = LLM_Model()
        batch_size = 32
        smile_encoded = []
        for i in range(0, len(smiles_list), batch_size):
            batch = smiles_list[i:i+batch_size]
            print(f"处理批次 {i//batch_size + 1}/{(len(smiles_list) + batch_size - 1)//batch_size}")
            try:
                embeddings = encode_smiles_batch(batch, model)
                smile_encoded.extend(embeddings)
            except Exception as e:
                print(f"批次 {i//batch_size + 1} 处理失败: {e}")
                for _ in range(len(batch)):
                    smile_encoded.append(np.zeros(768))
        print(f"动态生成编码数量: {len(smile_encoded)}")

    print(f"x长度: {len(x)}")
    print(f"target长度: {len(target)}")
    print(f"edge_indices长度: {len(edge_indices)}")
    print(f"smile_encoded长度: {len(smile_encoded)}")

    return x, target, edge_indices, smile_encoded
