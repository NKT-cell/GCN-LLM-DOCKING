import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch  # <--- 修正：添加 Batch 导入
from rdkit import Chem
import numpy as np
import os
import json

from src.models.gcn_llm_model import GCN_LLM
from src.models.gcn_model import GCN
from src.preprocessing.smiles_llm import LLM_Model, encode_smiles_batch
from src.preprocessing.preprocess import get_data
# 新增：引入与训练一致的编码组件
from rdkit.Chem import rdmolops
from src.preprocessing.encoding import (
    encode_molecule_as_matrix,
    extract_atom_all_features as extract_atom_all_features_training,
    fit_categorical_encoders,
)

# =====================================================================================
# START: 必要的辅助函数
# -------------------------------------------------------------------------------------

def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception(f"input {x} not in allowable set{allowable_set}")
    return list(map(lambda s: x == s, allowable_set))

def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))

def extract_atom_all_features(atom):
    """提取一个原子的所有特征"""
    features = \
        one_of_k_encoding_unk(atom.GetSymbol(), ['C', 'N', 'O', 'S', 'F', 'H', 'Cl', 'P', 'Br', 'I', 'K', 'Na', 'Ca', 'Mg', 'Unknown']) + \
        one_of_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6]) + \
        one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4]) + \
        one_of_k_encoding_unk(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6]) + \
        [atom.GetIsAromatic()] + \
        one_of_k_encoding_unk(atom.GetHybridization(), [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2, Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D, Chem.rdchem.HybridizationType.SP3D2])
    return np.array(features, dtype=np.float32)

def mol_to_graph_data_obj_simple(mol, encoders=None, atom_features=None):
    """将单个RDKit分子对象转换为PyTorch Geometric Data对象
    当 encoders 与 atom_features 提供时，使用训练时一致的编码（推荐）
    """
    if encoders is not None and atom_features is not None:
        # 使用与训练一致的编码，保证维度对齐
        x_np = encode_molecule_as_matrix(mol, encoders, atom_features)  # [num_atoms, D_train]
        x = torch.tensor(x_np, dtype=torch.float)
    else:
        # 回退：使用简化 one-of-k 编码（不推荐，会导致维度不匹配）
        atom_features_list = [extract_atom_all_features(atom) for atom in mol.GetAtoms()]
        x = torch.tensor(np.array(atom_features_list), dtype=torch.float)

    # 使用与训练一致的方式构建边
    adj_matrix = rdmolops.GetAdjacencyMatrix(mol)
    edge_index_np = np.array(adj_matrix.nonzero())  # shape: (2, num_edges)
    edge_index = torch.tensor(edge_index_np, dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, batch=torch.zeros(x.shape[0], dtype=torch.long))
    return data

# -------------------------------------------------------------------------------------
# END: 辅助函数
# =====================================================================================


class ModelInference:
    def __init__(self, model_type='gcn_llm', sd_file="data/raw/processed_ic50_data.sdf"):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_type = model_type
        self.SD_FILE = sd_file

        print("正在初始化模型，请稍候...")
        # 基于训练SDF获取训练时的输入维度
        x_features, _, _, _ = get_data(self.SD_FILE, "HDAC_IC50_Data")
        if not x_features:
            raise ValueError("未能从SDF文件加载数据，无法确定模型输入维度。")
        num_node_features = x_features[0].shape[1]

        # 新增：基于训练SDF构建与训练一致的 encoders 与 atom_features
        # 这样对新分子编码时可以严格对齐训练维度
        supplier = Chem.SDMolSupplier(self.SD_FILE, sanitize=False, removeHs=False)
        valid_mols = []
        for i, m in enumerate(supplier):
            if m is None:
                continue
            try:
                Chem.SanitizeMol(m)
                valid_mols.append(m)
            except Exception:
                continue
        # 统计训练集上的特征空间，并拟合分类编码器
        self.atom_features = extract_atom_all_features_training(valid_mols)
        self.categorical_encoders = fit_categorical_encoders(self.atom_features)
        # 可选校验：确保我们用该编码器对某个分子编码后的维度与训练一致
        if len(valid_mols) > 0:
            test_x = encode_molecule_as_matrix(valid_mols[0], self.categorical_encoders, self.atom_features)
            if test_x.shape[1] != num_node_features:
                print(f"警告：推理时编码得到的维度({test_x.shape[1]})与训练维度({num_node_features})不一致，将以训练维度为准。")

        if model_type == 'gcn_llm':
            self.model_path = 'saved_models/gcn_llm_model.pth'
            self.model = GCN_LLM(
                num_node_features=num_node_features, num_classes=2, hidden_channels=64,
                smile_llm_dim=768, smile_proj_dim=10
            ).to(self.device)
            self.llm_model = LLM_Model()
        elif model_type == 'gcn_baseline':
            self.model_path = 'saved_models/gcn_baseline_model.pth'
            self.model = GCN(
                num_node_features=num_node_features, num_classes=2, hidden_channels=64
            ).to(self.device)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")

        self.load_model()
        self.model.eval()
        print("模型初始化完成。")

    def load_model(self):
        """加载训练好的模型权重"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        
        checkpoint = torch.load(self.model_path, map_location=self.device)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        
        self.model.load_state_dict(state_dict)
        print(f"✓ 成功加载 {self.model_type} 模型从 {self.model_path}")

    def batch_predict(self, smiles_list, batch_size=64):
        """
        对SMILES列表进行批量预测，显著提升处理速度。
        """
        all_predictions = [None] * len(smiles_list)
        all_confidences = [None] * len(smiles_list)
        
        indexed_smiles = list(enumerate(smiles_list))
        total_batches = (len(smiles_list) + batch_size - 1) // batch_size

        for i in range(0, len(indexed_smiles), batch_size):
            print(f"正在处理批次 {i//batch_size + 1}/{total_batches}...")
            
            batch_indexed_smiles = indexed_smiles[i:i+batch_size]
            original_indices = [item[0] for item in batch_indexed_smiles]
            current_batch_smiles = [item[1] for item in batch_indexed_smiles]

            # --- 数据预处理 ---
            valid_graphs = []
            valid_smiles_for_llm = []
            valid_original_indices = []

            for original_idx, smiles in zip(original_indices, current_batch_smiles):
                mol = Chem.MolFromSmiles(smiles)
                if mol:
                    graph_data = mol_to_graph_data_obj_simple(
                        mol,
                        encoders=self.categorical_encoders,
                        atom_features=self.atom_features
                    )
                    valid_graphs.append(graph_data)
                    valid_smiles_for_llm.append(smiles)
                    valid_original_indices.append(original_idx)
            
            if not valid_graphs:
                continue

            # --- 模型预测 ---
            graph_batch = Batch.from_data_list(valid_graphs).to(self.device)
            
            with torch.no_grad():
                if self.model_type == 'gcn_llm':
                    smiles_embeddings = encode_smiles_batch(valid_smiles_for_llm, self.llm_model)
                    smiles_embeddings = torch.from_numpy(np.asarray(smiles_embeddings, dtype=np.float32)).to(self.device)
                    output = self.model(graph_batch.x, graph_batch.edge_index, graph_batch.batch, smiles_embeddings)
                else:
                    output = self.model(graph_batch.x, graph_batch.edge_index, graph_batch.batch)

                probabilities = F.softmax(output, dim=1)
                batch_preds = torch.argmax(probabilities, dim=1).cpu().tolist()
                batch_confs = probabilities.max(dim=1)[0].cpu().tolist()

                # --- 结果映射 ---
                for j, original_idx in enumerate(valid_original_indices):
                    all_predictions[original_idx] = batch_preds[j]
                    all_confidences[original_idx] = batch_confs[j]

        return all_predictions, all_confidences


def screen_smiles_file(file_path, model_type='gcn_llm', output_file='screening_results.csv'):
    """从SMILES文件中读取并进行虚拟筛选"""
    print(f"正在从 {file_path} 读取SMILES...")
    smiles_list, id_list = [], []
    with open(file_path, 'r') as f:
        for line in f:
            if line.strip():
                parts = line.strip().split()
                smiles_list.append(parts[0])
                id_list.append(parts[1] if len(parts) > 1 else '')
    print(f"读取完成，共 {len(smiles_list)} 个分子。")

    inference = ModelInference(model_type)
    predictions, confidences = inference.batch_predict(smiles_list)
    
    print(f"正在将结果写入 {output_file}...")
    with open(output_file, 'w') as f:
        f.write('ID,SMILES,Prediction,Confidence\n')
        for id_val, smiles, pred, conf in zip(id_list, smiles_list, predictions, confidences):
            if pred is not None and conf is not None:
                f.write(f'{id_val},{smiles},{pred},{conf:.4f}\n')
            else:
                f.write(f'{id_val},{smiles},Error,0.0\n') # 记录处理失败的分子
    print(f"筛选完成，结果已保存！")

if __name__ == "__main__":
    smiles_file = r'C:\Users\sfq35\Desktop\全新\gcn_llm_virtual_screening_complete\chembl_22_clean_1576904_sorted_std_final.smi'
    screen_smiles_file(smiles_file, model_type='gcn_llm', output_file='screening_results_gcn_llm.csv')
    # 如果您也想运行基线模型，可以取消下面的注释
    # screen_smiles_file(smiles_file, model_type='gcn_baseline', output_file='screening_results_gcn_baseline.csv')
    # main() # main函数中的逻辑与screen_smiles_file有重叠，暂时注释掉