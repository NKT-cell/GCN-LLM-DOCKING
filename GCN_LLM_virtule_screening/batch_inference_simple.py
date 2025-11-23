import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, Crippen, QED
import numpy as np
import os
import pandas as pd
import argparse

from src.models.gcn_llm_model import GCN_LLM
from src.models.gcn_model import GCN
from src.preprocessing.smiles_llm import LLM_Model, encode_smiles_batch
from src.preprocessing.preprocess import get_data
from rdkit.Chem import rdmolops
from src.preprocessing.encoding import (
    encode_molecule_as_matrix,
    extract_atom_all_features as extract_atom_all_features_training,
    fit_categorical_encoders,
)

# 复用model_inference_example.py中的辅助函数
from model_inference_example import one_of_k_encoding, one_of_k_encoding_unk, extract_atom_all_features, mol_to_graph_data_obj_simple


class BatchInferenceSimple:
    def __init__(self, model_type='gcn_llm', sd_file="/root/autodl-tmp/gcn_llm_virtual_screening_complete/data/raw/processed_ic50_data.sdf"):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_type = model_type
        self.SD_FILE = sd_file

        print("正在初始化模型，请稍候...")
        # 基于训练SDF获取训练时的输入维度
        x_features, _, _, _ = get_data(self.SD_FILE, "HDAC_IC50_Data")
        if not x_features:
            raise ValueError("未能从SDF文件加载数据，无法确定模型输入维度。")
        num_node_features = x_features[0].shape[1]

        # 构建与训练一致的 encoders 与 atom_features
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

    def calculate_admet_properties(self, mol):
        """计算分子的ADMET相关性质"""
        if mol is None:
            return {
                'MolecularWeight': None,
                'LogP': None,
                'TPSA': None,
                'HBD': None,
                'HBA': None,
                'RotatableBonds': None,
                'LipinskiPasses': None,
                'QED': None
            }
        
        try:
            # 分子量
            mw = Descriptors.MolWt(mol)
            # 脂水分配系数
            logp = Descriptors.MolLogP(mol)
            # 拓扑极性表面积
            tpsa = Descriptors.TPSA(mol)
            # 氢键供体
            hbd = Lipinski.NumHDonors(mol)
            # 氢键受体
            hba = Lipinski.NumHAcceptors(mol)
            # 可旋转键
            rot_bonds = Lipinski.NumRotatableBonds(mol)
            # 计算Lipinski规则符合情况
            lipinski_passes = 0
            lipinski_passes += 1 if mw <= 500 else 0
            lipinski_passes += 1 if logp <= 5 else 0
            lipinski_passes += 1 if hbd <= 5 else 0
            lipinski_passes += 1 if hba <= 10 else 0
            # 药物相似性评分
            qed = QED.qed(mol)
            
            return {
                'MolecularWeight': float(mw),
                'LogP': float(logp),
                'TPSA': float(tpsa),
                'HBD': int(hbd),
                'HBA': int(hba),
                'RotatableBonds': int(rot_bonds),
                'LipinskiPasses': int(lipinski_passes),
                'QED': float(qed)
            }
        except:
            return {
                'MolecularWeight': None,
                'LogP': None,
                'TPSA': None,
                'HBD': None,
                'HBA': None,
                'RotatableBonds': None,
                'LipinskiPasses': None,
                'QED': None
            }

    def batch_predict(self, smiles_list, id_list, batch_size=64, output_file='screening_results_simple.csv'):
        """
        简单的批量预测，不保存检查点，只保存最终结果
        
        Args:
            smiles_list (list): SMILES字符串列表
            id_list (list): 分子ID列表
            batch_size (int): 批次大小
            output_file (str): 结果输出文件
        
        Returns:
            tuple: (predictions, confidences) - 预测结果和置信度
        """
        all_predictions = [None] * len(smiles_list)
        all_confidences = [None] * len(smiles_list)
        all_admet_properties = [None] * len(smiles_list)

        indexed_smiles = list(enumerate(zip(smiles_list, id_list)))
        total_batches = (len(smiles_list) + batch_size - 1) // batch_size

        for i in range(0, len(indexed_smiles), batch_size):
            batch_num = i // batch_size + 1
            print(f"正在处理批次 {batch_num}/{total_batches}...")
            
            batch_indexed_smiles = indexed_smiles[i:i+batch_size]
            original_indices = [item[0] for item in batch_indexed_smiles]
            current_batch_smiles = [item[1][0] for item in batch_indexed_smiles]
            current_batch_ids = [item[1][1] for item in batch_indexed_smiles]

            # --- 数据预处理 --- 
            valid_graphs = []
            valid_smiles_for_llm = []
            valid_original_indices = []
            valid_batch_ids = []
            valid_mols = []

            for original_idx, smiles, mol_id in zip(original_indices, current_batch_smiles, current_batch_ids):
                mol = Chem.MolFromSmiles(smiles)
                if mol:
                    # 计算ADMET性质
                    admet_props = self.calculate_admet_properties(mol)
                    all_admet_properties[original_idx] = admet_props
                    
                    graph_data = mol_to_graph_data_obj_simple(
                        mol,
                        encoders=self.categorical_encoders,
                        atom_features=self.atom_features
                    )
                    valid_graphs.append(graph_data)
                    valid_smiles_for_llm.append(smiles)
                    valid_original_indices.append(original_idx)
                    valid_batch_ids.append(mol_id)
                    valid_mols.append(mol)
            
            if not valid_graphs:
                print("当前批次没有有效的分子，跳过...")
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

        # 完成所有批次后，保存最终结果
        self.save_results(id_list, smiles_list, all_predictions, all_confidences, all_admet_properties, output_file)
        print("推理完成，所有结果已保存！")
        return all_predictions, all_confidences

    def save_results(self, id_list, smiles_list, predictions, confidences, admet_properties, output_file):
        """保存预测结果和ADMET性质到CSV文件"""
        print(f"正在将结果写入 {output_file}...")
        # 创建一个DataFrame来存储结果
        # 先创建基础列
        data = {
            'ID': id_list,
            'SMILES': smiles_list,
            'Prediction': predictions,
            'Confidence': confidences
        }
        
        # 添加ADMET性质列
        admet_keys = ['MolecularWeight', 'LogP', 'TPSA', 'HBD', 'HBA', 'RotatableBonds', 'LipinskiPasses', 'QED']
        for key in admet_keys:
            data[key] = [admet[key] if admet is not None else None for admet in admet_properties]
        
        # 创建DataFrame
        df = pd.DataFrame(data)
        
        # 移除尚未处理的行
        df = df.dropna(subset=['Prediction'])
        
        # 保存到CSV
        df.to_csv(output_file, index=False)
        print(f"✓ 结果已保存到 {output_file}")


def screen_simple(smiles_file, model_type='gcn_llm', output_file='screening_results_simple.csv', batch_size=64):
    """从SMILES文件中读取并进行简单的虚拟筛选（无检查点）"""
    print(f"正在从 {smiles_file} 读取SMILES...")
    smiles_list, id_list = [], []
    with open(smiles_file, 'r') as f:
        for line in f:
            if line.strip():
                parts = line.strip().split()
                smiles_list.append(parts[0])
                id_list.append(parts[1] if len(parts) > 1 else '')
    print(f"读取完成，共 {len(smiles_list)} 个分子。")

    inference = BatchInferenceSimple(model_type)
    predictions, confidences = inference.batch_predict(
        smiles_list, id_list, batch_size, output_file
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='简单的批量分子筛选（含ADMET预测，无检查点）')
    parser.add_argument('--smiles_file', type=str, default=r'/root/autodl-tmp/gcn_llm_virtual_screening_complete/chembl_22_clean_1576904_sorted_std_final1', help='SMILES文件路径')
    parser.add_argument('--model_type', type=str, default='gcn_llm', choices=['gcn_llm', 'gcn_baseline'], help='模型类型')
    parser.add_argument('--output_file', type=str, default='screening_results_simple.csv', help='结果输出文件')
    parser.add_argument('--batch_size', type=int, default=64, help='批次大小')
    
    args = parser.parse_args()
    
    screen_simple(
        args.smiles_file,
        args.model_type,
        args.output_file,
        args.batch_size
    )