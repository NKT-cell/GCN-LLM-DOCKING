import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors
import os
import json
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings("ignore")

# 导入项目模块
from src.models.gcn_llm_model import GCN_LLM
from src.models.gcn_model import GCN
from src.config import load_model_params
from src.preprocessing.prepare_data import prepare_dataloaders

class VirtualScreeningApp:
    """
    虚拟筛选应用类
    用于使用训练好的GCN和GCN+LLM模型进行药物发现研究
    """
    
    def __init__(self):
        """初始化虚拟筛选应用"""
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {self.device}")
        
        # 加载模型参数
        self.model_params = load_model_params("data/raw/model_graph_params.json")
        
        # 初始化模型
        self.gcn_llm_model = None
        self.gcn_baseline_model = None
        self.load_models()
        
        # 结果存储
        self.screening_results = []
        
    def load_models(self):
        """加载训练好的模型"""
        print("正在加载模型...")
        
        # 获取数据以确定模型参数
        SD_FILE = "data/raw/processed_ic50_data.sdf"
        SUP_NAME = "HDAC_IC50_Data"
        train_dataset, _ = prepare_dataloaders(SD_FILE, SUP_NAME)
        
        # 加载GCN+LLM模型
        self.gcn_llm_model = GCN_LLM(
            num_node_features=train_dataset.dataset[0].x.shape[1],
            num_classes=self.model_params['num_classe'],
            hidden_channels=self.model_params['hidden_channels'],
            smile_llm_dim=train_dataset.dataset[0].smile_mol.shape[1]
        ).to(self.device)
        
        # 加载GCN基线模型
        self.gcn_baseline_model = GCN(
            num_node_features=train_dataset.dataset[0].x.shape[1],
            num_classes=self.model_params['num_classe'],
            hidden_channels=self.model_params['hidden_channels']
        ).to(self.device)
        
        # 加载模型权重
        self.load_model_weights()
        
    def load_model_weights(self):
        """加载模型权重"""
        # 加载GCN+LLM模型权重
        gcn_llm_path = "saved_models/gcn_llm_model.pth"
        if os.path.exists(gcn_llm_path):
            checkpoint = torch.load(gcn_llm_path, map_location=self.device)
            self.gcn_llm_model.load_state_dict(checkpoint['model_state_dict'])
            self.gcn_llm_model.eval()
            print(f"✓ GCN+LLM模型加载成功 (测试准确率: {checkpoint['test_acc']:.3f})")
        
        # 加载GCN基线模型权重
        gcn_baseline_path = "saved_models/gcn_baseline_model.pth"
        if os.path.exists(gcn_baseline_path):
            checkpoint = torch.load(gcn_baseline_path, map_location=self.device)
            self.gcn_baseline_model.load_state_dict(checkpoint['model_state_dict'])
            self.gcn_baseline_model.eval()
            print(f"✓ GCN基线模型加载成功 (测试准确率: {checkpoint['test_acc']:.3f})")
    
    def predict_molecule(self, smiles: str) -> Dict:
        """
        对单个分子进行预测
        Args:
            smiles: SMILES字符串
        Returns:
            包含预测结果的字典
        """
        try:
            # 验证SMILES
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return {
                    'smiles': smiles,
                    'valid': False,
                    'error': '无效的SMILES字符串'
                }
            
            # 计算分子描述符
            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd = Descriptors.NumHDonors(mol)
            hba = Descriptors.NumHAcceptors(mol)
            tpsa = Descriptors.TPSA(mol)
            
            # 这里需要完整的图数据转换
            # 简化示例，实际使用时需要调用完整的数据预处理流程
            from src.preprocessing.preprocess import smiles_to_graph_data
            from src.preprocessing.smiles_llm import get_smiles_embedding
            
            graph_data = smiles_to_graph_data(smiles)
            smiles_embedding = get_smiles_embedding(smiles)
            
            # GCN+LLM预测
            with torch.no_grad():
                gcn_llm_output = self.gcn_llm_model(
                    graph_data.x.to(self.device),
                    graph_data.edge_index.to(self.device),
                    torch.zeros(graph_data.x.size(0), dtype=torch.long).to(self.device),
                    torch.tensor(smiles_embedding, dtype=torch.float32).unsqueeze(0).to(self.device)
                )
                
                gcn_baseline_output = self.gcn_baseline_model(
                    graph_data.x.to(self.device),
                    graph_data.edge_index.to(self.device),
                    torch.zeros(graph_data.x.size(0), dtype=torch.long).to(self.device)
                )
            
            # 获取预测结果
            gcn_llm_probs = F.softmax(gcn_llm_output, dim=1)
            gcn_baseline_probs = F.softmax(gcn_baseline_output, dim=1)
            
            gcn_llm_pred = torch.argmax(gcn_llm_output, dim=1).item()
            gcn_baseline_pred = torch.argmax(gcn_baseline_output, dim=1).item()
            
            gcn_llm_conf = gcn_llm_probs[0][gcn_llm_pred].item()
            gcn_baseline_conf = gcn_baseline_probs[0][gcn_baseline_pred].item()
            
            return {
                'smiles': smiles,
                'valid': True,
                'molecular_weight': mw,
                'logp': logp,
                'hydrogen_bond_donors': hbd,
                'hydrogen_bond_acceptors': hba,
                'tpsa': tpsa,
                'gcn_llm_prediction': gcn_llm_pred,
                'gcn_llm_confidence': gcn_llm_conf,
                'gcn_baseline_prediction': gcn_baseline_pred,
                'gcn_baseline_confidence': gcn_baseline_conf,
                'consensus_prediction': 1 if (gcn_llm_pred + gcn_baseline_pred) >= 1 else 0,
                'consensus_confidence': (gcn_llm_conf + gcn_baseline_conf) / 2
            }
            
        except Exception as e:
            return {
                'smiles': smiles,
                'valid': False,
                'error': str(e)
            }
    
    def screen_compound_library(self, smiles_list: List[str], 
                               output_file: str = "screening_results.csv") -> pd.DataFrame:
        """
        对化合物库进行虚拟筛选
        Args:
            smiles_list: SMILES字符串列表
            output_file: 输出文件名
        Returns:
            筛选结果DataFrame
        """
        print(f"开始虚拟筛选 {len(smiles_list)} 个化合物...")
        
        results = []
        for i, smiles in enumerate(smiles_list):
            if (i + 1) % 100 == 0:
                print(f"已处理 {i + 1}/{len(smiles_list)} 个化合物...")
            
            result = self.predict_molecule(smiles)
            results.append(result)
        
        # 转换为DataFrame
        df = pd.DataFrame(results)
        
        # 保存结果
        df.to_csv(output_file, index=False)
        print(f"筛选结果已保存到: {output_file}")
        
        # 统计结果
        self.analyze_screening_results(df)
        
        return df
    
    def analyze_screening_results(self, df: pd.DataFrame):
        """分析筛选结果"""
        print("\n=== 虚拟筛选结果分析 ===")
        
        # 基本统计
        total_compounds = len(df)
        valid_compounds = len(df[df['valid'] == True])
        invalid_compounds = total_compounds - valid_compounds
        
        print(f"总化合物数: {total_compounds}")
        print(f"有效化合物数: {valid_compounds}")
        print(f"无效化合物数: {invalid_compounds}")
        
        if valid_compounds > 0:
            valid_df = df[df['valid'] == True]
            
            # 预测结果统计
            gcn_llm_actives = len(valid_df[valid_df['gcn_llm_prediction'] == 1])
            gcn_baseline_actives = len(valid_df[valid_df['gcn_baseline_prediction'] == 1])
            consensus_actives = len(valid_df[valid_df['consensus_prediction'] == 1])
            
            print(f"\n预测为活性化合物的数量:")
            print(f"  GCN+LLM模型: {gcn_llm_actives} ({gcn_llm_actives/valid_compounds*100:.1f}%)")
            print(f"  GCN基线模型: {gcn_baseline_actives} ({gcn_baseline_actives/valid_compounds*100:.1f}%)")
            print(f"  共识预测: {consensus_actives} ({consensus_actives/valid_compounds*100:.1f}%)")
            
            # 分子性质分析
            print(f"\n分子性质统计:")
            print(f"  平均分子量: {valid_df['molecular_weight'].mean():.2f}")
            print(f"  平均LogP: {valid_df['logp'].mean():.2f}")
            print(f"  平均TPSA: {valid_df['tpsa'].mean():.2f}")
            
            # 生成可视化
            self.generate_screening_visualizations(valid_df)
    
    def generate_screening_visualizations(self, df: pd.DataFrame):
        """生成筛选结果可视化"""
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 预测结果分布
        models = ['GCN+LLM', 'GCN基线', '共识预测']
        predictions = [
            len(df[df['gcn_llm_prediction'] == 1]),
            len(df[df['gcn_baseline_prediction'] == 1]),
            len(df[df['consensus_prediction'] == 1])
        ]
        
        ax1.bar(models, predictions, color=['skyblue', 'lightcoral', 'lightgreen'])
        ax1.set_title('各模型预测的活性化合物数量')
        ax1.set_ylabel('化合物数量')
        
        # 2. 置信度分布
        ax2.hist(df['gcn_llm_confidence'], bins=20, alpha=0.7, label='GCN+LLM', color='skyblue')
        ax2.hist(df['gcn_baseline_confidence'], bins=20, alpha=0.7, label='GCN基线', color='lightcoral')
        ax2.set_title('预测置信度分布')
        ax2.set_xlabel('置信度')
        ax2.set_ylabel('频次')
        ax2.legend()
        
        # 3. 分子量 vs LogP
        active_df = df[df['consensus_prediction'] == 1]
        inactive_df = df[df['consensus_prediction'] == 0]
        
        ax3.scatter(inactive_df['molecular_weight'], inactive_df['logp'], 
                   alpha=0.6, label='非活性', color='lightgray')
        ax3.scatter(active_df['molecular_weight'], active_df['logp'], 
                   alpha=0.8, label='活性', color='red')
        ax3.set_title('分子量 vs LogP (共识预测)')
        ax3.set_xlabel('分子量')
        ax3.set_ylabel('LogP')
        ax3.legend()
        
        # 4. 分子性质分布
        properties = ['molecular_weight', 'logp', 'tpsa']
        property_names = ['分子量', 'LogP', 'TPSA']
        
        for i, (prop, name) in enumerate(zip(properties, property_names)):
            ax4.hist(df[prop], bins=20, alpha=0.7, label=name)
        
        ax4.set_title('分子性质分布')
        ax4.set_xlabel('数值')
        ax4.set_ylabel('频次')
        ax4.legend()
        
        plt.tight_layout()
        plt.savefig('screening_visualization.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("可视化图表已保存到: screening_visualization.png")
    
    def find_hit_compounds(self, df: pd.DataFrame, 
                          min_confidence: float = 0.8,
                          max_mw: float = 500,
                          min_logp: float = 1.0,
                          max_logp: float = 5.0) -> pd.DataFrame:
        """
        筛选命中化合物
        Args:
            df: 筛选结果DataFrame
            min_confidence: 最小置信度
            max_mw: 最大分子量
            min_logp: 最小LogP
            max_logp: 最大LogP
        Returns:
            命中化合物DataFrame
        """
        valid_df = df[df['valid'] == True]
        
        # 应用筛选条件
        hits = valid_df[
            (valid_df['consensus_prediction'] == 1) &
            (valid_df['consensus_confidence'] >= min_confidence) &
            (valid_df['molecular_weight'] <= max_mw) &
            (valid_df['logp'] >= min_logp) &
            (valid_df['logp'] <= max_logp)
        ]
        
        print(f"\n=== 命中化合物筛选 ===")
        print(f"筛选条件:")
        print(f"  共识预测为活性: 是")
        print(f"  最小置信度: {min_confidence}")
        print(f"  最大分子量: {max_mw}")
        print(f"  LogP范围: {min_logp} - {max_logp}")
        print(f"命中化合物数量: {len(hits)}")
        
        if len(hits) > 0:
            # 按置信度排序
            hits_sorted = hits.sort_values('consensus_confidence', ascending=False)
            
            # 保存命中化合物
            hits_sorted.to_csv('hit_compounds.csv', index=False)
            print("命中化合物已保存到: hit_compounds.csv")
            
            return hits_sorted
        
        return pd.DataFrame()

def main():
    """主函数 - 虚拟筛选应用示例"""
    print("=== GCN+LLM 虚拟筛选应用 ===")
    
    # 初始化应用
    app = VirtualScreeningApp()
    
    # 示例化合物库 (实际应用中可以从文件读取)
    example_compounds = [
        "CC(C)(C)OC(=O)N[C@@H](CC1=CC=CC=C1)C(=O)O",
        "CC(C)(C)OC(=O)N[C@@H](CC1=CC=CC=C1)C(=O)N",
        "CC(C)(C)OC(=O)N[C@@H](CC1=CC=CC=C1)C(=O)CC",
        "CC(C)(C)OC(=O)N[C@@H](CC1=CC=CC=C1)C(=O)CCC",
        "CC(C)(C)OC(=O)N[C@@H](CC1=CC=CC=C1)C(=O)CCCC",
        # 可以添加更多化合物...
    ]
    
    print(f"\n开始对 {len(example_compounds)} 个化合物进行虚拟筛选...")
    
    # 执行虚拟筛选
    results_df = app.screen_compound_library(example_compounds)
    
    # 筛选命中化合物
    hits = app.find_hit_compounds(results_df)
    
    if len(hits) > 0:
        print(f"\n前5个命中化合物:")
        print(hits[['smiles', 'consensus_confidence', 'molecular_weight', 'logp']].head())
    
    print("\n虚拟筛选完成!")

if __name__ == "__main__":
    main() 