import argparse
import os
import numpy as np
from rdkit import Chem
import torch
from transformers import AutoTokenizer, AutoModel
import torch.nn as nn

class LLM_Model(nn.Module):
    def __init__(self, llm_name="seyonec/ChemBERTa-zinc-base-v1"):
        super(LLM_Model, self).__init__()
        print(f"正在加载ChemBERTa模型: {llm_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(llm_name)
        self.model = AutoModel.from_pretrained(llm_name)
        print("ChemBERTa模型加载完成!")

    def forward(self, smiles_list):
        inputs = self.tokenizer(smiles_list, return_tensors='pt', padding=True, truncation=True)
        outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1)

def get_smiles_from_supplier(supplier):
    """
    从RDKit分子供应商提取SMILES字符串
    """
    smiles = []
    for mol in supplier:
        if mol is not None:
            smile = Chem.MolToSmiles(mol)
            smiles.append(smile)
    return smiles

def encode_smiles_batch(smiles_batch, model):
    """
    批量编码SMILES字符串
    """
    with torch.no_grad():
        embeddings = model(smiles_batch)
        return [emb.detach().numpy() for emb in embeddings]

def generate_smiles_embeddings(sdf_path, output_dir, dataset_name, batch_size=32):
    """
    为SDF文件中的分子生成SMILES嵌入向量
    
    参数:
        sdf_path (str): 输入SDF文件路径
        output_dir (str): 输出目录路径
        dataset_name (str): 数据集名称
        batch_size (int): 批处理大小
    """
    print(f"正在读取SDF文件: {sdf_path}")
    supplier = Chem.SDMolSupplier(sdf_path)
    
    # 创建输出目录
    dataset_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    
    # 提取SMILES
    print("正在提取SMILES字符串...")
    smiles_list = get_smiles_from_supplier(supplier)
    print(f"提取到 {len(smiles_list)} 个有效SMILES")
    
    # 保存SMILES列表
    smiles_path = os.path.join(dataset_dir, "valid_smiles.txt")
    with open(smiles_path, 'w') as f:
        for smile in smiles_list:
            f.write(f"{smile}\n")
    print(f"SMILES列表已保存至: {smiles_path}")
    
    # 加载模型
    model = LLM_Model()
    
    # 批量编码SMILES
    print("正在生成SMILES嵌入向量...")
    smile_encoded = []
    for i in range(0, len(smiles_list), batch_size):
        batch = smiles_list[i:i+batch_size]
        print(f"处理批次 {i//batch_size + 1}/{(len(smiles_list) + batch_size - 1)//batch_size}")
        try:
            embeddings = encode_smiles_batch(batch, model)
            smile_encoded.extend(embeddings)
        except Exception as e:
            print(f"批次 {i//batch_size + 1} 处理失败: {e}")
            # 对失败的批次填充零向量
            for _ in range(len(batch)):
                smile_encoded.append(np.zeros(768))
    
    # 保存嵌入向量
    embeddings_path = os.path.join(dataset_dir, "smile_encode.npy")
    np.save(embeddings_path, np.array(smile_encoded))
    print(f"SMILES嵌入向量已保存至: {embeddings_path}")
    
    return len(smiles_list), len(smile_encoded)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='为SDF文件中的分子生成SMILES嵌入向量')
    parser.add_argument('--input', required=True, help='输入SDF文件路径')
    parser.add_argument('--output', required=True, help='输出目录路径')
    parser.add_argument('--dataset_name', required=True, help='数据集名称')
    parser.add_argument('--batch_size', type=int, default=32, help='批处理大小 (默认: 32)')
    
    args = parser.parse_args()
    generate_smiles_embeddings(args.input, args.output, args.dataset_name, args.batch_size)