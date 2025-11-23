import pandas as pd
from rdkit import Chem
from rdkit.Chem import PandasTools
import argparse
import os

def convert_to_sdf(csv_path, sdf_output_path, smiles_col='smiles'):
    """
    将CSV文件转换为SDF格式
    
    参数:
        csv_path (str): 输入CSV文件路径
        sdf_output_path (str): 输出SDF文件路径
        smiles_col (str): SMILES列名
    """
    print(f"正在读取CSV文件: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # 检查必要的列是否存在
    if smiles_col not in df.columns:
        raise ValueError(f"CSV文件中缺少SMILES列: {smiles_col}")
    
    print(f"CSV文件包含 {len(df)} 行数据")
    
    # 添加ROMol列（RDKit分子对象）
    print("正在转换SMILES为RDKit分子对象...")
    df['ROMol'] = df[smiles_col].apply(lambda x: Chem.MolFromSmiles(x) if pd.notnull(x) else None)
    
    # 过滤无效分子
    valid_mols = df['ROMol'].notnull()
    print(f"有效分子数量: {valid_mols.sum()} / {len(df)}")
    df = df[valid_mols].reset_index(drop=True)
    
    # 创建输出目录（如果不存在）
    os.makedirs(os.path.dirname(os.path.abspath(sdf_output_path)), exist_ok=True)
    
    # 保存为SDF
    print(f"正在保存SDF文件: {sdf_output_path}")
    PandasTools.WriteSDF(
        df, 
        sdf_output_path,
        properties=list(df.columns),
        molColName='ROMol'
    )
    print(f"转换完成! SDF文件已保存至: {sdf_output_path}")
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='将CSV文件转换为SDF格式')
    parser.add_argument('--input', required=True, help='输入CSV文件路径')
    parser.add_argument('--output', required=True, help='输出SDF文件路径')
    parser.add_argument('--smiles_col', default='smiles', help='SMILES列名 (默认: "smiles")')
    
    args = parser.parse_args()
    convert_to_sdf(args.input, args.output, args.smiles_col)