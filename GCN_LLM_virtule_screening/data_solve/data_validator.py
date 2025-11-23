import argparse
import os
import numpy as np
from rdkit import Chem

def validate_processed_data(sdf_path, smile_dic_path):
    """
    验证处理后的数据是否符合训练要求
    
    参数:
        sdf_path (str): SDF文件路径
        smile_dic_path (str): SMILES编码目录路径
    """
    print("开始验证数据...")
    
    # 验证SDF文件
    print(f"正在验证SDF文件: {sdf_path}")
    if not os.path.exists(sdf_path):
        print(f"错误: SDF文件不存在: {sdf_path}")
        return False
    
    supplier = Chem.SDMolSupplier(sdf_path)
    mol_count = 0
    activity_label_count = 0
    
    for mol in supplier:
        mol_count += 1 if mol is not None else 0
        if mol is not None and mol.HasProp('Activity_Label'):
            activity_label_count += 1
    
    print(f"SDF文件中有效分子数量: {mol_count}")
    print(f"带有活性标签的分子数量: {activity_label_count}")
    
    if mol_count == 0:
        print("错误: SDF文件中没有有效分子")
        return False
    
    if activity_label_count < mol_count:
        print(f"警告: 有 {mol_count - activity_label_count} 个分子缺少活性标签")
    
    # 验证SMILES编码
    dataset_dirs = [d for d in os.listdir(smile_dic_path) if os.path.isdir(os.path.join(smile_dic_path, d))]
    
    if not dataset_dirs:
        print(f"错误: SMILES编码目录为空: {smile_dic_path}")
        return False
    
    for dataset in dataset_dirs:
        dataset_path = os.path.join(smile_dic_path, dataset)
        smile_encode_path = os.path.join(dataset_path, "smile_encode.npy")
        valid_smiles_path = os.path.join(dataset_path, "valid_smiles.txt")
        
        print(f"正在验证数据集: {dataset}")
        
        # 验证SMILES编码文件
        if not os.path.exists(smile_encode_path):
            print(f"错误: SMILES编码文件不存在: {smile_encode_path}")
            continue
        
        # 验证有效SMILES列表
        if not os.path.exists(valid_smiles_path):
            print(f"错误: 有效SMILES列表不存在: {valid_smiles_path}")
            continue
        
        # 加载SMILES编码
        try:
            smile_encoded = np.load(smile_encode_path, allow_pickle=True)
            print(f"SMILES编码数量: {len(smile_encoded)}")
            print(f"SMILES编码维度: {smile_encoded[0].shape if len(smile_encoded) > 0 else 'N/A'}")
        except Exception as e:
            print(f"错误: 无法加载SMILES编码: {e}")
            continue
        
        # 加载有效SMILES列表
        try:
            with open(valid_smiles_path, 'r') as f:
                valid_smiles = f.readlines()
            valid_smiles = [s.strip() for s in valid_smiles]
            print(f"有效SMILES数量: {len(valid_smiles)}")
        except Exception as e:
            print(f"错误: 无法加载有效SMILES列表: {e}")
            continue
        
        # 验证数量是否匹配
        if len(smile_encoded) != len(valid_smiles):
            print(f"错误: SMILES编码数量 ({len(smile_encoded)}) 与有效SMILES数量 ({len(valid_smiles)}) 不匹配")
            continue
        
        print(f"数据集 {dataset} 验证通过!")
    
    print("数据验证完成!")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='验证处理后的数据是否符合训练要求')
    parser.add_argument('--sdf', required=True, help='SDF文件路径')
    parser.add_argument('--smile_dic', required=True, help='SMILES编码目录路径')
    
    args = parser.parse_args()
    validate_processed_data(args.sdf, args.smile_dic)