import argparse
from rdkit import Chem
import numpy as np
import os

def add_activity_labels(sdf_path, output_path, ic50_col='ic50_nm', threshold=10000, label_name='Activity_Label'):
    """
    基于IC50值为分子添加活性标签
    
    参数:
        sdf_path (str): 输入SDF文件路径
        output_path (str): 输出SDF文件路径
        ic50_col (str): IC50列名
        threshold (float): 活性阈值（纳摩尔），小于等于此值为活性(1)，大于为非活性(0)
        label_name (str): 活性标签属性名
    """
    print(f"正在读取SDF文件: {sdf_path}")
    supplier = Chem.SDMolSupplier(sdf_path)
    
    # 创建输出目录（如果不存在）
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    
    # 创建输出文件
    writer = Chem.SDWriter(output_path)
    
    active_count = 0
    inactive_count = 0
    error_count = 0
    
    print(f"正在处理分子并添加活性标签 (阈值: {threshold} nM)...")
    for i, mol in enumerate(supplier):
        if mol is None:
            error_count += 1
            continue
            
        try:
            # 获取IC50值
            ic50_value = mol.GetProp(ic50_col)
            
            # 转换为浮点数
            try:
                ic50_float = float(ic50_value)
            except ValueError:
                # 处理特殊值，如 ">10000"（大于某值）
                if ic50_value.startswith('>'):
                    ic50_float = float(ic50_value[1:]) * 1.5  # 假设为标记值的1.5倍
                elif ic50_value.startswith('<'):
                    ic50_float = float(ic50_value[1:]) * 0.5  # 假设为标记值的0.5倍
                else:
                    print(f"警告: 无法解析IC50值 '{ic50_value}'，跳过分子 {i}")
                    error_count += 1
                    continue
            
            # 添加活性标签
            if ic50_float <= threshold:
                mol.SetProp(label_name, "1")
                active_count += 1
            else:
                mol.SetProp(label_name, "0")
                inactive_count += 1
                
            # 写入输出文件
            writer.write(mol)
            
        except KeyError:
            print(f"警告: 分子 {i} 缺少IC50列 '{ic50_col}'，跳过")
            error_count += 1
            continue
            
    writer.close()
    
    print(f"处理完成! 结果已保存至: {output_path}")
    print(f"活性分子: {active_count}")
    print(f"非活性分子: {inactive_count}")
    print(f"错误/跳过: {error_count}")
    
    return active_count, inactive_count, error_count

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='基于IC50值为分子添加活性标签')
    parser.add_argument('--input', required=True, help='输入SDF文件路径')
    parser.add_argument('--output', required=True, help='输出SDF文件路径')
    parser.add_argument('--ic50_col', default='ic50_nm', help='IC50列名 (默认: "ic50_nm")')
    parser.add_argument('--threshold', type=float, default=10000, help='活性阈值（纳摩尔），默认10000 nM (10 μM)')
    parser.add_argument('--label_name', default='Activity_Label', help='活性标签属性名 (默认: "Activity_Label")')
    
    args = parser.parse_args()
    add_activity_labels(args.input, args.output, args.ic50_col, args.threshold, args.label_name)