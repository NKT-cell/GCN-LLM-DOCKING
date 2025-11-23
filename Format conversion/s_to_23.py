import argparse
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
import os
import pandas as pd
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
import sys


def smiles_to_2d(smiles, output_path):
    """
    将SMILES字符串转换为2D分子结构并保存为图片
    :param smiles: SMILES字符串
    :param output_path: 输出图片路径
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        img = Draw.MolToImage(mol, size=(300, 300))
        img.save(output_path)
        print(f"已保存2D结构到: {output_path}")
        return True
    print("无法解析SMILES字符串以生成2D结构")
    return False


def smiles_to_3d(smiles, output_path):
    """
    将SMILES字符串转换为3D分子结构并保存为SDF文件
    :param smiles: SMILES字符串
    :param output_path: 输出SDF文件路径
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol)
        AllChem.UFFOptimizeMolecule(mol)
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        
        try:
            writer = Chem.SDWriter(output_path)
            writer.write(mol)
            writer.close()
            print(f"已保存3D结构到: {output_path}")
            return True
        except Exception as e:
            print(f"保存3D结构时出错: {e}")
            return False
    print("无法解析SMILES字符串以生成3D结构")
    return False


def process_single_smiles(smiles, output_base="molecule", directory="."):
    """处理单个SMILES字符串"""
    # 确保目录路径使用正斜杠，避免路径问题
    directory = directory.replace('\\', '/')
    os.makedirs(directory, exist_ok=True)
    
    output_2d = os.path.join(directory, f'{output_base}_2d.png').replace('\\', '/')
    output_3d = os.path.join(directory, f'{output_base}_3d.sdf').replace('\\', '/')
    
    success_2d = smiles_to_2d(smiles, output_2d)
    success_3d = smiles_to_3d(smiles, output_3d)
    
    if success_2d and success_3d:
        print("转换完成！")
        return True
    else:
        print("转换部分或全部失败。")
        return False


def process_csv_file(csv_path, smiles_column="SMILES", output_directory="batch_output"):
    """批量处理CSV文件中的SMILES字符串"""
    try:
        df = pd.read_csv(csv_path)
        if smiles_column not in df.columns:
            print(f"错误：CSV文件中找不到'{smiles_column}'列")
            return False
        
        output_directory = output_directory.replace('\\', '/')
        os.makedirs(output_directory, exist_ok=True)
        
        success_count = 0
        total_count = len(df)
        
        for index, row in df.iterrows():
            smiles = row[smiles_column]
            if pd.notna(smiles) and isinstance(smiles, str):
                molecule_id = f"molecule_{index}"
                if "ID" in df.columns and pd.notna(row["ID"]):
                    molecule_id = str(row["ID"])
                
                print(f"处理第 {index + 1}/{total_count} 个分子: {molecule_id}")
                
                if process_single_smiles(smiles, molecule_id, output_directory):
                    success_count += 1
        
        print(f"批量处理完成！成功处理 {success_count}/{total_count} 个分子")
        return True
        
    except Exception as e:
        print(f"处理CSV文件时出错: {e}")
        return False


def interactive_mode():
    """交互式模式：通过对话框输入"""
    root = tk.Tk()
    root.withdraw()  # 隐藏主窗口
    
    print("=== SMILES转换工具交互模式 ===")
    print("请选择处理模式:")
    print("1. 输入单个SMILES字符串")
    print("2. 选择CSV文件进行批量处理")
    
    choice = simpledialog.askstring("模式选择", "请输入选项 (1 或 2):")
    
    if choice == "1":
        # 单个SMILES处理
        smiles = simpledialog.askstring("SMILES输入", "请输入SMILES字符串:")
        if smiles:
            output_name = simpledialog.askstring("输出名称", "请输入输出文件基本名称:", initialvalue="molecule")
            output_dir = filedialog.askdirectory(title="选择保存目录", mustexist=True)
            if not output_dir:
                output_dir = "."
            
            # 确保路径使用正斜杠
            output_dir = output_dir.replace('\\', '/')
            
            process_single_smiles(smiles, output_name, output_dir)
            messagebox.showinfo("完成", "转换完成！")
        
    elif choice == "2":
        # 批量处理
        csv_file = filedialog.askopenfilename(
            title="选择CSV文件",
            filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")]
        )
        if csv_file:
            output_dir = filedialog.askdirectory(title="选择输出目录", mustexist=True)
            if not output_dir:
                output_dir = "batch_output"
            
            # 确保路径使用正斜杠
            output_dir = output_dir.replace('\\', '/')
            
            # 询问SMILES列名
            smiles_col = simpledialog.askstring("列名设置", "请输入SMILES列的列名:", initialvalue="SMILES")
            
            process_csv_file(csv_file, smiles_col, output_dir)
            messagebox.showinfo("完成", "批量处理完成！")
    
    else:
        messagebox.showerror("错误", "无效的选择！")
    
    root.destroy()


def main():
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='将SMILES字符串转换为2D PNG和3D SDF格式文件')
    parser.add_argument('smiles', type=str, nargs='?', help='输入的SMILES字符串（可选）')
    parser.add_argument('-o', '--output', type=str, default='molecule', help='输出文件的基本名称（不包含扩展名）')
    parser.add_argument('-d', '--directory', type=str, default='.', help='输出文件的保存目录')
    parser.add_argument('-f', '--file', type=str, help='CSV文件路径（批量处理模式）')
    parser.add_argument('-c', '--column', type=str, default='SMILES', help='CSV文件中SMILES列的列名')
    parser.add_argument('-i', '--interactive', action='store_true', help='启动交互式模式')
    
    # 解析命令行参数
    args = parser.parse_args()
    
    if args.interactive:
        # 交互式模式
        interactive_mode()
    elif args.file:
        # 批量处理模式
        process_csv_file(args.file, args.column, args.directory)
    elif args.smiles:
        # 单个SMILES处理模式
        process_single_smiles(args.smiles, args.output, args.directory)
    else:
        # 如果没有参数，也进入交互式模式
        interactive_mode()


if __name__ == "__main__":
    main()