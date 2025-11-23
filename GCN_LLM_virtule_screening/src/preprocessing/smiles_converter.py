import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Draw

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
        return True
    return False

def smiles_to_3d(smiles, output_path, format='sdf'):
    """
    将SMILES字符串转换为3D分子结构
    :param smiles: SMILES字符串
    :param output_path: 输出文件路径
    :param format: 输出格式(sdf/mol/pdb)
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol)
        AllChem.UFFOptimizeMolecule(mol)
        
        if format == 'sdf':
            writer = Chem.SDWriter(output_path)
            writer.write(mol)
            writer.close()
        elif format == 'mol':
            Chem.MolToMolFile(mol, output_path)
        elif format == 'pdb':
            Chem.MolToPDBFile(mol, output_path)
        return True
    return False

def batch_convert(input_csv, output_dir, dimension='3d', format='sdf'):
    """
    批量转换CSV文件中的SMILES
    :param input_csv: 输入CSV文件路径
    :param output_dir: 输出目录
    :param dimension: 2d或3d
    :param format: 输出格式
    """
    df = pd.read_csv(input_csv)
    for i, row in df.iterrows():
        smile = row['smiles']
        output_path = f"{output_dir}/mol_{i}.{format}"
        if dimension == '2d':
            smiles_to_2d(smile, output_path)
        else:
            smiles_to_3d(smile, output_path, format)

if __name__ == "__main__":
    # 示例用法
    smiles_to_2d("CC(C)(C)OC(=O)N[C@@H](CC1=CC=CC=C1)C(=O)O", "ethanol_2d1.png")
    smiles_to_3d("CC(C)(C)OC(=O)N[C@@H](CC1=CC=CC=C1)C(=O)O", "ethanol_3d1.sdf")