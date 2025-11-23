import pandas as pd
from rdkit import Chem
from rdkit.Chem import PandasTools

def convert_to_sdf(csv_path, sdf_output_path):
    # 读取CSV数据（假设有smiles和ic50两列）
    df = pd.read_csv(csv_path)
    
    # 添加ROMol列（RDKit分子对象）
    df['ROMol'] = df['smiles'].apply(Chem.MolFromSmiles)
    
    # 保存为SDF
    PandasTools.WriteSDF(
        df, 
        sdf_output_path,
        properties=list(df.columns),
        molColName='ROMol'
    )

# 示例用法
if __name__ == "__main__":
    convert_to_sdf('your_data.csv', 'data/raw/custom_data.sdf')