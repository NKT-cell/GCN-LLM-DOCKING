import argparse
import pandas as pd
import os

from chembl_webresource_client.new_client import new_client

def download_chembl_data(target, output_path, max_results=1000):
    print(f"正在从ChEMBL下载 {target} 相关数据...")
    
    try:
        activity = new_client.activity
        target_client = new_client.target
        
        # 搜索所有匹配目标
        targets = target_client.search(target).only(['target_chembl_id', 'pref_name'])
        if not targets:
            print(f"未找到目标蛋白: {target}")
            return None
        
        all_activities = []
        for t in targets:
            target_id = t['target_chembl_id']
            print(f"查询目标: {t['pref_name']} ({target_id})")
            
            activities = activity.filter(
                target_chembl_id=target_id,
                standard_type='IC50',
                pchembl_value__isnull=False
            ).only([
                'canonical_smiles', 'standard_value', 'molecule_chembl_id',
                'target_chembl_id', 'target_pref_name', 'standard_relation',
                'standard_units', 'pchembl_value'
            ])
            
            all_activities.extend(activities)
            if len(all_activities) >= max_results:
                break
        
        all_activities = all_activities[:max_results]  # 限制总数
        
        if not all_activities:
            print("未找到相关活动数据")
            return None
        
        print(f"下载完成! 获取到 {len(all_activities)} 条记录")
        
        # 转换为DataFrame
        df = pd.DataFrame.from_records(all_activities)
        
        # 重命名列
        df = df.rename(columns={
            'canonical_smiles': 'smiles',
            'standard_value': 'ic50_nm',
            'molecule_chembl_id': 'molecule_id',
            'target_chembl_id': 'target_id',
            'target_pref_name': 'target_name'
        })
        
        # 选择需要的列（过滤缺失）
        columns_to_keep = [
            'smiles', 'ic50_nm', 'molecule_id', 'target_id', 'target_name',
            'standard_relation', 'standard_units', 'pchembl_value'
        ]
        df = df[[col for col in columns_to_keep if col in df.columns]]
        
        # 移除重复或无效行
        df = df.dropna(subset=['smiles']).drop_duplicates(subset=['molecule_id'])
        
        # 创建输出目录
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        
        # 保存CSV
        df.to_csv(output_path, index=False)
        print(f"数据已保存至: {output_path}")
        return df
        
    except Exception as e:
        print(f"下载失败: {e}")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='从ChEMBL下载目标蛋白的化合物数据')
    parser.add_argument('--target', required=True, help='目标蛋白名称（如 "HDAC"）')
    parser.add_argument('--output', required=True, help='输出CSV文件路径')
    parser.add_argument('--max_results', type=int, default=1000, help='最大结果数量 (默认: 1000)')
    
    args = parser.parse_args()
    download_chembl_data(args.target, args.output, args.max_results)