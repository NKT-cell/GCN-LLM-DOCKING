import pandas as pd
import numpy as np
import logging
from pathlib import Path

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def score_all_compounds(input_file, output_file, max_records=1000000):
    """
    对所有化合物进行评分并保存结果
    
    参数:
    input_file: 输入CSV文件路径
    output_file: 输出CSV文件路径
    max_records: 要保存的最大记录数
    """
    try:
        # 读取数据
        logger.info(f"读取数据从 {input_file}")
        df = pd.read_csv(input_file)
        logger.info(f"原始数据集大小: {df.shape[0]} 行, {df.shape[1]} 列")
        
        # 第一步：应用硬性过滤器
        logger.info("应用硬性过滤器...")
        
        # 创建过滤条件
        condition = (
            (df['Prediction'] == 1.0) &  # 只保留预测为活性的分子
            (df['Confidence'] >= 0.7) &   # 置信度阈值
            (df['LipinskiPasses'] >= 4) & # 完全符合利平斯基规则
            (df['MolecularWeight'] >= 150) & 
            (df['MolecularWeight'] <= 500) &  # 分子量范围
            (df['LogP'] >= -2) & 
            (df['LogP'] <= 5)  # LogP范围
        )
        
        # 应用过滤条件
        filtered_df = df[condition].copy()
        logger.info(f"通过初步过滤的化合物数量: {filtered_df.shape[0]}")
        
        # 如果过滤后没有化合物，直接返回
        if filtered_df.shape[0] == 0:
            logger.warning("没有化合物通过初步过滤!")
            # 仍然创建一个带有CompositeScore列的空的DataFrame
            df['CompositeScore'] = np.nan
            df.to_csv(output_file, index=False)
            logger.info(f"创建空的结果文件: {output_file}")
            return
        
        # 第二步：计算综合评分
        logger.info("计算综合评分...")
        
        # 设置权重
        W_conf = 0.4  # 置信度权重
        W_qed = 0.6   # QED权重
        
        # 初始化罚分
        penalties = np.zeros(filtered_df.shape[0])
        
        # 高LogP罚分 (LogP > 3)
        high_logp = filtered_df['LogP'] > 3
        penalties[high_logp] += (filtered_df.loc[high_logp, 'LogP'] - 3) * 0.1
        
        # 大分子量罚分 (MW > 400)
        high_mw = filtered_df['MolecularWeight'] > 400
        penalties[high_mw] += (filtered_df.loc[high_mw, 'MolecularWeight'] - 400) * 0.01
        
        # 计算综合评分
        filtered_df['CompositeScore'] = (
            filtered_df['Confidence'] * W_conf + 
            filtered_df['QED'] * W_qed - 
            penalties
        )
        
        # 按综合评分降序排序
        filtered_df.sort_values('CompositeScore', ascending=False, inplace=True)
        
        # 确定要保存的记录数量
        n_to_save = min(max_records, filtered_df.shape[0])
        
        # 保存结果
        filtered_df.to_csv(output_file, index=False)
        logger.info(f"成功保存 {n_to_save} 个化合物到 {output_file}")
        
        # 如果过滤后的化合物数量不足，记录警告
        if filtered_df.shape[0] < max_records:
            logger.warning(f"只有 {filtered_df.shape[0]} 个化合物通过过滤，少于要求的 {max_records} 个")
            
        # 对未通过过滤的化合物也计算评分（如果需要）
        # 这部分代码可以根据需要启用
        # unfiltered_df = df[~condition].copy()
        # if unfiltered_df.shape[0] > 0:
        #     unfiltered_df['CompositeScore'] = np.nan  # 或者计算一个不同的评分
        #     unfiltered_output = output_file.replace('.csv', '_unfiltered.csv')
        #     unfiltered_df.to_csv(unfiltered_output, index=False)
        #     logger.info(f"保存 {unfiltered_df.shape[0]} 个未通过过滤的化合物到 {unfiltered_output}")
            
    except Exception as e:
        logger.error(f"处理数据时发生错误: {str(e)}")
        raise

if __name__ == "__main__":
    # 设置文件路径
    input_file = r"G:\dolown\XODsecond.csv"  # 替换为您的输入文件路径
    output_file = "C:\\Users\\sfq35\\Desktop\\杨\\.codebuddy\\rules\\data\\scored_Dabc.csv"  # 输出文件路径
    
    # 执行评分
    score_all_compounds(input_file, output_file)