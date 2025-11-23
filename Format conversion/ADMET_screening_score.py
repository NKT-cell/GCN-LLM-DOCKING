import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import MolDraw2DCairo
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_and_preprocess_data(file_path):
    """加载和预处理数据"""
    df = pd.read_csv(file_path)
    
    # 处理缺失值 - 用列中位数填充数值列
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col].fillna(df[col].median(), inplace=True)
    
    # 处理非数值列
    non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
    for col in non_numeric_cols:
        if col != 'smiles':  # 保留SMILES列
            # 将警报列转换为布尔值
            if any(df[col].apply(lambda x: isinstance(x, str) and '[' in x)):
                df[col] = df[col].apply(lambda x: 0 if str(x) == "['-']" else 1)
    
    print(f"数据集加载完成，共 {len(df)} 个分子")
    # 确保所有数值列的数据类型正确
    numeric_columns = [
        'MW', 'logP', 'Caco2', 'logS', 'logVDss', 'CYP3A4-sub', 
        'QED', 'Synth', 'Lipinski', 'TPSA', 'f30',
        'score_herg', 'score_dili', 'score_ames', 'score_carc', 'SkinSen'
    ]
    
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    return df

def check_fatal_flaws(row):
    """检查致命缺陷"""
    flaws = []
    
    # PAINS, Chelating, BMS 警报
    if row.get('PAINS', 0) > 0 or row.get('Chelating', 0) > 0 or row.get('BMS', 0) > 0:
        flaws.append("化学反应性/毒性警报")
    
    # 严重毒性风险 - 修正列名
    if row.get('score_herg', 0) > 0.8:
        flaws.append("高hERG风险")
    if row.get('score_dili', 0) > 0.8:
        flaws.append("高肝毒性风险")
    if row.get('score_ames', 0) > 0.9:
        flaws.append("高致突变风险")
    
    # 药代动力学问题
    if row.get('Caco2', 0) < -6.0:
        flaws.append("极低渗透性")
    
    # 类药性问题
    
    try:
        mw_value = float(row.get('MW', 0))  # 转换为浮点数
        if mw_value > 600:
            flaws.append("分子量过大")
    except (ValueError, TypeError):
        pass  # 转换失败时跳过
    
    try:
        logP_value = float(row.get('logP', 0))  # 转换为浮点数
        if logP_value > 6 or logP_value < -2:
            flaws.append("logP极端")
    except (ValueError, TypeError):
        pass  # 转换失败时跳过
    
    return "; ".join(flaws) if flaws else "无"

def calculate_admet_score(row):
    """计算ADMET得分"""
    scores = {}
    
    # F30得分 - Sigmoid函数（添加类型转换）
    f30_value = row.get('f30', 0)
    try:
        f30 = float(f30_value)  # 转换为浮点数
        scores['F30'] = 100 * (1 / (1 + np.exp(-10 * (f30 - 0.6))))
    except (ValueError, TypeError):
        scores['F30'] = 0  # 转换失败时使用默认值
    
    # Caco2得分 - Sigmoid函数（添加类型转换）
    caco2_value = row.get('Caco2', -6.5)
    try:
        caco2 = float(caco2_value)  # 转换为浮点数
        scores['Caco2'] = 100 * (1 / (1 + np.exp(2 * (caco2 + 5.5))))
    except (ValueError, TypeError):
        scores['Caco2'] = 0  # 转换失败时使用默认值
    
    # logS得分 - 高斯函数（添加类型转换）
    logS_value = row.get('logS', -2.5)
    try:
        logS = float(logS_value)  # 转换为浮点数
        scores['logS'] = 100 * np.exp(-0.5 * ((logS + 2.5) / 1.5) ** 2)
    except (ValueError, TypeError):
        scores['logS'] = 0  # 转换失败时使用默认值
    
    # logVDss得分 - 线性函数（添加类型转换）
    logVDss_value = row.get('logVDss', 0)
    try:
        logVDss = float(logVDss_value)  # 转换为浮点数
        scores['logVDss'] = 100 * (1 - min(1, abs(logVDss) / 1.5))
    except (ValueError, TypeError):
        scores['logVDss'] = 0  # 转换失败时使用默认值
    
    # CYP3A4代谢得分 - Sigmoid函数（添加类型转换）
    cyp3a4_sub_value = row.get('CYP3A4-sub', 0.5)
    try:
        cyp3a4_sub = float(cyp3a4_sub_value)  # 转换为浮点数
        scores['CYP3A4'] = 100 * (1 - (1 / (1 + np.exp(-10 * (cyp3a4_sub - 0.5)))))
    except (ValueError, TypeError):
        scores['CYP3A4'] = 0  # 转换失败时使用默认值
    
    # 加权计算ADMET总分
    weights = {
        'F30': 0.3,
        'Caco2': 0.3,
        'logS': 0.2,
        'logVDss': 0.1,
        'CYP3A4': 0.1
    }
    
    admet_score = 0
    for key, score in scores.items():
        admet_score += score * weights[key]
    
    return admet_score, scores

def calculate_druglikeness_score(row):
    """计算类药性得分"""
    scores = {}
    
    # QED得分（添加类型转换）
    qed_value = row.get('QED', 0)
    try:
        qed = float(qed_value)  # 转换为浮点数
        scores['QED'] = 100 * qed
    except (ValueError, TypeError):
        scores['QED'] = 0  # 转换失败时使用默认值
    
    # 合成可及性得分（添加类型转换）
    sa_score_value = row.get('Synth', 5.5)
    try:
        sa_score = float(sa_score_value)  # 转换为浮点数
        scores['SA'] = 100 * (1 / (1 + np.exp(1.5 * (sa_score - 5.5))))
    except (ValueError, TypeError):
        scores['SA'] = 0  # 转换失败时使用默认值
    
    # Lipinski得分（添加类型转换）
    lipinski_value = row.get('Lipinski', 0)
    try:
        lipinski = float(lipinski_value)  # 转换为浮点数
        scores['Lipinski'] = 100 * lipinski
    except (ValueError, TypeError):
        scores['Lipinski'] = 0  # 转换失败时使用默认值
    
    # logP得分（添加类型转换）
    logP_value = row.get('logP', 3)
    try:
        logP = float(logP_value)  # 转换为浮点数
        scores['logP'] = 100 * np.exp(-0.5 * ((logP - 3) / 1.5) ** 2)
    except (ValueError, TypeError):
        scores['logP'] = 0  # 转换失败时使用默认值
    
    # TPSA得分（添加类型转换）
    tpsa_value = row.get('TPSA', 85)
    try:
        tpsa = float(tpsa_value)  # 转换为浮点数
        scores['TPSA'] = 100 * (1 - min(1, abs(tpsa - 85) / 100))
    except (ValueError, TypeError):
        scores['TPSA'] = 0  # 转换失败时使用默认值
    
    # 加权计算类药性总分
    weights = {
        'QED': 0.3,
        'SA': 0.2,
        'Lipinski': 0.1,
        'logP': 0.2,
        'TPSA': 0.2
    }
    
    druglikeness_score = 0
    for key, score in scores.items():
        druglikeness_score += score * weights[key]
    
    return druglikeness_score, scores

def calculate_toxicity_score(row):
    """计算毒性风险得分"""
    risk_scores = {}
    
    # 各项毒性风险 - 使用正确的列名
    herg = row.get('score_herg', 0)
    risk_scores['hERG'] = min(100, 40 * (herg / 0.2))
    
    dili = row.get('score_dili', 0)
    risk_scores['DILI'] = min(100, 30 * (dili / 0.2))
    
    ames = row.get('score_ames', 0)
    risk_scores['Ames'] = min(100, 20 * (ames / 0.1))
    
    carcinogenicity = row.get('score_carc', 0)
    risk_scores['Carcinogenicity'] = min(100, 10 * (carcinogenicity / 0.1))
    
    skin_sen = row.get('SkinSen', 0)  # 这个列名可能需要确认
    risk_scores['SkinSen'] = min(100, 10 * (skin_sen / 0.3))
    
    # 计算总毒性风险
    total_risk = sum(risk_scores.values())
    
    # 毒性得分是安全分，风险越高得分越低
    toxicity_score = max(0, 100 - total_risk)
    
    return toxicity_score, risk_scores

def calculate_final_score(admet_score, druglikeness_score, toxicity_score):
    """计算最终得分"""
    # 使用乘法公式确保没有短板
    return (admet_score ** 0.4) * (druglikeness_score ** 0.3) * (toxicity_score ** 0.3)

def evaluate_molecules(df):
    """评估所有分子"""
    results = []
    
    for idx, row in df.iterrows():
        # 检查致命缺陷
        fatal_flaws = check_fatal_flaws(row)
        
        # 计算各项得分
        admet_score, admet_breakdown = calculate_admet_score(row)
        druglikeness_score, druglikeness_breakdown = calculate_druglikeness_score(row)
        toxicity_score, toxicity_breakdown = calculate_toxicity_score(row)
        
        # 计算最终得分
        final_score = calculate_final_score(admet_score, druglikeness_score, toxicity_score)
        
        # 保存结果
        result = {
            'SMILES': row['smiles'],
            'Fatal_Flaws': fatal_flaws,
            'Final_Score': final_score,
            'ADMET_Score': admet_score,
            'Druglikeness_Score': druglikeness_score,
            'Toxicity_Score': toxicity_score,
            **admet_breakdown,
            **druglikeness_breakdown,
            **toxicity_breakdown
        }
        
        results.append(result)
    
    return pd.DataFrame(results)

def visualize_results(results_df):
    """可视化结果"""
    # 创建可视化文件夹
    import os
    os.makedirs('visualization', exist_ok=True)
    
    # 1. 最终得分分布
    plt.figure(figsize=(10, 6))
    plt.hist(results_df['Final_Score'], bins=30, alpha=0.7, color='skyblue')
    plt.axvline(x=results_df['Final_Score'].median(), color='red', linestyle='--', label='中位数')
    plt.xlabel('最终得分')
    plt.ylabel('分子数量')
    plt.title('分子最终得分分布')
    plt.legend()
    plt.savefig('Final/visualization/score_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 三个主要得分的相关性热图
    plt.figure(figsize=(8, 6))
    correlation = results_df[['ADMET_Score', 'Druglikeness_Score', 'Toxicity_Score']].corr()
    sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0)
    plt.title('得分相关性热图')
    plt.savefig('Final/visualization/score_correlation.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. 前N个分子的得分雷达图示例（前5个）
    top_molecules = results_df.nlargest(5, 'Final_Score')
    categories = ['ADMET', '类药性', '毒性']
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    for idx, (_, row) in enumerate(top_molecules.iterrows()):
        values = [row['ADMET_Score'], row['Druglikeness_Score'], row['Toxicity_Score']]
        values += values[:1]  # 闭合雷达图
        
        angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # 闭合雷达图
        
        ax.plot(angles, values, 'o-', linewidth=2, label=f'分子 {idx+1}')
        ax.fill(angles, values, alpha=0.1)
    
    ax.set_thetagrids(np.degrees(angles[:-1]), categories)
    ax.set_ylim(0, 100)
    ax.set_title('前5个分子的得分雷达图')
    ax.legend(loc='upper right')
    plt.savefig('Final/visualization/top5_radar.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. 绘制前20个分子的结构
    top_20_smiles = results_df.nlargest(20, 'Final_Score')['SMILES'].tolist()
    mols = [Chem.MolFromSmiles(smiles) for smiles in top_20_smiles]
    
    # 创建分子网格图像
    img = Draw.MolsToGridImage(
        mols, 
        molsPerRow=5, 
        subImgSize=(200, 200),
        legends=[f"Rank {i+1}" for i in range(20)]
    )
    img.save('Final/visualization/top20_molecules.png')

def main():
    # 创建Final文件夹
    import os
    final_dir = 'Final'
    if not os.path.exists(final_dir):
        os.makedirs(final_dir)
    
    # 创建Final/visualization子文件夹
    vis_dir = os.path.join(final_dir, 'visualization')
    if not os.path.exists(vis_dir):
        os.makedirs(vis_dir)
    
    # 加载数据
    df = load_and_preprocess_data(r'C:\Users\sfq35\Desktop\杨\Gabc.csv')
    
    # 评估分子
    print("开始评估分子...")
    results_df = evaluate_molecules(df)
    
    # 排序并选择前90个分子
    results_df = results_df.sort_values('Final_Score', ascending=False)
    top_90 = results_df.head(90)
    
    # 保存结果到Final文件夹
    top_90.to_csv(os.path.join(final_dir, 'top_90_molecules.csv'), index=False)
    results_df.to_csv(os.path.join(final_dir, 'all_molecules_scores.csv'), index=False)
    
    # 可视化结果
    print("生成可视化结果...")
    visualize_results(results_df)
    
    # 打印摘要
    print(f"\n评估完成！")
    print(f"总分子数: {len(results_df)}")
    print(f"有致命缺陷的分子数: {len(results_df[results_df['Fatal_Flaws'] != '无'])}")
    print(f"前90个分子的得分范围: {top_90['Final_Score'].min():.2f} - {top_90['Final_Score'].max():.2f}")
    print(f"前90个分子的平均ADMET得分: {top_90['ADMET_Score'].mean():.2f}")
    print(f"前90个分子的平均类药性得分: {top_90['Druglikeness_Score'].mean():.2f}")
    print(f"前90个分子的平均毒性得分: {top_90['Toxicity_Score'].mean():.2f}")
    
    # 显示前10个分子
    print("\n前10个分子:")
    print(top_90[['SMILES', 'Final_Score', 'ADMET_Score', 'Druglikeness_Score', 'Toxicity_Score', 'Fatal_Flaws']].head(10).to_string(index=False))
    
    print("\n结果已保存到:")
    print(f"- {os.path.join(final_dir, 'top_90_molecules.csv')} (前90个分子的详细评分)")
    print(f"- {os.path.join(final_dir, 'all_molecules_scores.csv')} (所有分子的评分)")
    print(f"- {vis_dir}/ (可视化图表)")

if __name__ == "__main__":
    main()