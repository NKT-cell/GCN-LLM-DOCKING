import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from rdkit import Chem
from rdkit.Chem import SDMolSupplier, Draw
import warnings
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime
import json
import random

# 忽略RDKit警告 - 避免化学分子处理时的冗余警告
warnings.filterwarnings("ignore", category=DeprecationWarning)

def generate_results_report(results):
    """生成完整的训练结果报告
    包含JSON格式指标、CSV对比表格和可视化图表
    Args:
        results (dict): 包含训练和测试指标的嵌套字典
                        结构: {模型名称: {指标名称: 指标值列表}}
    """
    # 创建结果目录（如果不存在）
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    # 保存训练历史到JSON文件
    with open(os.path.join(results_dir, 'training_results.json'), 'w') as f:
        # 转换numpy数组为列表以便JSON序列化
        json_results = {}
        for model_name, metrics in results.items():
            json_results[model_name] = {}
            for metric_name, values in metrics.items():
                json_results[model_name][metric_name] = [float(v) for v in values]
        json.dump(json_results, f, indent=2)
    
    # 生成CSV报告
    create_csv_report(results, results_dir)
    
    # 生成可视化图表
    create_visualization_charts(results, results_dir)
    
    print(f"结果报告已生成到: {results_dir}")

def create_csv_report(results, results_dir):
    """创建CSV格式的结果报告
    包含每个epoch的详细指标对比
    Args:
        results (dict): 训练指标字典
        results_dir (str): 结果保存目录路径
    """
    # 创建详细的性能对比表
    final_comparison = []
    
    # 遍历每个epoch，收集所有模型的指标
    for epoch in range(len(results['gcn_llm']['train_acc'])):
        final_comparison.append({
            'Epoch': epoch + 1,
            'GCN_LLM_Train_Acc': results['gcn_llm']['train_acc'][epoch],
            'GCN_LLM_Test_Acc': results['gcn_llm']['test_acc'][epoch],
            'GCN_LLM_Test_F1': results['gcn_llm']['test_f1'][epoch],
            'GCN_Baseline_Train_Acc': results['gcn_baseline']['train_acc'][epoch],
            'GCN_Baseline_Test_Acc': results['gcn_baseline']['test_acc'][epoch],
            'GCN_Baseline_Test_F1': results['gcn_baseline']['test_f1'][epoch]
        })
    
    # 保存为CSV
    final_df = pd.DataFrame(final_comparison)
    final_df.to_csv(os.path.join(results_dir, 'final_comparison.csv'), index=False)
def create_visualization_charts(results, results_dir):
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    epochs = range(1, len(results['gcn_llm']['train_acc']) + 1)
    ax1.plot(epochs, results['gcn_llm']['train_acc'], 'b-', label='GCN+LLM', linewidth=2)
    ax1.plot(epochs, results['gcn_baseline']['train_acc'], 'r-', label='GCN Baseline', linewidth=2)
    ax1.set_title('训练准确率对比')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('训练准确率')
    ax1.legend()
    ax1.grid(True)
    ax2.plot(epochs, results['gcn_llm']['test_acc'], 'b-', label='GCN+LLM', linewidth=2)
    ax2.plot(epochs, results['gcn_baseline']['test_acc'], 'r-', label='GCN Baseline', linewidth=2)
    ax2.set_title('测试准确率对比')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('测试准确率')
    ax2.legend()
    ax2.grid(True)
    ax3.plot(epochs, results['gcn_llm']['test_f1'], 'b-', label='GCN+LLM', linewidth=2)
    ax3.plot(epochs, results['gcn_baseline']['test_f1'], 'r-', label='GCN Baseline', linewidth=2)
    ax3.set_title('测试F1分数对比')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('F1分数')
    ax3.legend()
    ax3.grid(True)
    models = ['GCN+LLM', 'GCN Baseline']
    final_acc = [results['gcn_llm']['test_acc'][-1], results['gcn_baseline']['test_acc'][-1]]
    final_f1 = [results['gcn_llm']['test_f1'][-1], results['gcn_baseline']['test_f1'][-1]]
    x = np.arange(len(models))
    width = 0.35
    ax4.bar(x - width/2, final_acc, width, label='测试准确率', color='skyblue')
    ax4.bar(x + width/2, final_f1, width, label='F1分数', color='lightcoral')
    ax4.set_title('最终性能对比')
    ax4.set_ylabel('分数')
    ax4.set_xticks(x)
    ax4.set_xticklabels(models)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'training_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    fig, ax = plt.subplots(figsize=(8, 6))
    all_models = ['GCN+LLM', 'GCN Baseline']
    all_acc = [results['gcn_llm']['test_acc'][-1], results['gcn_baseline']['test_acc'][-1]]
    all_f1 = [results['gcn_llm']['test_f1'][-1], results['gcn_baseline']['test_f1'][-1]]
    comparison_data = np.array([all_acc, all_f1])
    im = ax.imshow(comparison_data, cmap='YlOrRd', aspect='auto')
    ax.set_xticks(range(len(all_models)))
    ax.set_xticklabels(all_models, rotation=45)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['测试准确率', 'F1分数'])
    ax.set_title('深度学习模型性能热力图')
    for i in range(2):
        for j in range(len(all_models)):
            text = ax.text(j, i, f'{comparison_data[i, j]:.3f}', ha="center", va="center", color="black", fontweight='bold')
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'performance_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"可视化图表已生成: {os.path.join(results_dir, 'training_comparison.png')}, {os.path.join(results_dir, 'performance_heatmap.png')}")

# === 配置参数 ===
SUP_NAME = "HDAC_IC50_Data"  # 数据集名称 - HDAC抑制剂IC50活性数据
# SDF文件路径 - 包含分子结构和活性标签的化学数据格式
SD_FILE = "data/raw/processed_ic50_data.sdf"
MODEL_CONFIG_FILE = "data/raw/model_graph_params.json"
# 文件存在性检查
if not os.path.exists(SD_FILE):
    print(f"错误：找不到数据文件 {SD_FILE}")
    exit(1)
if not os.path.exists(MODEL_CONFIG_FILE):
    print(f"错误：找不到配置文件 {MODEL_CONFIG_FILE}")
    exit(1)

# 设置计算设备 - 优先使用GPU加速
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 初始化结果字典 - 存储训练过程中的关键指标
results = {
    'gcn_llm': {'train_acc': [], 'test_acc': [], 'test_f1': []},
    'gcn_baseline': {'train_acc': [], 'test_acc': [], 'test_f1': []}
}

try:
    print("正在加载数据...")
    # 导入所需模块
    from src.preprocessing.preprocess import get_data
    from src.config import load_model_params
    from src.models.gcn_llm_model import GCN_LLM
    from src.models.gcn_model import GCN
    from src.train_utils import test, train
    from src.preprocessing.prepare_data import prepare_dataloaders
    
    # 准备数据加载器 - 划分训练集和测试集并创建批次
    train_dataset, val_dataset, test_dataset = prepare_dataloaders(SD_FILE, SUP_NAME)
    model_params = load_model_params(MODEL_CONFIG_FILE)
    print("数据加载完成")
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    
    # 数据调试信息 - 打印前3个批次的基本信息
    print("\n=== 数据调试信息 ===")
    for step, data in enumerate(train_dataset):
        if step < 3:
            print(f"批次 {step + 1}:")
            print(f'图的数量: {data.num_graphs}')
            print(f'节点特征维度: {data.x.shape}')
            print(f'边索引维度: {data.edge_index.shape}')
            print(f'标签: {data.y}')
            print()
    
    # 训练GCN+LLM模型
    print("\n=== 训练混合模型 (GCN + LLM) ===")
    model = GCN_LLM(
        num_node_features=train_dataset.dataset[0].x.shape[1],
        num_classes=model_params['num_classe'],
        hidden_channels=model_params['hidden_channels'],
        smile_llm_dim=train_dataset.dataset[0].smile_mol.shape[1]
    ).to(device)
    # 优化器配置 - 使用Adam优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=model_params['learning_rate'])
    # 学习率调度器 - 添加学习率衰减
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=20, verbose=True
    )
    # 损失函数 - 二分类交叉熵
    criterion = torch.nn.CrossEntropyLoss()
    
    print("开始训练 GCN + LLM 模型...")
    # 训练循环 - 共900个epoch
    for epoch in range(1, 901):
        train(train_dataset, model, device, criterion, optimizer, max_grad_norm=1.0)
        # 在训练集上评估
        train_metrics = test(train_dataset, model, device)
        train_acc = train_metrics['accuracy']
        # 在测试集上评估
        test_metrics = test(test_dataset, model, device)
        test_acc = test_metrics['accuracy']
        f1_test = test_metrics['f1_score']
        # 记录指标
        results['gcn_llm']['train_acc'].append(train_acc)
        results['gcn_llm']['test_acc'].append(test_acc)
        results['gcn_llm']['test_f1'].append(f1_test)
        # 打印当前epoch结果
        print(f'Epoch: {epoch:03d}, Train Acc: {train_acc:.3f}, Test Acc: {test_acc:.3f}, Test F1: {f1_test:.3f}')
        
        # 更新学习率
        scheduler.step(test_acc)
    
    print("GCN + LLM 模型训练完成")
    print("\n=== 训练基线 GCN 模型 ===")
    baseline_model = GCN(
        num_node_features=train_dataset.dataset[0].x.shape[1],
        num_classes=model_params['num_classe'],
        hidden_channels=model_params['hidden_channels']
    ).to(device)
    optimizer = torch.optim.Adam(baseline_model.parameters(), lr=model_params['learning_rate'])
    # 学习率调度器 - 添加学习率衰减
    scheduler_baseline = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=20, verbose=True
    )
    criterion = torch.nn.CrossEntropyLoss()
    
    print("开始训练基线 GCN 模型...")
    for epoch in range(1, 901):
        train(train_dataset, baseline_model, device, criterion, optimizer, max_grad_norm=1.0)
        train_metrics = test(train_dataset, baseline_model, device)
        test_metrics = test(test_dataset, baseline_model, device)
        train_acc = train_metrics['accuracy']
        test_acc = test_metrics['accuracy']
        f1_score_val = test_metrics['f1_score']
        
        results['gcn_baseline']['train_acc'].append(train_acc)
        results['gcn_baseline']['test_acc'].append(test_acc)
        results['gcn_baseline']['test_f1'].append(f1_score_val)
        print(f'Epoch: {epoch:03d}, Train Acc: {train_acc:.3f}, Test Acc: {test_acc:.3f}, Test F1: {f1_score_val:.3f}')
        
        # 更新学习率
        scheduler_baseline.step(test_acc)
    
    print("基线 GCN 模型训练完成")
    print("\n=== 保存训练好的模型 ===")
    # 创建模型保存目录
    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'saved_models')
    os.makedirs(model_dir, exist_ok=True)
    
    # 保存GCN+LLM模型 - 使用最终训练完成的模型
    gcn_llm_path = os.path.join(model_dir, 'gcn_llm_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': 900,
        'train_acc': results['gcn_llm']['train_acc'][-1],
        'test_acc': results['gcn_llm']['test_acc'][-1],
        'test_f1': results['gcn_llm']['test_f1'][-1]
    }, gcn_llm_path)
    print(f"GCN+LLM模型已保存到: {gcn_llm_path}")
    print(f"最终模型信息: epoch 900, 测试准确率: {results['gcn_llm']['test_acc'][-1]:.3f}")
    
    # 保存基线GCN模型 - 使用最终训练完成的模型
    gcn_baseline_path = os.path.join(model_dir, 'gcn_baseline_model.pth')
    torch.save({
        'model_state_dict': baseline_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': 900,
        'train_acc': results['gcn_baseline']['train_acc'][-1],
        'test_acc': results['gcn_baseline']['test_acc'][-1],
        'test_f1': results['gcn_baseline']['test_f1'][-1]
    }, gcn_baseline_path)
    print(f"基线GCN模型已保存到: {gcn_baseline_path}")
    print(f"最终基线模型信息: epoch 900, 测试准确率: {results['gcn_baseline']['test_acc'][-1]:.3f}")
    
    print("\n=== 生成结果报告 ===")
    generate_results_report(results)
    
    print("\n=== 训练完成 ===")
    print("✓ 模型训练完成")
    print("✓ 模型已保存")
    print("✓ 结果报告已生成")
    
except Exception as e:
    print(f"运行时错误: {e}")
    import traceback
    traceback.print_exc()
    ("数据加载完成")
def cross_validation_experiment():
    """执行交叉验证实验"""
    from src.preprocessing.prepare_data import kfold_cross_validation
    from src.config import load_model_params  # 添加导入
    from src.train_utils import train_with_validation, test  # 修改为正确的导入位置，放在函数外部顶部
    
    print("\n=== 开始K折交叉验证实验 ===")
    folds = kfold_cross_validation(SD_FILE, SUP_NAME, n_splits=5)
    
    cv_results = {'gcn_llm': [], 'gcn_baseline': []}
    
    # 在函数内部加载模型参数
    model_params = load_model_params('././data/raw/model_graph_params.json')
    
    for fold, (train_loader, val_loader) in enumerate(folds):
        print(f"\n--- 第 {fold+1} 折 ---")
        
        # 训练GCN+LLM模型
        model = GCN_LLM(
            num_node_features=train_loader.dataset[0].x.shape[1],
            num_classes=model_params['num_classe'],
            hidden_channels=model_params['hidden_channels'],
            smile_llm_dim=train_loader.dataset[0].smile_mol.shape[1]
        ).to(device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=model_params['learning_rate'])
        criterion = torch.nn.CrossEntropyLoss()
        
        # 训练带早停
        for epoch in range(1, 901):
            if not train_with_validation(train_loader, val_loader, model, device, criterion, optimizer):
                break
        
        val_metrics = test(val_loader, model, device)
        cv_results['gcn_llm'].append(val_metrics)
        
        # 训练基线GCN模型
        baseline_model = GCN(
            num_node_features=train_loader.dataset[0].x.shape[1],
            num_classes=model_params['num_classe'],
            hidden_channels=model_params['hidden_channels']
        ).to(device)
        
        optimizer = torch.optim.Adam(baseline_model.parameters(), lr=model_params['learning_rate'])
        
        for epoch in range(1, 901):
            if not train_with_validation(train_loader, val_loader, baseline_model, device, criterion, optimizer):
                break
        
        val_metrics = test(val_loader, baseline_model, device)
        cv_results['gcn_baseline'].append(val_metrics)
    
    return cv_results

# 在主函数中添加交叉验证选项
if __name__ == "__main__":
    # 原有的训练代码...
    
    # 添加交叉验证
    cv_results = cross_validation_experiment()
    
    # 输出交叉验证结果
    print("\n=== 交叉验证结果 ===")
    for model_name, results in cv_results.items():
        print(f"\n{model_name}:")
        for i, result in enumerate(results):
            print(f"  第{i+1}折: 准确率={result['accuracy']:.3f}, F1={result['f1_score']:.3f}, AUC={result['auc']:.3f}")