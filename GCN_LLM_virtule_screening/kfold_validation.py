import torch
import os
import numpy as np
import json
from datetime import datetime

# 设置计算设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 导入所需模块
from src.preprocessing.prepare_data import kfold_cross_validation
from src.config import load_model_params
from src.models.gcn_llm_model import GCN_LLM
from src.models.gcn_model import GCN
from src.train_utils import test, train_with_validation

def run_kfold_validation():
    """执行K折交叉验证实验"""
    SUP_NAME = "HDAC_IC50_Data"
    SD_FILE = "data/raw/processed_ic50_data.sdf"
    
    print("\n=== 开始K折交叉验证实验 ===")
    
    # 加载K折数据
    folds = kfold_cross_validation(SD_FILE, SUP_NAME, n_splits=5)  # 使用3折减少时间
    
    # 加载模型参数
    model_params = load_model_params('./data/raw/model_graph_params.json')
    
    cv_results = {'gcn_llm': [], 'gcn_baseline': []}
    
    for fold, (train_loader, val_loader) in enumerate(folds):
        print(f"\n--- 第 {fold+1} 折 ---")
        
        # 训练GCN+LLM模型
        print("训练GCN+LLM模型...")
        model = GCN_LLM(
            num_node_features=train_loader.dataset[0].x.shape[1],
            num_classes=model_params['num_classe'],
            hidden_channels=model_params['hidden_channels'],
            smile_llm_dim=train_loader.dataset[0].smile_mol.shape[1]
        ).to(device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=model_params['learning_rate'])
        criterion = torch.nn.CrossEntropyLoss()
        
        # 训练带早停（减少训练时间）
        patience = 20  # 早停耐心值
        for epoch in range(1, 301):  # 最多300个epoch
            if not train_with_validation(train_loader, val_loader, model, device, criterion, optimizer, patience):
                print(f"GCN+LLM早停于epoch {epoch}")
                break
            if epoch % 50 == 0:
                print(f"GCN+LLM epoch {epoch}")
        
        # 验证集评估
        val_metrics = test(val_loader, model, device)
        cv_results['gcn_llm'].append(val_metrics)
        print(f"GCN+LLM 第{fold+1}折: 准确率={val_metrics['accuracy']:.3f}, F1={val_metrics['f1_score']:.3f}")
        
        # 训练基线GCN模型
        print("训练基线GCN模型...")
        baseline_model = GCN(
            num_node_features=train_loader.dataset[0].x.shape[1],
            num_classes=model_params['num_classe'],
            hidden_channels=model_params['hidden_channels']
        ).to(device)
        
        optimizer = torch.optim.Adam(baseline_model.parameters(), lr=model_params['learning_rate'])
        
        # 训练带早停
        for epoch in range(1, 301):
            if not train_with_validation(train_loader, val_loader, baseline_model, device, criterion, optimizer, patience):
                print(f"基线GCN早停于epoch {epoch}")
                break
            if epoch % 50 == 0:
                print(f"基线GCN epoch {epoch}")
        
        # 验证集评估
        val_metrics = test(val_loader, baseline_model, device)
        cv_results['gcn_baseline'].append(val_metrics)
        print(f"基线GCN 第{fold+1}折: 准确率={val_metrics['accuracy']:.3f}, F1={val_metrics['f1_score']:.3f}")
    
    return cv_results

def save_cv_results(cv_results):
    """保存交叉验证结果"""
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    # 保存详细结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = os.path.join(results_dir, f'cross_validation_results_{timestamp}.json')
    
    # 转换numpy类型为Python原生类型
    serializable_results = {}
    for model_name, fold_results in cv_results.items():
        serializable_results[model_name] = []
        for result in fold_results:
            serializable_result = {}
            for key, value in result.items():
                if isinstance(value, (np.ndarray, np.generic)):
                    serializable_result[key] = value.tolist() if hasattr(value, 'tolist') else float(value)
                elif isinstance(value, (int, float, str, bool)):
                    serializable_result[key] = value
                elif hasattr(value, 'tolist'):
                    serializable_result[key] = value.tolist()
            serializable_results[model_name].append(serializable_result)
    
    with open(result_file, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    # 生成汇总报告
    summary_file = os.path.join(results_dir, f'cv_summary_{timestamp}.txt')
    with open(summary_file, 'w') as f:
        f.write("=== 交叉验证结果汇总 ===\n\n")
        
        for model_name, fold_results in cv_results.items():
            f.write(f"{model_name}:\n")
            accuracies = [result['accuracy'] for result in fold_results]
            f1_scores = [result['f1_score'] for result in fold_results]
            
            f.write(f"  准确率: {accuracies}\n")
            f.write(f"  平均准确率: {np.mean(accuracies):.3f} ± {np.std(accuracies):.3f}\n")
            f.write(f"  F1分数: {f1_scores}\n")
            f.write(f"  平均F1分数: {np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}\n\n")
    
    print(f"结果已保存到: {result_file}")
    print(f"汇总报告: {summary_file}")

if __name__ == "__main__":
    try:
        cv_results = run_kfold_validation()
        
        # 输出结果
        print("\n=== 交叉验证结果 ===")
        for model_name, results in cv_results.items():
            print(f"\n{model_name}:")
            accuracies = [result['accuracy'] for result in results]
            f1_scores = [result['f1_score'] for result in results]
            
            print(f"  准确率: {[f'{acc:.3f}' for acc in accuracies]}")
            print(f"  平均准确率: {np.mean(accuracies):.3f} ± {np.std(accuracies):.3f}")
            print(f"  F1分数: {[f'{f1:.3f}' for f1 in f1_scores]}")
            print(f"  平均F1分数: {np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}")
        
        # 保存结果
        save_cv_results(cv_results)
        
    except Exception as e:
        print(f"运行时错误: {e}")
        import traceback
        traceback.print_exc()