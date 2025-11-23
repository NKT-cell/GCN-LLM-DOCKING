import torch
import torch.nn.functional as F
import numpy as np
import os
import json

# 导入项目模块
from src.models.gcn_llm_model import GCN_LLM
from src.models.gcn_model import GCN
from src.config import load_model_params
from src.preprocessing.prepare_data import prepare_dataloaders
from src.preprocessing.preprocess import get_data

def test_model_loading():
    """测试模型加载功能"""
    print("=== 模型加载测试 ===")
    
    # 设置设备
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 加载模型参数
    model_params = load_model_params("data/raw/model_graph_params.json")
    print(f"模型参数: {model_params}")
    
    # 加载数据
    SD_FILE = "data/raw/processed_ic50_data.sdf"
    SUP_NAME = "HDAC_IC50_Data"
    
    print("\n正在加载数据...")
    train_dataset, test_dataset = prepare_dataloaders(SD_FILE, SUP_NAME)
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    
    # 获取数据维度
    sample_data = train_dataset.dataset[0]
    print(f"节点特征维度: {sample_data.x.shape}")
    print(f"边索引维度: {sample_data.edge_index.shape}")
    print(f"SMILES嵌入维度: {sample_data.smile_mol.shape}")
    
    # 初始化模型
    print("\n正在初始化模型...")
    gcn_llm_model = GCN_LLM(
        num_node_features=sample_data.x.shape[1],
        num_classes=model_params['num_classe'],
        hidden_channels=model_params['hidden_channels'],
        smile_llm_dim=sample_data.smile_mol.shape[1]
    ).to(device)
    
    gcn_baseline_model = GCN(
        num_node_features=sample_data.x.shape[1],
        num_classes=model_params['num_classe'],
        hidden_channels=model_params['hidden_channels']
    ).to(device)
    
    # 加载模型权重
    print("\n正在加载模型权重...")
    
    # 加载GCN+LLM模型
    gcn_llm_path = "saved_models/gcn_llm_model.pth"
    if os.path.exists(gcn_llm_path):
        checkpoint = torch.load(gcn_llm_path, map_location=device)
        gcn_llm_model.load_state_dict(checkpoint['model_state_dict'])
        gcn_llm_model.eval()
        print(f"✓ GCN+LLM模型加载成功")
        print(f"  测试准确率: {checkpoint['test_acc']:.3f}")
        print(f"  F1分数: {checkpoint['test_f1']:.3f}")
    else:
        print(f"✗ GCN+LLM模型文件不存在: {gcn_llm_path}")
    
    # 加载GCN基线模型
    gcn_baseline_path = "saved_models/gcn_baseline_model.pth"
    if os.path.exists(gcn_baseline_path):
        checkpoint = torch.load(gcn_baseline_path, map_location=device)
        gcn_baseline_model.load_state_dict(checkpoint['model_state_dict'])
        gcn_baseline_model.eval()
        print(f"✓ GCN基线模型加载成功")
        print(f"  测试准确率: {checkpoint['test_acc']:.3f}")
        print(f"  F1分数: {checkpoint['test_f1']:.3f}")
    else:
        print(f"✗ GCN基线模型文件不存在: {gcn_baseline_path}")
    
    return gcn_llm_model, gcn_baseline_model, device, test_dataset

def test_model_prediction(gcn_llm_model, gcn_baseline_model, device, test_dataset):
    """测试模型预测功能"""
    print("\n=== 模型预测测试 ===")
    
    # 从测试数据集中获取样本
    print(f"对测试数据集进行预测...")
    
    gcn_llm_model.eval()
    gcn_baseline_model.eval()
    
    sample_count = 0
    with torch.no_grad():
        for batch_idx, data in enumerate(test_dataset):
            if sample_count >= 5:  # 只测试前5个样本
                break
            data = data.to(device)
            # 修复标签打印，支持batch
            if hasattr(data, 'y'):
                y_val = data.y
                if isinstance(y_val, torch.Tensor):
                    if y_val.numel() == 1:
                        print(f"\n样本 {int(sample_count + 1)}:")
                        print(f"  真实标签: {int(y_val.item())}")
                    else:
                        print(f"\n样本 {int(sample_count + 1)}:")
                        print(f"  真实标签: {[int(v) for v in y_val.cpu().numpy().flatten().tolist()]}")
                else:
                    print(f"\n样本 {int(sample_count + 1)}:")
                    print(f"  真实标签: {y_val}")
            else:
                print(f"\n样本 {int(sample_count + 1)}:")
                print(f"  真实标签: 未知")
            print(f"  节点数: {int(data.x.shape[0])}")
            print(f"  边数: {int(data.edge_index.shape[1])}")
            
            # GCN+LLM预测
            x = data.x
            if x.dtype != torch.float32:
                x = x.float()
            smile_mol = data.smile_mol
            if smile_mol.dim() == 3 and smile_mol.shape[1] == 1:
                smile_mol = smile_mol.squeeze(1)
            if smile_mol.dtype != torch.float32:
                smile_mol = smile_mol.float()
            gcn_llm_output = gcn_llm_model(
                x, 
                data.edge_index, 
                torch.zeros(x.size(0), dtype=torch.long).to(device),
                smile_mol
            )
            
            # GCN基线预测
            x_base = data.x
            if x_base.dtype != torch.float32:
                x_base = x_base.float()
            gcn_baseline_output = gcn_baseline_model(
                x_base, 
                data.edge_index, 
                torch.zeros(x_base.size(0), dtype=torch.long).to(device)
            )
            
            # 获取预测结果
            gcn_llm_probs = F.softmax(gcn_llm_output, dim=1)
            gcn_baseline_probs = F.softmax(gcn_baseline_output, dim=1)
            
            gcn_llm_pred = torch.argmax(gcn_llm_output, dim=1).item()
            gcn_baseline_pred = torch.argmax(gcn_baseline_output, dim=1).item()
            
            gcn_llm_conf = gcn_llm_probs[0][gcn_llm_pred].item()
            gcn_baseline_conf = gcn_baseline_probs[0][gcn_baseline_pred].item()
            
            print(f"  GCN+LLM预测: {gcn_llm_pred} (置信度: {gcn_llm_conf:.3f})")
            print(f"  GCN基线预测: {gcn_baseline_pred} (置信度: {gcn_baseline_conf:.3f})")
            
            # 检查预测正确性
            if hasattr(data, 'y') and isinstance(data.y, torch.Tensor):
                if data.y.numel() == 1:
                    gcn_llm_correct = "✓" if gcn_llm_pred == int(data.y.item()) else "✗"
                    gcn_baseline_correct = "✓" if gcn_baseline_pred == int(data.y.item()) else "✗"
                else:
                    # 只比较第一个标签
                    gcn_llm_correct = "✓" if gcn_llm_pred == int(data.y[0].item()) else "✗"
                    gcn_baseline_correct = "✓" if gcn_baseline_pred == int(data.y[0].item()) else "✗"
            else:
                gcn_llm_correct = "-"
                gcn_baseline_correct = "-"
            print(f"  GCN+LLM正确性: {gcn_llm_correct}")
            print(f"  GCN基线正确性: {gcn_baseline_correct}")
            
            sample_count += 1

def test_model_evaluation(gcn_llm_model, gcn_baseline_model, device, test_dataset):
    """测试模型评估功能"""
    print("\n=== 模型评估测试 ===")
    
    gcn_llm_model.eval()
    gcn_baseline_model.eval()
    
    # 评估GCN+LLM模型
    print("正在评估GCN+LLM模型...")
    gcn_llm_correct = 0
    gcn_llm_total = 0
    gcn_llm_predictions = []
    gcn_llm_labels = []
    
    with torch.no_grad():
        for data in test_dataset:
            data = data.to(device)
            x = data.x
            if x.dtype != torch.float32:
                x = x.float()
            smile_mol = data.smile_mol
            if smile_mol.dim() == 3 and smile_mol.shape[1] == 1:
                smile_mol = smile_mol.squeeze(1)
            if smile_mol.dtype != torch.float32:
                smile_mol = smile_mol.float()
            output = gcn_llm_model(
                x, 
                data.edge_index, 
                torch.zeros(x.size(0), dtype=torch.long).to(device),
                smile_mol
            )
            
            pred = output.argmax(dim=1)
            gcn_llm_correct += int((pred == data.y).sum())
            gcn_llm_total += int(data.y.size(0))
            
            gcn_llm_predictions.append(pred.item())
            gcn_llm_labels.append(data.y.item())
    
    gcn_llm_accuracy = gcn_llm_correct / gcn_llm_total
    print(f"GCN+LLM模型准确率: {gcn_llm_accuracy:.3f}")
    
    # 评估GCN基线模型
    print("正在评估GCN基线模型...")
    gcn_baseline_correct = 0
    gcn_baseline_total = 0
    gcn_baseline_predictions = []
    gcn_baseline_labels = []
    
    with torch.no_grad():
        for data in test_dataset:
            data = data.to(device)
            
            output = gcn_baseline_model(
                data.x, 
                data.edge_index, 
                torch.zeros(data.x.size(0), dtype=torch.long).to(device)
            )
            
            pred = output.argmax(dim=1)
            gcn_baseline_correct += int((pred == data.y).sum())
            gcn_baseline_total += int(data.y.size(0))
            
            gcn_baseline_predictions.append(pred.item())
            gcn_baseline_labels.append(data.y.item())
    
    gcn_baseline_accuracy = gcn_baseline_correct / gcn_baseline_total
    print(f"GCN基线模型准确率: {gcn_baseline_accuracy:.3f}")
    
    # 计算F1分数
    from sklearn.metrics import f1_score
    
    gcn_llm_f1 = f1_score(gcn_llm_labels, gcn_llm_predictions, average='weighted')
    gcn_baseline_f1 = f1_score(gcn_baseline_labels, gcn_baseline_predictions, average='weighted')
    
    print(f"GCN+LLM模型F1分数: {gcn_llm_f1:.3f}")
    print(f"GCN基线模型F1分数: {gcn_baseline_f1:.3f}")
    
    # 性能对比
    print(f"\n=== 性能对比 ===")
    print(f"模型\t\t准确率\tF1分数")
    print(f"GCN+LLM\t\t{gcn_llm_accuracy:.3f}\t{gcn_llm_f1:.3f}")
    print(f"GCN基线\t\t{gcn_baseline_accuracy:.3f}\t{gcn_baseline_f1:.3f}")
    
    if gcn_llm_accuracy > gcn_baseline_accuracy:
        improvement = (gcn_llm_accuracy - gcn_baseline_accuracy) / gcn_baseline_accuracy * 100
        print(f"GCN+LLM模型相比基线模型提升了 {improvement:.1f}%")

def main():
    """主函数"""
    print("=== GCN+LLM 模型测试 ===")
    
    try:
        # 测试模型加载
        gcn_llm_model, gcn_baseline_model, device, test_dataset = test_model_loading()
        
        # 测试模型预测
        test_model_prediction(gcn_llm_model, gcn_baseline_model, device, test_dataset)
        
        # 测试模型评估
        test_model_evaluation(gcn_llm_model, gcn_baseline_model, device, test_dataset)
        
        print("\n=== 测试完成 ===")
        print("✓ 模型加载成功")
        print("✓ 预测功能正常")
        print("✓ 评估功能正常")
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 