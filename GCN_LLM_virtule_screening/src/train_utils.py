import torch
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix

def train(train_loader, model, device, criterion, optimizer, max_grad_norm=1.0):
    model.train()
    all_embeddings = []  # Store embeddings for visualization

    for data in train_loader:  # Iterate in batches over the training dataset.
         data = data.to(device)  # Move data to GPU
         
         # 根据模型类型选择正确的调用方式
         if hasattr(model, 'smiles_proj'):  # GCN+LLM模型
             out = model(data.x.float(), data.edge_index, data.batch, data.smile_mol)
         else:  # 基线GCN模型
             out = model(data.x.float(), data.edge_index, data.batch)

         loss = criterion(out, data.y)  # Compute the loss.
         loss.backward()  # Derive gradients.
         
         # 梯度裁剪 - 防止梯度爆炸
         torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
         
         optimizer.step()  # Update parameters based on gradients.
         optimizer.zero_grad()  # Clear gradients.


def train_with_validation(train_loader, val_loader, model, device, criterion, optimizer, patience=10):
    """带早停机制的训练函数"""
    model.train()
    best_val_loss = float('inf')
    counter = 0
    
    for data in train_loader:
        data = data.to(device)
        
        if hasattr(model, 'smiles_proj'):
            out = model(data.x.float(), data.edge_index, data.batch, data.smile_mol)
        else:
            out = model(data.x.float(), data.edge_index, data.batch)
        
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    
    # 验证集评估
    val_metrics = test(val_loader, model, device)
    
    # 修复验证损失计算 - CrossEntropyLoss需要logits输入，但test返回的是概率值
    # 使用NLLLoss来处理概率输入，或者重新计算logits
    val_loss = torch.nn.functional.nll_loss(
        torch.log(torch.tensor(val_metrics['pred_probs'], dtype=torch.float32)),
        torch.tensor(val_metrics['true_labels'], dtype=torch.long)
    ).item()
    
    # 早停机制
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        counter = 0
    else:
        counter += 1
        if counter >= patience:
            print("早停触发")
            return False
    
    return True

# 修改test函数返回更多信息
def test(loader, model, device):
    model.eval()
    correct = 0
    all_preds = []
    all_labels = []
    all_probs = []
    
    for data in loader:
        data = data.to(device)
        
        if hasattr(model, 'smiles_proj'):
            out = model(data.x.float(), data.edge_index, data.batch, data.smile_mol)
        else:
            out = model(data.x.float(), data.edge_index, data.batch)
        
        pred = out.argmax(dim=1)
        probs = torch.nn.functional.softmax(out, dim=1)
        
        correct += int((pred == data.y).sum())
        all_preds.append(pred.cpu().numpy())
        all_labels.append(data.y.cpu().numpy())
        all_probs.append(probs.cpu().detach().numpy())
    
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    
    acc = correct / len(loader.dataset)
    f1_val = f1_score(all_labels, all_preds, average='binary')
    precision = precision_score(all_labels, all_preds, average='binary')
    recall = recall_score(all_labels, all_preds, average='binary')
    auc = roc_auc_score(all_labels, all_probs[:, 1])
    
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    
    return {
        'accuracy': acc,
        'f1_score': f1_val,
        'precision': precision,
        'recall': recall,
        'auc': auc,
        'confusion_matrix': cm,
        'true_negative': tn,
        'false_positive': fp,
        'false_negative': fn,
        'true_positive': tp,
        'pred_probs': all_probs[:, 1],
        'true_labels': all_labels,
        'pred_labels': all_preds
    }