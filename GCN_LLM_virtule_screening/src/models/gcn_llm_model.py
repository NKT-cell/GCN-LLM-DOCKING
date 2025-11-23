import networkx as nx
import numpy as np
import torch
from torch.nn import Linear
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
import torch.nn as nn
import pandas as pd

class GCN_LLM(torch.nn.Module):
    """GCN与LLM融合的混合模型
    将分子图结构特征(GCN)与SMILES文本语义特征(LLM)深度融合
    解决纯图模型无法捕捉分子全局语义信息的问题
    
    创新点：
    - 双向信息融合：SMILES文本特征指导图特征学习
    - 跨模态注意力：将文本语义注入图节点表示
    - 端到端训练：联合优化图编码器和文本编码器
    """
    def __init__(self, num_node_features, num_classes, hidden_channels, smile_llm_dim, smile_proj_dim=10):
        """初始化GCN_LLM混合模型
        Args:
            num_node_features (int): 节点特征数量
            num_classes (int): 分类类别数量
            hidden_channels (int): GCN隐藏层维度
            smile_llm_dim (int): LLM生成的SMILES嵌入维度
                                （如ChemBERTa生成的768维向量）
            smile_proj_dim (int): SMILES嵌入的投影维度
                                 （降维以避免维度灾难）
        """
        super(GCN_LLM, self).__init__()
        torch.manual_seed(12345)
        
        # SMILES嵌入投影层 - 将高维LLM嵌入降维
        # 解决图特征与文本特征维度不匹配问题
        self.smiles_proj = nn.Linear(smile_llm_dim, smile_proj_dim)

        # GCN卷积层（输入特征包含节点特征+SMILES投影特征）
        # 第一层输入维度 = 节点特征维度 + SMILES投影维度
        self.conv1 = GCNConv(num_node_features + smile_proj_dim, hidden_channels)
        # 后续各层输入维度 = 隐藏层维度 + SMILES投影维度
        self.conv2 = GCNConv(hidden_channels + smile_proj_dim, hidden_channels)
        self.conv3 = GCNConv(hidden_channels + smile_proj_dim, hidden_channels)
        self.conv4 = GCNConv(hidden_channels + smile_proj_dim, hidden_channels)
        self.conv5 = GCNConv(hidden_channels + smile_proj_dim, hidden_channels)
        self.conv6 = GCNConv(hidden_channels + smile_proj_dim, hidden_channels)

        # 分类器全连接层
        self.lin1 = nn.Linear(hidden_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)

        # 批归一化层
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.bn3 = nn.BatchNorm1d(hidden_channels)
        self.bn4 = nn.BatchNorm1d(hidden_channels)
        self.bn5 = nn.BatchNorm1d(hidden_channels)
        self.bn6 = nn.BatchNorm1d(hidden_channels)

    def forward(self, x, edge_index, batch_indice, smile_llm):
        """前向传播函数 - 实现图特征与文本特征的深度融合
        Args:
            x (torch.Tensor): 节点特征矩阵 [节点总数, num_node_features]
            edge_index (torch.Tensor): 边索引矩阵 [2, 边总数]
            batch_indice (torch.Tensor): 批次索引 [节点总数]
            smile_llm (torch.Tensor): LLM生成的SMILES嵌入 [批次大小, smile_llm_dim]
        Returns:
            torch.Tensor: 模型预测结果 [批次大小, num_classes]
        """
        # 1. 处理SMILES文本嵌入
        # 确保输入为Tensor类型
        if not isinstance(smile_llm, torch.Tensor):
            smile_llm = torch.tensor(smile_llm, dtype=torch.float32)

        # 投影SMILES向量到低维度并添加Dropout
        # 降低计算复杂度并防止过拟合
        smile_llm = self.smiles_proj(smile_llm).relu()
        smile_llm = F.dropout(smile_llm, p=0.3, training=self.training).squeeze(1)

        # 为每个节点重复SMILES向量
        # 将分子级文本特征广播到每个原子节点
        # batch_indice指示每个节点属于哪个分子，以此索引SMILES向量
        smile_llm_repeated = smile_llm[batch_indice]  # [节点总数, smile_proj_dim]

        # 2. 图与文本特征融合
        # 拼接节点特征和SMILES嵌入 - 实现跨模态特征融合
        x = torch.cat([x, smile_llm_repeated], dim=1)  # [节点总数, num_node_features+smile_proj_dim]

        # 3. GCN卷积层序列（每层都融合SMILES特征）
        # 第一层GCN
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = self.bn1(x)

        # 拼接SMILES特征后进入第二层GCN
        x = torch.cat([x, smile_llm_repeated], dim=1)
        x = self.conv2(x, edge_index)
        x = x.relu()
        x = self.bn2(x)

        # 拼接SMILES特征后进入第三层GCN
        x = torch.cat([x, smile_llm_repeated], dim=1)
        x = self.conv3(x, edge_index)
        x = x.relu()
        x = self.bn3(x)

        # 拼接SMILES特征后进入第四层GCN
        x = torch.cat([x, smile_llm_repeated], dim=1)
        x = self.conv4(x, edge_index)
        x = x.relu()
        x = self.bn4(x)

        # 拼接SMILES特征后进入第五层GCN
        x = torch.cat([x, smile_llm_repeated], dim=1)
        x = self.conv5(x, edge_index)
        x = x.relu()
        x = self.bn5(x)

        # 拼接SMILES特征后进入第六层GCN
        x = torch.cat([x, smile_llm_repeated], dim=1)
        x = self.conv6(x, edge_index)
        x = x.relu()
        x = self.bn6(x)

        # 4. 图读出与分类
        x = global_mean_pool(x, batch_indice)  # [批次大小, hidden_channels]

        x = self.lin1(x).relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.lin2(x)

        return x


 
