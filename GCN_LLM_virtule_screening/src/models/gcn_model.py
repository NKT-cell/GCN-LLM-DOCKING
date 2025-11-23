import networkx as nx
import numpy as np
import torch
from torch.nn import Linear
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
import torch.nn as nn
import pandas as pd

class GCN(torch.nn.Module):
    """图卷积网络(GCN)基线模型
    实现了6层图卷积网络结构，用于分子性质预测任务。
    模型采用逐层卷积+批归一化的结构，最后通过全局平均池化得到图表示。
    
    分子图表示学习原理：
    - 将分子视为图结构，原子作为节点，化学键作为边
    - 通过多层GCN卷积操作，让每个原子的特征聚合邻居信息
    - 最终通过全局池化将节点特征聚合为整个分子的表示
    """
    def __init__(self, num_node_features, num_classes, hidden_channels):
        """初始化GCN模型
        Args:
            num_node_features (int): 节点特征数量，即每个原子的特征维度
                                    （包含元素类型、电荷、杂化方式等化学属性）
            num_classes (int): 分类类别数量，此处为二分类（活性/非活性）
            hidden_channels (int): 隐藏层维度，控制模型表达能力
        """
        super(GCN, self).__init__()
        torch.manual_seed(12345)  # 设置随机种子以确保实验可复现

        # 定义6层GCN卷积层 - 采用深度网络增强特征提取能力
        # 输入特征维度: num_node_features -> 输出: hidden_channels
        self.conv1 = GCNConv(num_node_features, hidden_channels)
        # 后续各层保持隐藏维度不变，逐步提取高阶特征
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.conv4 = GCNConv(hidden_channels, hidden_channels)
        self.conv5 = GCNConv(hidden_channels, hidden_channels)
        self.conv6 = GCNConv(hidden_channels, hidden_channels)

        # 分类器头部 - 两层全连接网络
        self.lin1 = nn.Linear(hidden_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)

        # 批归一化层 - 加速训练收敛并防止过拟合
        # 对每一层GCN的输出进行归一化处理
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.bn3 = nn.BatchNorm1d(hidden_channels)
        self.bn4 = nn.BatchNorm1d(hidden_channels)
        self.bn5 = nn.BatchNorm1d(hidden_channels)
        self.bn6 = nn.BatchNorm1d(hidden_channels)

    def forward(self, x, edge_index, batch_indice):
        """前向传播函数 - 定义分子特征从输入到输出的计算流程
        Args:
            x (torch.Tensor): 节点特征矩阵，形状为 [节点总数, num_node_features]
            edge_index (torch.Tensor): 边索引矩阵，形状为 [2, 边总数]
                                      每一列表示一条边连接的两个节点
            batch_indice (torch.Tensor): 批次索引，形状为 [节点总数]
                                       指示每个节点属于哪个图（分子）
        Returns:
            torch.Tensor: 模型预测结果，形状为 [批次大小, num_classes]
        """
        # GCN卷积层序列 - 逐步提取分子图特征
        # 第一层GCN: 基础特征提取
        x = self.conv1(x, edge_index)  # [节点数, hidden_channels]
        x = x.relu()  # ReLU激活函数引入非线性变换
        x = self.bn1(x)  # 批归一化

        # 第二层GCN: 二阶邻居特征聚合
        x = self.conv2(x, edge_index)
        x = x.relu()
        x = self.bn2(x)

        # 第三层GCN: 三阶邻居特征聚合
        x = self.conv3(x, edge_index)
        x = x.relu()
        x = self.bn3(x)

        # 第四层GCN: 四阶邻居特征聚合
        x = self.conv4(x, edge_index)
        x = x.relu()
        x = self.bn4(x)

        # 第五层GCN: 五阶邻居特征聚合
        x = self.conv5(x, edge_index)
        x = x.relu()
        x = self.bn5(x)

        # 第六层GCN: 六阶邻居特征聚合（全局结构信息）
        x = self.conv6(x, edge_index)
        x = x.relu()
        x = self.bn6(x)

        # 读出层: 将图中所有节点特征聚合为图级别特征
        # 采用平均池化: 对每个分子的所有节点特征取平均
        x = global_mean_pool(x, batch_indice)  # [批次大小, hidden_channels]

        # 分类器: 从图特征映射到预测结果
        x = self.lin1(x).relu()  # 中间层增加非线性表达
        x = F.dropout(x, p=0.5, training=self.training)  # Dropout防止过拟合
        x = self.lin2(x)  # 输出层，二分类概率（未归一化）

        return x