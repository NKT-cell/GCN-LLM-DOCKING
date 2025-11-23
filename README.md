# GCN_LLM_and_Drugdocking

一个基于图卷积网络（GCN）和大语言模型（LLM）融合的药物虚拟筛选与分子对接平台。本项目整合了深度学习模型训练、虚拟筛选、批量分子对接和格式转换等完整的药物发现工作流程。

## 📋 项目概述

本项目旨在通过结合图神经网络和大语言模型的优势，提高药物活性预测的准确性，并提供了从化合物筛选到分子对接的完整工具链。主要应用于HDAC抑制剂活性预测，但模型架构可扩展至其他靶点。

### 核心特性

- 🧬 **GCN+LLM混合模型**: 结合分子图结构特征和SMILES文本语义特征，实现更准确的活性预测
- 🔬 **虚拟筛选**: 快速筛选大规模化合物库，识别潜在活性化合物
- 💊 **批量分子对接**: Windows平台批量分子对接工具，支持Vina对接
- 🔄 **格式转换**: 支持多种化学文件格式转换（SDF、PDB、PDBQT等）
- 📊 **完整评估**: 包含交叉验证、性能评估和可视化报告生成

## 🗂️ 项目结构

```
GCN_LLM_and_Drugdocking/
│
├── GCN_LLM_virtule_screening/          
│   ├── main.py                         
│   ├── virtual_screening_app.py        
│   ├── batch_inference_simple.py       
│   ├── model_inference_example.py      
│   ├── kfold_validation.py           
│   ├── research_applications_guide.md  
│   │
│   ├── src/                            
│   │   ├── models/                    
│   │   │   ├── gcn_llm_model.py     
│   │   │   ├── gcn_model.py          
│   │   │   ├── svm.py                 
│   │   │   └── xgboost.py             
│   │   │
│   │   │   ├── preprocess.py          
│   │   │   ├── prepare_data.py        
│   │   │   ├── smiles_converter.py    
│   │   │   ├── smiles_llm.py          
│   │   │   └── feature_extraction.py  
│   │   │
│   │   
│   ├── data/                           
│   │   └── raw/                        
│   │       ├── processed_ic50_data.sdf 
│   │       ├── model_graph_params.json 
│   │       └── smile_dic/              
│   │
│   └── data_solve/                     
│       ├── activity_labeler.py         
│       ├── chembl_downloader.py        
│       ├── csv_to_sdf_converter.py     
│       └── process_pipeline.py         
│
├── Batch docking/                     
│   └── batch_docking_windows.py        
│
└── Format conversion/                  
    ├── sdf_to_pdb_gui_enhanced.py     
    ├── ADMET_screening_score.py        
    ├── first screening_score.py       
    └── s_to_23.py                      
```

## 🚀 快速开始

### 环境要求

- Python 3.10+
- PyTorch 1.8+
- CUDA（可选，用于GPU加速）
- RDKit
- PyTorch Geometric


### 数据准备

1. 将您的SDF格式分子数据放置在 `GCN_LLM_virtule_screening/data/raw/` 目录
2. 确保数据文件包含活性标签（IC50值或二分类标签）
3. 检查并修改 `model_graph_params.json` 中的模型参数

### 模型训练

```bash
cd GCN_LLM_virtule_screening
python main.py
```

训练完成后，模型将保存在 `saved_models/` 目录，结果报告将保存在 `results/` 目录。

### 虚拟筛选

```python
from virtual_screening_app import VirtualScreeningApp

# 初始化应用
app = VirtualScreeningApp()

# 化合物库（SMILES格式）
compound_library = ["CCO", "CC(=O)O", ...]

# 执行虚拟筛选
results = app.screen_compound_library(compound_library)

# 筛选命中化合物
hits = app.find_hit_compounds(results, min_confidence=0.8)
```

## 📖 详细使用说明

### 1. 模型训练

#### 训练GCN+LLM混合模型

`main.py` 脚本会同时训练两个模型：
- **GCN+LLM混合模型**: 结合图结构和SMILES语义特征
- **GCN基线模型**: 仅使用图结构特征

训练参数可在 `data/raw/model_graph_params.json` 中配置：

```json
{
  "hidden_channels": 64,
  "num_classe": 2,
  "learning_rate": 0.01,
  "epochs": 100,
  "batch_size": 32
}
```

#### 交叉验证

```bash
python kfold_validation.py
```

### 2. 模型推理

#### 单分子预测

```python
from model_inference_example import predict_molecule

# 预测单个分子的活性
smiles = "CCO"
prediction = predict_molecule(smiles)
print(f"预测结果: {prediction}")
```

#### 批量推理

```bash
python batch_inference_simple.py --input compounds.smi --output predictions.csv
```

### 3. 批量分子对接

#### Windows平台对接

1. 准备配置文件 `config.txt`，包含对接参数

2.运行批量对接：
```bash
python batch_docking_windows.py
```

### 4. 格式转换

#### SDF到PDB转换

```bash
python Format\ conversion/sdf_to_pdb_gui_enhanced.py
```

#### ADMET筛选

```bash
python Format\ conversion/ADMET_screening_score.py
```

## 🧪 模型架构

### GCN+LLM混合模型

该模型创新性地结合了两种特征表示：

1. **图卷积网络（GCN）**: 捕获分子的图结构信息
   - 多层GCN卷积层
   - 全局平均池化
   - 图级别的特征表示

2. **大语言模型（LLM）**: 提取SMILES字符串的语义特征
   - 使用预训练的化学语言模型（如ChemBERTa）
   - 生成768维的SMILES嵌入向量
   - 投影到低维空间与图特征融合

3. **特征融合**: 
   - 在每一层GCN卷积中注入SMILES投影特征
   - 实现图特征和文本特征的双向信息融合
   - 端到端联合训练

### 模型优势

- ✅ **更准确的预测**: 结合结构和语义信息，提高预测准确性
- ✅ **更好的泛化**: LLM特征提供化学先验知识
- ✅ **可解释性**: 可以分析图特征和文本特征的贡献

## 📊 结果输出

训练完成后，项目会生成以下结果：

1. **模型文件** (`saved_models/`):
   - `gcn_llm_model.pth`: GCN+LLM混合模型
   - `gcn_baseline_model.pth`: GCN基线模型

2. **结果报告** (`results/`):
   - `training_results.json`: 训练指标JSON格式
   - `final_comparison.csv`: 详细性能对比表
   - `training_comparison.png`: 训练过程可视化图表
   - `performance_heatmap.png`: 性能热力图

## 🔬 研究应用

本项目可用于多种药物发现研究场景：

1. **虚拟筛选**: 大规模化合物库的快速筛选
2. **分子性质预测**: ADMET性质预测
3. **药物重定位**: 为已知药物发现新适应症
4. **分子设计优化**: 基于模型预测优化分子结构
5. **构效关系研究**: 分析分子结构与活性的关系


## ⚙️ 配置说明

### 模型参数配置

编辑 `data/raw/model_graph_params.json`:

- `hidden_channels`: GCN隐藏层维度（默认64）
- `num_classe`: 分类类别数（默认2，二分类）
- `learning_rate`: 学习率（默认0.01）
- `epochs`: 训练轮数（默认100）
- `batch_size`: 批次大小（默认32）

### 数据路径配置

在 `main.py` 中修改：

```python
SD_FILE = "data/raw/processed_ic50_data.sdf"  # SDF数据文件路径
SUP_NAME = "HDAC_IC50_Data"                   # 数据集名称
MODEL_CONFIG_FILE = "data/raw/model_graph_params.json"  # 模型配置文件
```



## 📝 引用

如果您在研究中使用了本项目，请引用：



## 🤝 贡献
