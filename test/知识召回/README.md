# 知识召回评测系统（v4版本）

## 概述

本评测系统用于评估模型的知识召回能力，支持使用 `recall_knowledge_vector_tool` 进行知识查询。

## 文件说明

### 1. `生成知识召回测试集.py`
从v4数据中提取知识召回测试集。

**使用方法：**
```bash
python 生成知识召回测试集.py
```

**功能：**
- 从v4知识召回阶段生成的JSON文件中提取测试数据
- 只保留到知识召回阶段的数据（system, user, assistant tool_calls, tool response）
- 自动提取目标节点名称用于评测
- 按node去重，每个node只保留一个样本
- 随机抽取150个不同的node（如果node数量不足150，则全部保留）

**输出：**
- `./test/知识召回测试集_v4.json`（包含150个不同node的样本）

### 2. `知识召回评测.py`
统一的评测脚本，支持Qwen和OpenAI两种API。

**使用方法：**

**使用Qwen：**
```bash
python 知识召回评测.py --provider qwen --dataset ./test/知识召回测试集_v4.json
```

**使用OpenAI：**
```bash
python 知识召回评测.py --provider openai --dataset ./test/知识召回测试集_v4.json
```

**参数说明：**
- `--provider`: API提供商，可选 `qwen` 或 `openai`（默认：qwen）
- `--dataset`: 测试集路径（默认：`./test/知识召回测试集_v4.json`）
- `--output`: 输出结果路径（可选，默认自动生成）
- `--api-key`: API密钥（可选，使用默认配置）
- `--base-url`: OpenAI的base_url（仅OpenAI需要，可选）

**输出：**
- `./知识召回_result/{provider}/{dataset_name}_{model}.json`

**功能：**
- 自动调用 `recall_knowledge_vector_tool` 进行知识召回
- 提取召回的知识点名称
- 记录评测结果（召回节点、目标节点、是否匹配）

### 3. `知识召回结果分析.py`
分析评测结果，计算准确率指标并生成Excel报告。

**使用方法：**
```bash
python 知识召回结果分析.py --input-dir ./知识召回_result --output recall_results_v4.xlsx
```

**参数说明：**
- `--input-dir`: 评测结果JSON文件目录（默认：`./知识召回_result`）
- `--output`: 输出Excel文件路径（默认：`recall_results_v4.xlsx`）

**输出：**
Excel文件包含三个工作表：
1. **File Summaries**: 每个评测文件的汇总统计
   - 总样本数
   - Hit@1, Hit@3, Hit@5 命中数
   - 准确率（Accuracy@1, Accuracy@3, Accuracy@5）

2. **Global Summary**: 全局汇总统计
   - 所有文件的总体命中数和准确率

3. **Detail Results**: 详细结果
   - 每个样本的问题、召回节点、目标节点
   - Top-1/3/5相似节点及相似度分数
   - 是否命中（Hit@1/3/5）

**功能：**
- 使用Neo4j查询知识图谱
- 使用Jaro-Winkler相似度算法匹配节点
- 计算Hit@1, Hit@3, Hit@5准确率
- 生成详细的Excel分析报告

## 完整评测流程

### 步骤1：生成测试集
```bash
cd 认知增强数据构造/评测集
python 生成知识召回测试集.py
```

### 步骤2：运行评测
```bash
# Qwen评测
python 知识召回评测.py --provider qwen

# OpenAI评测
python 知识召回评测.py --provider openai
```

### 步骤3：分析结果
```bash
python 知识召回结果分析.py
```

## 依赖安装

```bash
# 基础依赖
pip install dashscope openai neo4j jellyfish pandas openpyxl tqdm

# Neo4j数据库需要单独安装和配置
# 确保Neo4j服务运行在 bolt://localhost:7687
# 用户名：neo4j，密码：51265903089
```

## 注意事项

1. **Neo4j连接**：结果分析需要连接到Neo4j知识图谱数据库，确保数据库服务正在运行。

2. **API密钥**：默认配置中已包含API密钥，如需使用自己的密钥，可通过命令行参数传入。

3. **测试集格式**：测试集JSON文件应包含以下字段：
   - `messages`: 对话消息列表（至少包含system和user消息）
   - `node`: 目标知识点名称（用于评测）

4. **评测结果格式**：评测结果JSON文件会在原测试集基础上添加：
   - `recall_node`: 模型召回的知识点名称
   - `error`: 如果评测出错，记录错误信息

## 与老版本的区别

1. **工具更新**：使用 `recall_knowledge_vector_tool` 替代 `recall_knowledge_tool`
2. **状态向量**：支持三维状态向量 `[m, u, c]`
3. **统一评测**：Qwen和OpenAI评测合并在一个脚本中
4. **数据格式**：适配v4版本的数据格式

