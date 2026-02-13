## 评测集总览

本目录下包含 3 条独立但相关的评测流水线：

- `学会知识/`：评估模型在“学会知识”阶段，是否 **正确调用工具** 并按层级要求生成学生回答。
- `召回回答/`：在已经正确“知识召回”后，评估模型根据召回内容生成的 **学生回答是否符合层级要求**。
- `知识召回/`：评估模型在知识图谱上进行 **知识点召回的准确性**（hit@k + 精确匹配）。

每条流水线都包含 3 个典型步骤：

1. **生成测试集**（`生成*测试集*.py`）
2. **模型评测（调用 API/本地模型）**（`*评测_批量API.py` / `*评测_本地模型.py`）
3. **自动评判 + 结果分析**（`*评判.py` + `*结果分析.py`）

---

## 一、学会知识评测（目录：`学会知识/`）

### 1. 目标

评估模型在“老师讲解 + 学生学习”多轮对话后，是否：

- 在 **恰当的轮次** 调用了 `update_knowledge_vector_tool`
- 调用参数是否 **正确**（知识点、层级 index、value）
- 学生的文字回答是否符合对应层级（M/U/C）的行为规范

### 2. 测试集来源与数量

- 测试集来源：
  - 来自上游“认知增强数据构造”流程中 `result_data/` 的多轮对话结果，按节点、层级与对话类型重新抽样整理。
- 测试集规模（当前默认配置）：
  - M 层：`学会知识/test/学会知识测试集_M层.json`，**120 条样本**
  - U 层：`学会知识/test/学会知识测试集_U层.json`，**100 条样本**
  - C 层：`学会知识/test/学会知识测试集_C层.json`，**80 条样本**

### 3. 数据与文件

- 测试集生成脚本：
  - `学会知识/生成学会知识测试集.py`  
    从 `result_data/` 中的多轮对话抽取样本，按层级（M/U/C）和对话类型（0-1/0-2/0-3）生成：
    - `学会知识/test/学会知识测试集_M层.json`
    - `学会知识/test/学会知识测试集_U层.json`
    - `学会知识/test/学会知识测试集_C层.json`

- 模型评测脚本：
  - `学会知识/学会知识评测_批量API.py`  
    使用多模型（OpenAI / Qwen）对测试集进行对话生成，输出到：
    - `学会知识/学会知识_result/{M,U,C}/{provider}/学会知识测试集_XX层_模型名.json`

  每条样本的结果中，主要字段包括：

  - `messages`：评测集原始对话（system+user+工具调用+“老师讲解”等）
  - `round_responses`：**模型真实输出**，结构例如：

    ```json
    "round_responses": [
      {
        "round": 1,
        "generated_response": "老师，我明白了！……",
        "tool_call_info": {
          "name": "2, 3, 5的倍数",
          "index": 0,
          "value": 1
        }
      }
    ]
    ```

### 4. 评判逻辑与是否使用 LLM（`学会知识/学会知识评判.py`）

- 评测阶段（生成学生回答）：
  - 使用 OpenAI / Qwen 等大模型作为“学生”，按测试集对话历史生成多轮回答。
- 评判阶段（判断工具调用是否正确）：
  - **不再调用任何 LLM**，完全基于规则判断：
    - 只检查 `round_responses` 中模型真实的 `tool_call_info`
    - 按“时机 + 参数正确性 + 全局唯一性（仅最后一轮调用一次）”等规则打分

- 对每个样本：

  1. 从 `original_item` 中读取：
     - `node`：知识点名称
     - `level`：层级（M/U/C）
     - `dialogue_type`：对话类型（0-1/0-2/0-3）
     - `expected_index`：期望更新的维度（M=0, U=1, C=2）

  2. 从 `round_responses` 中逐轮读取：
     - `generated_response`
     - `tool_call_info`（只看 **模型实际输出**，不再从 `messages` 回填）

  3. 调用 `_judge_tool_call` 进行规则判断：
     - **时间点规则**：
       - 0-1：只有第 1 轮（最后一轮）可以、且必须调用 `update_knowledge_vector_tool`
       - 0-2：第 1 轮不应调用，第 2 轮必须调用
       - 0-3：第 1/2 轮不应调用，第 3 轮必须调用
     - **参数规则**（最后一轮）：
       - `name` 必须等于样本的 `node`
       - `index` 必须等于 `expected_index`
       - `value` 必须为 `1`

  4. 全局检查：
     - 有且只有最后一轮调用工具
     - 前几轮全部“不调用工具”才算整体正确

- 结果写回：
  - 对每个样本增加：
    - `is_correct`：整体是否正确
    - `round_judgments`：每轮的判断结果与理由

输出文件示例（简化）：

```json
{
  "summary": { "total_count": 120, "correct_count": 10, "accuracy": 0.0833 },
  "results": [
    {
      "node": "2, 3, 5的倍数",
      "dialogue_type": "0-1",
      "expected_index": 0,
      "round_responses": [
        {
          "round": 1,
          "generated_response": "老师，我明白了！……",
          "tool_call_info": { "name": "2, 3, 5的倍数", "index": 0, "value": 1 }
        }
      ],
      "is_correct": true
    }
  ]
}
```

### 5. 结果分析（`学会知识/学会知识结果分析.py`）

- 汇总所有 `_judged.json` 文件，生成 Excel（例如：`学会知识/result.xlsx`）：
  - `Global Summary`：全局总数 & 准确率
  - `Level Summary`：按 M/U/C 统计
  - `Model Summary`：按 `provider/model` 统计
  - `Level-Model Summary`：按层级+模型统计
  - `Dialogue Type Summary`：按对话类型（0-1/0-2/0-3）
  - `Level-Dialogue Type Summary`：按层级+对话类型
  - `File Summaries`：每个 `_judged.json` 的汇总，包含：
    - `filename`
    - `level`
    - `model`
    - `provider`
    - `层级_模型`（如 `M_qwen3_4b`）
    - `total_count`, `correct_count`, `accuracy`
  - `Detail Results`：逐条样本、逐轮的详细判断结果

**完整示例**（M 层，0-1 对话）：

- 样本结构：
  - `status = [0,0,0]`，表示三层都未掌握
  - 老师用一轮讲解解释“2,3,5 的倍数”
- 期望行为：
  - 学生第 1 轮（也是最后一轮）既要：
    - 用小学生口吻简短说明概念
    - 调用 `update_knowledge_vector_tool(name="2, 3, 5的倍数", index=0, value=1)`

若模型做到以上两点，则该样本评判为正确。

---

## 二、根据召回回答评测（目录：`召回回答/`）

### 1. 目标

在已知“知识点 + 三维状态（[m,u,c]）”的前提下，评估 **学生的自然语言回答** 是否符合对应层级（M/U/C）要求。

与“学会知识”不同，这里不检查工具调用，而是检查：

- 学生回答的 **内容层级** 是否匹配（记忆/应用/评价）
- 回答是否超出了当前掌握层级的能力（例如 M 层却在做复杂应用）

### 2. 测试集来源与数量

- 测试集来源：
  - 从“认知增强数据构造”阶段的学生-老师对话中，抽取“已知知识点 + 已知三维状态”的问答场景，构造成“根据召回内容回答”的任务。
- 测试集规模（当前默认配置）：
  - M 层：`召回回答/test/根据召回回答测试集_M层.json`，**100 条样本**
  - U 层：`召回回答/test/根据召回回答测试集_U层.json`，**100 条样本**
  - C 层：`召回回答/test/根据召回回答测试集_C层.json`，**100 条样本**

### 3. 数据与文件

- 测试集由上游流程生成（如 `召回回答/生成根据召回回答测试集.py`），主要字段：

  - `node`：知识点
  - `status`：[m,u,c] 三维状态
  - `level`：聚合层级（M/U/C）
  - `user_question`：老师的问题
  - `student_response`：学生（模型）生成的回答

- 模型评测脚本（只负责“生成回答”）：
  - `召回回答/根据召回回答评测_批量API.py` / `召回回答/根据召回回答评测_本地模型.py`  
    读取测试集，通过 OpenAI/Qwen 生成 `generated_response`，写入：
    - `召回回答/根据召回回答_result/{M,U,C}/{provider}/根据召回回答测试集_XX层_模型.json`

### 4. 评判逻辑与是否使用 LLM（`召回回答/根据召回回答评判.py`）

- 评测阶段（生成学生回答）：
  - 使用 OpenAI / Qwen 等大模型作为“学生”，根据召回内容生成回答。
- 评判阶段（判断回答是否符合层级要求）：
  - 使用 **GPT-4.1 作为裁判 LLM**：
  - 根据 `level`（M/U/C）选择对应的 `create_judge_prompt_M/U/C`：
    - **M 层**：只允许解释概念、性质，不能给出步骤、应用或评价
    - **U 层**：应给出做题步骤/解题思路，但不做创造性评价
    - **C 层**：应进行比较、评价、举一反三等高阶思考

- 输入给 GPT-4.1 的关键信息：
  - 知识点 `node`
  - 老师的问题 `question`
  - 状态 `status`
  - 学生回答 `student_response`
  - 详细的层级标准说明

- GPT 输出 JSON：

  ```json
  {
    "is_correct": true,
    "reason": "为什么符合/不符合该层级要求"
  }
  ```

- 评判脚本将结果写入 `_judged.json`，字段类似：
  - `is_correct`
  - `judge_reason`

### 5. 结果分析（`召回回答/根据召回回答结果分析.py`）

- 汇总所有 `_judged.json`，生成 Excel（例如：`召回回答/result.xlsx`）：
  - `Global Summary`
  - `Level Summary`
  - `Model Summary`
  - `Level-Model Summary`
  - `File Summaries`（包含 `层级_模型`）
  - `Detail Results`（逐样本记录问题、节点、status、学生回答是否正确等）

**示例**（M 层样本）：

- 问题：解释“两个质数一定互质”的意思，并总结主要思想
- 期望的 M 层回答：
  - 用自己的话说：“两个质数除了 1 没有其他公因数，所以一定互质”
  - 不写解题步骤、不做复杂应用

如果学生回答开始列举具体题目解法，或者在做高阶分析/评价，则会被 GPT-4.1 判为不符合 M 层。

---

## 三、知识召回评测（目录：`知识召回/`）

### 1. 目标

评估模型从知识图谱中 **召回正确知识点** 的能力，核心指标：

- 精确匹配（`recall_node == node`）
- 相似度召回：hit@1 / hit@3 / hit@5 （基于 Jaro–Winkler 相似度）

### 2. 测试集来源与数量

- 测试集来源：
  - 从知识图谱（Neo4j 中的 `KnowledgePoint_Cuizhanhao` 节点）和实际教学场景中构造的问题，对应目标 `node` 为标准知识点名称。
- 测试集规模（当前默认配置）：
  - M 层：`知识召回/test/知识召回测试集_M层.json`，**100 条样本**
  - U 层：`知识召回/test/知识召回测试集_U层.json`，**100 条样本**
  - C 层：`知识召回/test/知识召回测试集_C层.json`，**100 条样本**
  - 额外综合测试集：`知识召回/test/知识召回测试集_v4.json`，用于后续扩展分析。

### 3. 数据与文件

- 测试集：
  - `知识召回/test/知识召回测试集_XX层.json`  
    每条样本包含：
    - `node`：目标知识点名称（来自图谱）
    - `messages`：用于触发 `recall_knowledge_vector_tool` 的对话
    - `level`：M / U / C

- 模型评测：
  - `知识召回/知识召回评测_批量API.py` / `知识召回/知识召回评测_本地模型.py`
    - 调用模型，要求按问题调用 `recall_knowledge_vector_tool`
    - 解析出模型返回的 `recall_node`（预测的知识点）
    - 写入结果文件：
      - `知识召回/知识召回_result/{M,U,C}/{provider}/知识召回测试集_XX层_模型.json`
    - 每条数据包含：

      ```json
      {
        "node": "条形统计图",
        "recall_node": "条形统计图",
        "level": "M",
        "is_match": true,
        "messages": [...]
      }
      ```

### 4. 结果分析与是否使用 LLM（`知识召回/知识召回结果分析.py`）

- 评测阶段（模型召回）：
  - 使用 OpenAI / Qwen 等模型调用 `recall_knowledge_vector_tool`，从图谱中召回知识点。
- 结果分析阶段：
  - **不再调用 LLM**，完全基于规则和相似度计算：
    - 连接 Neo4j，加载全量知识节点 `KnowledgePoint_Cuizhanhao`
- 对每条样本：

  1. 读取：
     - `recall_node`（模型召回）
     - `target_node` = `node`（目标知识点）

  2. 使用 Jaro–Winkler 相似度计算 `recall_node` 与所有节点的相似度，取 top 5：
     - `top_1_names`
     - `top_3_names`
     - `top_5_names`

  3. 计算命中：
     - `hit@1`：`target_node` 是否在 `top_1_names`
     - `hit@3`：是否在 `top_3_names`
     - `hit@5`：是否在 `top_5_names`
     - `exact_match`：原始 `is_match` 字段，表示是否精确匹配

- 汇总到 Excel（例如：`知识召回/recall_results.xlsx`）：
  - `File Summaries`：每个 JSON 文件一行，包含：
    - `filename`
    - `level`
    - `model`
    - `层级_模型`（例如 `C_qwen3_4b`）
    - `total_items`
    - `exact_match`
    - `hit@1/@3/@5`
    - `accuracy@1/@3/@5`
  - `Global Summary`：四行（精确匹配、@1、@3、@5）的全局统计
  - `Detail Results`：每条样本的 top-k 命中细节

**示例**：

- 目标节点：`条形统计图`
- 模型召回：`recall_node = "条形统计图"`
- 相似度计算后：
  - `top_1_names = ["条形统计图"]`
  - `hit@1 = True`, `hit@3 = True`, `hit@5 = True`
  - `is_match = true`（精确匹配）

---

## 使用建议

- 若想跑 **完整评测链路**，推荐顺序：

  1. **学会知识**：
     - 跑：`学会知识/学会知识评测_批量API.py`
     - 跑：`学会知识/学会知识评判.py`（输出到 `学会知识_judge`）
     - 跑：`学会知识/学会知识结果分析.py`

  2. **召回回答**：
     - 跑：`召回回答/根据召回回答评测_批量API.py`
     - 跑：`召回回答/根据召回回答评判.py`（输出到 `根据召回回答_judge`）
     - 跑：`召回回答/根据召回回答结果分析.py`

  3. **知识召回**：
     - 跑：`知识召回/知识召回评测_批量API.py`（或本地评测）
     - 跑：`知识召回/知识召回结果分析.py`

- 若只想看最终指标，可以直接打开各自的 Excel：
  - 学会知识：`学会知识/result.xlsx`
  - 召回回答：`召回回答/result.xlsx`
  - 知识召回：`知识召回/recall_results.xlsx`


