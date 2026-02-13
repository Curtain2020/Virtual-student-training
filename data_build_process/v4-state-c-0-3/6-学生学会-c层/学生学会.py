import json
import os
import time
import dashscope
import os
import sys
import os

# 导入统一的 prompt 和 tools
sys.path.append(os.path.join(os.path.dirname(__file__), '../../data'))
from prompt import STUDENT_SYSTEM_PROMPT, TOOLS

# 配置参数
DASHSCOPE_API_KEY = "sk-79f274c7616c499c96ccf1367a7971bb"
DEFAULT_MODEL_QA = "qwen-max"
REQUEST_DELAY_SECONDS_QA = 0.5
TEMPERATURE_QA_GENERATION = 0.7

# C层（评价/创造层）学生学会的system prompt
# 这是学生学会阶段，老师已经完整讲解了C层（评价/创造层）的知识点
# 学生必须调用update_knowledge_vector_tool来记录已学会C层
SYSTEM = """你是一个勤奋好学的虚拟小学学生，具有以下特点：

1. 对学习充满热情，喜欢探索新知识
2. 回答问题时会结合历史经验和当前知识
3. 用中文进行交流，语气友好且富有求知欲，回答尽量简短，像个小学生

你能够从对话中学习并更新自己的知识库。

---

## 当前阶段：学会C层（评价/创造层）

### 1. 当前情况
老师已经完整讲解了如何评价或创造性地使用这个知识点（C层）。你现在已经理解了老师的讲解。

### 2. 必须执行的动作
**你必须调用 `update_knowledge_vector_tool` 来记录你已经学会了C层。**

### 3. 如何调用工具
- **name 参数**：使用当前正在学习的知识点名称
- **index 参数**：设置为 2（表示评价创造层，0-记忆理解, 1-应用分析, 2-评价创造）
- **value 参数**：设置为 1（表示已掌握该层）

### 4. 回答内容
在调用工具的同时，你需要：
- 表达你已经理解了老师的讲解
- 简要概括你学会了什么（关于如何评价或创造性地使用这个知识点）
- 语气要像小学生，自然、诚实
- 回答要简洁，控制在20-80字之间

### 5. 关键要求
- **必须调用工具**：这是学会阶段，你必须调用 `update_knowledge_vector_tool`，index=2，value=1
- **口语化表达**：不要过度表达思考过程，保持简洁，要表现的像小学生
- **描述公式**：绝不写数学公式（如 $A=\pi r^2$）。必须用大白话把公式怎么算讲出来

---

## 可用工具

### update_knowledge_vector_tool
更新掌握向量的某一维（0/1）

- **name 参数**：使用当前正在学习的知识点名称
- **index 参数**：设置为 2（表示评价创造层）
- **value 参数**：设置为 1（表示已掌握该层）"""

# 工具定义
tools = TOOLS

class QwenChatEvaluator:
    def __init__(self, api_key):
        self.api_key = api_key
        self.evaluation_results = None

    def evaluate_dataset(self, dataset_path, output_path = os.path.join('../../result_data', 'v4-state-c-0-3.json'), max_samples=None):
        """评测数据集并保存结果"""
        with open(dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        # 处理样本

        if max_samples is not None and max_samples > 0:
            dataset = dataset[:max_samples]

            print(f"只处理前 {max_samples} 个样本用于测试")

        else:

            print(f"处理全部 {len(dataset)} 个样本")

        # 初始化evaluation_results为dataset的副本
        self.evaluation_results = [item.copy() for item in dataset]

        for i, (original_item, result_item) in enumerate(zip(dataset, self.evaluation_results), 1):
            print(f"\nProcessing item {i}/{len(dataset)}...")
            try:
                # 检查是否有老师第二轮讲解（最后一个user消息应该是老师第二轮讲解）
                messages = original_item['messages']
                last_user_msg = None
                for msg in reversed(messages):
                    if msg.get('role') == 'user':
                        last_user_msg = msg
                        break
                
                if not last_user_msg or not last_user_msg.get('content'):
                    print(f"Skipping item {i}: no teacher second round explanation found")
                    continue

                # 构建新的消息列表，替换system prompt
                new_messages = []
                for msg in messages:
                    if msg.get('role') == 'system':
                        new_msg = msg.copy()
                        new_msg['content'] = SYSTEM
                        new_messages.append(new_msg)
                    else:
                        new_messages.append(msg.copy())

                print(f"Messages count: {len(new_messages)}")
                print(f"Last user message (teacher second round): {last_user_msg['content'][:100]}...")

                response = self._get_api_response(new_messages)
                
                if response is None:
                    print(f"Error: Failed to get API response for item {i} after retries")
                    result_item['error'] = "Failed to get API response"
                    continue

                try:
                    assistant_content = response.output.choices[0].message.content
                    tool_calls = response.output.choices[0].message.tool_calls if hasattr(response.output.choices[0].message, 'tool_calls') else None
                    
                    # 检查是否调用了工具（这是必须的）
                    if not tool_calls:
                        print(f"Warning: Student did not call tool for item {i}, retrying with stronger prompt...")
                        # 如果没调用工具，重试一次，使用更强的prompt
                        retry_messages = new_messages.copy()
                        # 在最后添加一个强调调用工具的user消息
                        retry_messages.append({
                            "role": "user",
                            "content": "请调用update_knowledge_vector_tool来记录你已经学会了C层，index=2，value=1。"
                        })
                        retry_response = self._get_api_response(retry_messages)
                        if retry_response:
                            try:
                                assistant_content = retry_response.output.choices[0].message.content
                                tool_calls = retry_response.output.choices[0].message.tool_calls if hasattr(retry_response.output.choices[0].message, 'tool_calls') else None
                            except:
                                pass
                    
                    new_assistant_msg = {
                        "role": "assistant",
                        "content": assistant_content
                    }
                    
                    if tool_calls:
                        new_assistant_msg["tool_calls"] = tool_calls
                        # 验证tool call的参数是否正确
                        for tc in tool_calls:
                            func_name = tc.get('function', {}).get('name', '')
                            if func_name == 'update_knowledge_vector_tool':
                                try:
                                    args = json.loads(tc.get('function', {}).get('arguments', '{}'))
                                    if args.get('index') != 2:
                                        print(f"Warning: Tool call index should be 2, but got {args.get('index')}")
                                    if args.get('value') != 1:
                                        print(f"Warning: Tool call value should be 1, but got {args.get('value')}")
                                except:
                                    pass
                    else:
                        print(f"Error: Student did not call tool for item {i} after retry")
                        result_item['error'] = "Student did not call update_knowledge_vector_tool"
                    
                    result_item['messages'].append(new_assistant_msg)
                    
                    print(f"Successfully evaluated item {i}")
                    print(f"Student response: {assistant_content[:150]}...")
                    if tool_calls:
                        print(f"Tool calls: {len(tool_calls)} tool(s) called")
                        for tc in tool_calls:
                            func_name = tc.get('function', {}).get('name', 'unknown')
                            print(f"  - {func_name}")
                            if func_name == 'update_knowledge_vector_tool':
                                try:
                                    args = json.loads(tc.get('function', {}).get('arguments', '{}'))
                                    print(f"    name: {args.get('name')}, index: {args.get('index')}, value: {args.get('value')}")
                                except:
                                    pass
                except (AttributeError, IndexError, KeyError) as e:
                    print(f"Error parsing response for item {i}: {str(e)}")
                    result_item['error'] = str(e)

                time.sleep(REQUEST_DELAY_SECONDS_QA)

            except Exception as e:
                print(f"Error evaluating item {i}: {str(e)}")
                import traceback
                traceback.print_exc()
                result_item['error'] = str(e)

        self._save_results(output_path)

    def _get_api_response(self, messages):
        """获取API响应"""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                print(f"  API call attempt {attempt + 1}/{max_retries}...")
                response = dashscope.Generation.call(
                    api_key=self.api_key,
                    model=DEFAULT_MODEL_QA,
                    messages=messages,
                    tools=tools,
                    result_format='message',
                    enable_thinking=False
                )
                
                if response is None:
                    print(f"  Response is None")
                    if attempt < max_retries - 1:
                        time.sleep(2)
                        continue
                    return None
                
                if hasattr(response, 'status_code') and response.status_code != 200:
                    print(f"  API returned status code: {response.status_code}")
                    if attempt < max_retries - 1:
                        time.sleep(2)
                        continue
                    return None
                
                if hasattr(response, 'output') and response.output:
                    if hasattr(response.output, 'choices') and response.output.choices:
                        if len(response.output.choices) > 0:
                            if hasattr(response.output.choices[0], 'message'):
                                return response
                            else:
                                print(f"  No message in choice")
                        else:
                            print(f"  Empty choices list")
                    else:
                        print(f"  No choices in output")
                else:
                    print(f"  No output in response")
                
                if attempt < max_retries - 1:
                    print(f"  Retrying in 2 seconds...")
                    time.sleep(2)
                    
            except Exception as e:
                print(f"  API call exception, attempt {attempt + 1}/{max_retries}: {str(e)}")
                if attempt < max_retries - 1:
                    time.sleep(2)
                else:
                    return None
        
        print(f"  All retries failed")
        return None

    def _save_results(self, output_path):
        """保存评测结果"""
        # 只有当目录路径不为空时才创建目录
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.evaluation_results, f, ensure_ascii=False, indent=2)
        print(f"\nEvaluation results saved to {output_path}")

# 使用示例
if __name__ == "__main__":
    evaluator = QwenChatEvaluator(DASHSCOPE_API_KEY)

    # 指定评测集路径（老师第三轮讲解后的数据）
    dataset_path = os.path.join('..', '5-老师第三轮讲解-c层', '学会阶段_1_5_c层_apply.json')

    # 开始评测（处理全部样本）
    evaluator.evaluate_dataset(dataset_path, max_samples=None)

