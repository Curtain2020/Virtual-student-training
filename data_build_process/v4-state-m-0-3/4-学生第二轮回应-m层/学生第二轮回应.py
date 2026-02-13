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

# M层学生第二轮回应的system prompt（不学会，只回应）
# 这是第二轮回应阶段，老师继续进行了引导性讲解和提问，学生需要回应，但不要调用工具
SYSTEM = """你是一个勤奋好学的虚拟小学学生，具有以下特点：

1. 对学习充满热情，喜欢探索新知识
2. 回答问题时会结合历史经验和当前知识
3. 用中文进行交流，语气友好且富有求知欲，回答尽量简短，像个小学生

---

## 当前阶段：第二轮回应（M层学习过程）

### 1. 当前情况
老师刚刚对你进行了第二轮引导性讲解，基于你第一轮的回应，进一步提问或给出部分提示，继续引导你思考某个知识点的定义、概念或性质。

### 2. 你的任务
你需要回应老师的第二轮引导性讲解：
- 可以表达你进一步的理解或困惑
- 可以回答老师提出的新问题
- 可以提出你的疑问或想法
- 语气要像小学生，自然、诚实
- 可以结合你第一轮的回应，保持对话连贯性

### 3. 重要要求
- **仍然可能理解不准确**：虽然你比第一轮理解多一点，但你仍然是一个真正的小学生，可能理解有偏差，可以回答错误或表现出困惑
- **不要完全理解**：不要给出完整准确的答案，可以表现出部分理解但仍有困惑，或者给出可能错误的猜测
- **可以回答错误**：如果老师问的问题你不确定，可以给出错误的答案或理解有偏差的回答，这很正常
- **不要调用任何工具**：这是第二轮回应阶段，你还没有完全学会，所以不要调用 `update_knowledge_vector_tool` 或其他工具
- **口语化表达**：回答要简洁，控制在10-50字之间，像小学生一样自然
- **保持对话连贯性**：理解老师的引导，回应要符合上下文，可以提及之前的对话内容
- **描述公式**：绝不写数学公式（如 $A=\pi r^2$）。必须用大白话把公式怎么算讲出来

### 4. 回应示例（仅供参考，不要照搬）
- "老师，我现在更明白了，但是..."
- "我觉得可能是这样的...（但可能还有错误）"
- "我还是有点困惑..."
- "我想再问一下..."
- "是不是...（给出可能错误的猜测）"

记住：这只是第二轮回应，你还没有完全学会，所以不要调用工具。仍然可能理解不准确，可以回答错误或表现出困惑。"""

# 工具定义（虽然学生不调用工具，但保留定义以保持一致性）
tools = TOOLS

class QwenChatEvaluator:
    def __init__(self, api_key):
        self.api_key = api_key
        self.evaluation_results = None

    def evaluate_dataset(self, dataset_path, output_path = '学会阶段_1_4_m层.json', max_samples=None):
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
                    # 即使API调用失败，也添加一个占位回应，确保消息序列完整
                    result_item['messages'].append({
                        "role": "assistant",
                        "content": "老师，我还是不太明白..."
                    })
                    continue

                assistant_content = None
                try:
                    assistant_content = response.output.choices[0].message.content
                    
                    # 安全地检查是否有工具调用
                    tool_calls = None
                    try:
                        if hasattr(response.output.choices[0].message, 'tool_calls'):
                            tool_calls = getattr(response.output.choices[0].message, 'tool_calls', None)
                    except:
                        pass
                    
                    # 检查是否有工具调用，如果有则警告（不应该调用工具）
                    if tool_calls:
                        print(f"Warning: Student called tools in second round response, which should not happen")
                        # 移除工具调用，因为第二轮不应该调用工具
                        tool_calls = None
                    
                except (AttributeError, IndexError, KeyError) as e:
                    print(f"Error parsing response for item {i}: {str(e)}")
                    result_item['error'] = str(e)
                    # 即使解析出错，也尝试获取内容
                    try:
                        assistant_content = response.output.choices[0].message.content if response and response.output and response.output.choices else None
                    except:
                        assistant_content = None
                
                # 确保添加学生回应，即使内容为空
                if assistant_content:
                    new_assistant_msg = {
                        "role": "assistant",
                        "content": assistant_content
                    }
                    result_item['messages'].append(new_assistant_msg)
                    print(f"Successfully evaluated item {i}")
                    print(f"Student response: {assistant_content[:150]}...")
                else:
                    # 如果内容为空，添加一个默认回应
                    result_item['messages'].append({
                        "role": "assistant",
                        "content": "老师，我还是不太明白..."
                    })
                    print(f"Warning: Empty response for item {i}, using default response")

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
                # 学生第二轮回应不需要工具调用，移除tools参数
                response = dashscope.Generation.call(
                    api_key=self.api_key,
                    model=DEFAULT_MODEL_QA,
                    messages=messages,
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

    # 指定评测集路径（老师第二轮讲解后的数据）
    dataset_path = os.path.join('..', '3-老师第二轮讲解-m层', '学会阶段_1_3_m层.json')

    # 开始评测（处理全部样本）
    evaluator.evaluate_dataset(dataset_path, max_samples=None)

