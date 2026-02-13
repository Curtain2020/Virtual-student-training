import json
import os
import time
import dashscope
import os

# 配置参数
DASHSCOPE_API_KEY = "sk-79f274c7616c499c96ccf1367a7971bb"
DEFAULT_MODEL_QA = "qwen-max"
REQUEST_DELAY_SECONDS_QA = 0.5
TEMPERATURE_QA_GENERATION = 0.7

# C层老师第三轮讲解的system prompt（完整讲解）
SYSTEM = """你是一位小学数学老师，学生已经回应了你的前两轮引导性讲解。这是第三轮讲解，也是最后一轮，你需要完整、清晰地讲解这个知识点的如何评价或创造性地使用这个知识点，确保学生能够理解。

讲解要求：
1. 专注于数学问题：紧紧围绕当前要讲解的数学知识点，不要跑题，不要扯到其他无关的内容。讲解要聚焦在如何评价或创造性地使用这个数学知识点上。
2. 口语化表达：用口语化的方式讲解，像平时和学生聊天一样自然，但保持专业和准确。
3. 格式要求：不要写1. 2.这种编号，自然地讲就行。
4. 公式处理：不要直接写数学公式，用语言描述计算过程。
5. 回答长度：回答要简短，控制在30-60字左右。"""

# 工具定义（虽然老师不需要调用工具，但保留定义以保持一致性）
tools = [
    {
        "type": "function",
        "function": {
            "name": "recall_knowledge_vector_tool",
            "description": "查询知识点与掌握向量 status=[m,u,c]（0/1）",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "知识点名称"}
                },
                "required": ["name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_knowledge_vector_tool",
            "description": "更新掌握向量的某一维（index: 0/1/2, value: 0/1）",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "知识点名称"},
                    "index": {"type": "integer", "description": "维度索引：0-记忆理解,1-应用分析,2-评价创造"},
                    "value": {"type": "integer", "description": "赋值（0/1）"}
                },
                "required": ["name", "index", "value"]
            }
        }
    }
]

class QwenChatEvaluator:
    def __init__(self, api_key):
        self.api_key = api_key
        self.evaluation_results = None

    def evaluate_dataset(self, dataset_path, output_path = '学会阶段_1_5_c层_apply.json', max_samples=None):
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
                # 获取原始问题（第一个user消息）
                first_user = next((msg for msg in original_item['messages'] if msg['role'] == 'user'), None)
                # 获取所有user和assistant消息，构建完整的对话历史
                user_messages = [msg for msg in original_item['messages'] if msg['role'] == 'user']
                assistant_messages = [msg for msg in original_item['messages'] if msg['role'] == 'assistant']
                
                if len(user_messages) < 3 or len(assistant_messages) < 2:
                    print(f"Skipping item {i}: not enough messages (need at least 3 user and 2 assistant messages)")
                    continue
                
                # 老师第一轮讲解（倒数第三个user消息）
                teacher_first_round = user_messages[-3]
                # 学生第一轮回应（倒数第二个assistant消息）
                student_first_round = assistant_messages[-2]
                # 老师第二轮讲解（倒数第二个user消息）
                teacher_second_round = user_messages[-2]
                # 学生第二轮回应（最后一个assistant消息）
                student_second_round = assistant_messages[-1]

                if not first_user or not teacher_first_round or not student_first_round or not teacher_second_round or not student_second_round:
                    print(f"Skipping item {i}: missing required messages")
                    continue

                # 构建老师第三轮讲解的messages
                # system: 老师第三轮讲解的prompt
                # user: 原始问题
                # assistant: 老师第一轮讲解
                # user: 学生第一轮回应
                # assistant: 老师第二轮讲解
                # user: 学生第二轮回应
                new_system_message = {
                    "role": "system",
                    "content": SYSTEM
                }

                new_user_message_1 = first_user.copy()
                new_user_message_1['role'] = 'user'

                new_assistant_message_1 = teacher_first_round.copy()
                new_assistant_message_1['role'] = 'assistant'

                new_user_message_2 = student_first_round.copy()
                new_user_message_2['role'] = 'user'
                new_user_message_2.pop('tool_calls', None)

                new_assistant_message_2 = teacher_second_round.copy()
                new_assistant_message_2['role'] = 'assistant'

                new_user_message_3 = student_second_round.copy()
                new_user_message_3['role'] = 'user'
                new_user_message_3.pop('tool_calls', None)

                messages = [
                    new_system_message,
                    new_user_message_1,
                    new_assistant_message_1,
                    new_user_message_2,
                    new_assistant_message_2,
                    new_user_message_3
                ]
                print("Messages:", json.dumps(messages, ensure_ascii=False, indent=2))

                response = self._get_api_response(messages)
                
                if response is None:
                    print(f"Error: Failed to get API response for item {i} after retries")
                    teacher_content = ""
                else:
                    try:
                        teacher_content = response.output.choices[0].message.content
                        if not teacher_content:
                            print(f"Warning: Empty response content for item {i}, retrying...")
                            time.sleep(2)
                            response = self._get_api_response(messages)
                            if response and response.output and response.output.choices:
                                teacher_content = response.output.choices[0].message.content
                            else:
                                teacher_content = ""
                    except (AttributeError, IndexError, KeyError) as e:
                        print(f"Error parsing response for item {i}: {str(e)}")
                        print(f"Response structure: {response}")
                        teacher_content = ""
                
                if not teacher_content:
                    print(f"Warning: Still empty content for item {i}, skipping...")
                    # 即使为空也添加，但记录错误
                    result_item['error'] = "Empty teacher response"
                
                result_item['messages'].append(
                    {
                        "role": "user",
                        "content": teacher_content
                    }
                )
                if teacher_content:
                    print(f"Successfully evaluated item {i}")
                    print(f"Teacher response length: {len(teacher_content)}")
                    print(f"Teacher response preview: {teacher_content[:150]}...")
                else:
                    print(f"Failed to get teacher response for item {i}")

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
                # 老师讲解不需要工具调用，移除tools参数
                response = dashscope.Generation.call(
                    api_key=self.api_key,
                    model=DEFAULT_MODEL_QA,
                    messages=messages,
                    result_format='message',
                    enable_thinking=False
                )
                
                # 检查响应结构
                if response is None:
                    print(f"  Response is None")
                    if attempt < max_retries - 1:
                        time.sleep(2)
                        continue
                    return None
                
                # 检查是否有错误
                if hasattr(response, 'status_code') and response.status_code != 200:
                    print(f"  API returned status code: {response.status_code}")
                    if attempt < max_retries - 1:
                        time.sleep(2)
                        continue
                    return None
                
                # 检查响应内容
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
                import traceback
                traceback.print_exc()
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

    # 指定评测集路径（学生第二轮回应后的数据）
    dataset_path = os.path.join('..', '4-学生第二轮回应-c层', '学会阶段_1_4_c层_apply.json')

    # 开始评测（处理全部样本）
    evaluator.evaluate_dataset(dataset_path, max_samples=None)

