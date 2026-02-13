import json
import random
import uuid
import time
import dashscope
import sys
import os

# 导入统一的 prompt 和 tools
sys.path.append(os.path.join(os.path.dirname(__file__), '../../data'))
from prompt import STUDENT_SYSTEM_PROMPT, TOOLS

# DashScope API配置
DASHSCOPE_API_KEY = "sk-79f274c7616c499c96ccf1367a7971bb"
DEFAULT_MODEL_QA = "qwen-max"
REQUEST_DELAY_SECONDS_QA = 0.5
TEMPERATURE_QA_GENERATION = 0.7

def load_json_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)

def load_graph_data_to_qa_format(graph_file_path):
    """
    从图谱数据中提取QA数据，转换为扁平化格式
    返回格式: [{"node_name": "...", "level_zh": "...", "question": "...", "answer": "...", "status": ...}, ...]
    """
    graph_data = load_json_file(graph_file_path)
    qa_list = []
    
    for node in graph_data.get('nodes', []):
        properties = node.get('properties', {})
        node_name = properties.get('node_name', '')
        bloom_qa_pairs = properties.get('bloom_qa_pairs', [])
        
        for qa_pair in bloom_qa_pairs:
            qa_list.append({
                "node_name": node_name,
                "level_zh": qa_pair.get('level_zh', ''),
                "question": qa_pair.get('question', ''),
                "answer": qa_pair.get('answer', ''),
                "status": 1  # 默认status为1，因为图谱数据都是已标注的
            })
    
    return qa_list

# 学生思考时的回复模板
THINKING_RESPONSES = [
    "这个问题……呃……我好像有点印象……我想一想",
    "老师，让我想一想",
    "我好像有印象，让我想想看",
    "让我回忆一下",
    "这个知识点我好像学过，让我想想"
]

# M层和U层已掌握但C层未掌握的回答prompt（知识召回阶段）
right_prompt_mu_apply = """你是一个勤奋好学的虚拟小学学生。你已经掌握了某个知识点的定义、概念、性质（M层），也掌握了如何应用它来解决实际问题或进行分析（U层），但还没有完全掌握如何评价或创造性地使用这个知识点（C层）。

## 当前阶段：知识召回阶段

### 1. 当前情况
老师提出了一个评价层或创造层的问题。你需要先调用 `recall_knowledge_vector_tool` 来查询这个知识点的掌握情况。

### 2. 执行动作
你的第一步是调用 `recall_knowledge_vector_tool`，从问题中提取最核心的"知识点名称"，作为 `name` 参数传入。

### 3. 响应方式
在收到工具返回的结果后，根据 `status=[1,1,0]`（M层和U层已掌握，C层未掌握）来组织你的回答：

- **直接表达不会**：一定要明确表达自己还不会回答这个问题（只说一遍即可）
- **讲相关概念**：简单讲一下自己知道的内容，必须控制在10-20字以内，不要举例子，不要做延伸
- **语气自然**：像小学生一样，诚实、自然

### 4. 关键原则
- **诚实表达**：直接说不会，不要尝试给出完整答案
- **简洁是关键**：回答要简洁，必须控制在50字以内
- **描述公式**：绝不写数学公式（如 $A=\pi r^2$）。必须用大白话把公式怎么算讲出来

参考资料：
"""

class QwenChat():
    def __init__(self, api_key):
        self.api_key = api_key
        dashscope.api_key = api_key

    def get_message(self, message, used_model=DEFAULT_MODEL_QA, temperature=TEMPERATURE_QA_GENERATION):
        while True:
            try:
                response = dashscope.Generation.call(
                    model=used_model,
                    messages=message,
                    temperature=temperature,
                    result_format='message'
                )
                if response and response.output and response.output.choices:
                    result = response.output.choices[0].message.content.strip()
                    print(f"Generated response: {result}")
                    return result
                else:
                    print(f"Empty response, retrying...")
                    time.sleep(REQUEST_DELAY_SECONDS_QA)
            except Exception as e:
                print(f'API call failed: {str(e)}')
                time.sleep(REQUEST_DELAY_SECONDS_QA)
        return None

def build_knowledge_qa_map(json_data):
    """
    构建知识点到qa对的映射，收集每个知识点的"记忆"、"理解"、"应用"、"分析"层级的qa对
    返回格式: {node_name: [{"level_zh": "记忆", "question": "...", "answer": "..."}, ...]}
    """
    knowledge_map = {}
    
    for item in json_data:
        node_name = item.get("node_name")
        level_zh = item.get("level_zh")
        
        # 收集"记忆"、"理解"、"应用"、"分析"层级的qa对
        if level_zh in ["记忆", "理解", "应用", "分析"]:
            if node_name not in knowledge_map:
                knowledge_map[node_name] = []
            
            knowledge_map[node_name].append({
                "level_zh": level_zh,
                "question": item.get("question", ""),
                "answer": item.get("answer", "")
            })
    
    return knowledge_map

def format_qa_content(qa_list):
    """
    将qa对列表格式化为字符串内容
    """
    content_parts = []
    for qa in qa_list:
        level = qa["level_zh"]
        question = qa["question"]
        answer = qa["answer"]
        content_parts.append(f"【{level}】\n问题：{question}\n答案：{answer}")
    
    return "\n\n".join(content_parts)

def generate_recall_training_data_c_status1_apply(json_data, student_responses, max_samples=None, full_graph_data=None):
    """
    生成C层status=[1,1,0]但问题为评价层或创造层的知识召回训练数据
    status格式：[1, 1, 0]，表示已掌握记忆+理解层（M层）和应用+分析层（U层），但未掌握评价+创造层（C层）
    问题层级：评价层或创造层（level_zh="评价"或"创造"）
    召回逻辑：content包含该知识点的"记忆"、"理解"、"应用"、"分析"qa对（因为m=1且u=1）
    学生回答：直接表达不会，但会讲一下相关概念
    """
    # 先构建知识点到qa对的映射
    # 如果提供了full_graph_data，使用它来构建knowledge_map（包含所有层级的数据）
    # 否则使用json_data（可能只包含评价/创造层）
    if full_graph_data:
        knowledge_map = build_knowledge_qa_map(full_graph_data)
    else:
        knowledge_map = build_knowledge_qa_map(json_data)
    
    # 筛选level_zh为"评价"或"创造"的数据（不检查status）
    apply_items = []
    for item in json_data:
        if item.get("level_zh") in ["评价", "创造"]:
            apply_items.append(item)
    
    print(f"找到 {len(apply_items)} 个评价层或创造层问题（C层未掌握）")
    # 限制样本数量

    if max_samples is not None and max_samples > 0:

        if max_samples is not None and max_samples > 0:

            apply_items = apply_items[:max_samples]

            print(f"只处理前 {max_samples} 个样本用于测试")

        else:

            print(f"处理全部 {len(apply_items)} 个样本")
    
    training_data_list = []
    qwen_chat = QwenChat(api_key=DASHSCOPE_API_KEY)

    for item in apply_items:
        thinking_response = random.choice(student_responses.get("thinking", THINKING_RESPONSES))
        node_name = item["node_name"]
        status_vector = [1, 1, 0]  # 已掌握记忆+理解和应用+分析，未掌握评价+创造
        
        data = {
            "messages": [
                {
                    "role": "system",
                    "content": STUDENT_SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": item["question"]  # 评价层或创造层问题
                },
                {
                    "role": "assistant",
                    "content": thinking_response,
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "recall_knowledge_vector_tool",
                                "arguments": json.dumps({"name": node_name}, ensure_ascii=False)
                            }
                        }
                    ]
                }
            ],
            "tools": TOOLS,
            "tool_choice": "auto"
        }

        # status=[1,1,0]：已掌握记忆层和应用层，召回该知识点的"记忆"、"理解"、"应用"、"分析"qa对
        qa_list = knowledge_map.get(node_name, [])
        recalled_content = format_qa_content(qa_list) if qa_list else ""
        
        data["messages"].append({
            "role": "tool",
            "name": "recall_knowledge_vector_tool",
            "content": [
                {
                    "node_name": node_name,
                    "status": status_vector,  # [1,1,0]
                    "content": recalled_content  # 召回"记忆"、"理解"、"应用"、"分析"的qa对
                }
            ]
        })
        
        # 使用qwen-max生成回答：直接表达不会，但会讲一下相关概念
        # 即使召回内容为空，也使用qwen生成回答，确保回答完整
        if recalled_content:
            prompt = [
                {"role": "system", "content": right_prompt_mu_apply + recalled_content},
                {"role": "user", "content": item["question"]},  # 评价层或创造层问题
            ]
        else:
            # 如果没有召回内容，仍然使用qwen生成回答，但提示没有参考资料
            prompt = [
                {"role": "system", "content": right_prompt_mu_apply + "（没有找到相关的记忆、理解、应用、分析内容）"},
                {"role": "user", "content": item["question"]},  # 评价层或创造层问题
            ]
        answer = qwen_chat.get_message(prompt)
        
        # 检查answer是否包含工具调用字符串，如果是则重新生成
        if answer and ("recall_knowledge_vector_tool" in answer or "update_knowledge_vector_tool" in answer):
            print(f"Warning: Generated answer contains tool call string, regenerating...")
            # 在prompt中明确强调不要写工具调用
            enhanced_prompt = prompt.copy()
            enhanced_prompt[0]["content"] = enhanced_prompt[0]["content"] + "\n\n重要提醒：你的回答应该是自然的中文对话，不要写任何工具调用的代码或字符串。直接表达你的想法即可。"
            answer = qwen_chat.get_message(enhanced_prompt)
            # 如果还是包含工具调用，使用默认回答
            if answer and ("recall_knowledge_vector_tool" in answer or "update_knowledge_vector_tool" in answer):
                print(f"Warning: Still contains tool call string, using default answer")
                answer = "老师，这个问题我还不会回答。我知道" + node_name + "的一些基本概念，但还不会评价或创造性地使用它。"
        
        # 确保answer不为空
        if not answer or not answer.strip():
            answer = "老师，这个问题我还不会回答。我知道" + node_name + "的一些基本概念，但还不会评价或创造性地使用它。"
        
        data["messages"].append({
            "role": "assistant",
            "content": answer
        })

        training_data_list.append(data)
        time.sleep(REQUEST_DELAY_SECONDS_QA)

    return training_data_list

def process_and_add_uuid(data):
    """处理数据，添加UUID和格式化"""
    processed_data = []
    
    for item in data:
        # 删除tool_choice和tools
        if 'tool_choice' in item:
            del item['tool_choice']
        if 'tools' in item:
            del item['tools']

        # SYSTEM 内容已使用 STUDENT_SYSTEM_PROMPT
        
        # 提取node名称
        for message in item['messages']:
            if message.get('role') == 'assistant' and 'tool_calls' in message:
                try:
                    tool_call = message['tool_calls'][0]
                    arguments = json.loads(tool_call['function']['arguments'])
                    item['node'] = arguments.get('name', '')
                    break
                except (json.JSONDecodeError, KeyError, IndexError):
                    item['node'] = ''

        # 添加UUID和格式化tool返回
        for message in item['messages']:
            if message.get('role') == 'assistant' and 'tool_calls' in message:
                tool_call_id = str(uuid.uuid4())
                message['tool_calls'][0]['id'] = tool_call_id
                
                # 找到对应的tool返回消息并格式化
                for tool_msg in item['messages']:
                    if tool_msg.get('role') == 'tool' and tool_msg.get('name') == 'recall_knowledge_vector_tool':
                        if isinstance(tool_msg['content'], list) and len(tool_msg['content']) > 0:
                            tool_msg['content'] = json.dumps(tool_msg['content'][0], ensure_ascii=False)
                            tool_msg['tool_call_id'] = tool_call_id
                        break
                break

        # 只保留前5条消息（system, user, assistant with tool_call, tool, assistant answer）
        messages = item['messages'][:5] if len(item['messages']) >= 5 else item['messages']
        new_item = {
            'messages': messages,
            'node': item.get('node', '')
        }
        processed_data.append(new_item)

    return processed_data

# 主程序
if __name__ == "__main__":
    # 加载JSON数据（使用小学数学图谱_v3.json，因为它包含完整的bloom_qa_pairs）
    
    # 加载筛选后的raw数据（只包含评价/创造层）
    json_data = load_json_file('../../data/raw_data/v4-state-c-0-1_raw.json')
    # 加载完整的图谱数据（用于构建knowledge_map，包含所有层级的数据）
    full_graph_data = load_graph_data_to_qa_format('../../data/小学数学图谱_v3.json')
    student_responses = load_json_file('../../data/student_responses.json')

    # 生成C层status=[1,1,0]但问题为评价层或创造层的训练数据（处理全部样本）
    # 传入full_graph_data用于构建knowledge_map（包含M和U层数据）
    training_data_list = generate_recall_training_data_c_status1_apply(json_data, student_responses, max_samples=None, full_graph_data=full_graph_data)

    # 保存原始格式
    output_file_raw = '知识召回阶段_c层_status1_apply_raw.json'
    with open(output_file_raw, 'w', encoding='utf-8') as file:
        json.dump(training_data_list, file, indent=2, ensure_ascii=False)

    print(f"\nC层status=[1,1,0]评价层或创造层问题原始训练数据已保存到文件：{output_file_raw}，共 {len(training_data_list)} 条")

    # 处理并添加UUID
    processed_data = process_and_add_uuid(training_data_list)

    # 保存处理后的数据
    output_file = '知识召回阶段_c层_status1_apply.json'
    with open(output_file, 'w', encoding='utf-8') as file:
        json.dump(processed_data, file, indent=2, ensure_ascii=False)

    print(f"C层status=[1,1,0]评价层或创造层问题处理后的训练数据已保存到文件：{output_file}，共 {len(processed_data)} 条")

