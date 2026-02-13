import json
import random
import uuid
import sys
import os

# 导入统一的 prompt 和 tools
sys.path.append(os.path.join(os.path.dirname(__file__), '../../data'))
from prompt import STUDENT_SYSTEM_PROMPT, TOOLS

def load_json_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)

# 学生思考时的回复模板
THINKING_RESPONSES = [
    "这个问题……呃……我好像有点印象……我想一想",
    "老师，让我想一想",
    "我好像有印象，让我想想看",
    "让我回忆一下",
    "这个知识点我好像学过，让我想想"
]

# 不知道的回复模板
DONT_KNOW_RESPONSES = [
    "老师，这个我好像没学过。你能讲一下吗？",
    "老师，我不太记得了，您能再讲一遍吗？",
    "这个我好像没学过，老师您能教教我吗？",
    "老师，我记不太清楚了，您能帮我回忆一下吗？"
]

def generate_recall_training_data_m(json_data, student_responses, max_samples=None):
    """
    生成M层（记忆+理解）的知识召回训练数据
    v4-state-m-0-3 只处理 status=[0,0,0] 的情况（M层未掌握）
    
    召回逻辑：
    - status=[0,0,0]：content为空字符串（不召回）
    - 学生直接说不知道，然后老师三轮讲解（苏格拉底教学法），学生学会
    """
    training_data_list = []
    
    # 筛选出"记忆"或"理解"层的数据
    m_layer_items = [item for item in json_data if item.get("level_zh") in ["记忆", "理解"]]
    
    print(f"找到 {len(m_layer_items)} 个记忆层或理解层问题")
    
    # 限制样本数量
    if max_samples is not None and max_samples > 0:
        m_layer_items = m_layer_items[:max_samples]
        print(f"只处理前 {max_samples} 个样本用于测试")

    for item in m_layer_items:
        thinking_response = random.choice(student_responses.get("thinking", THINKING_RESPONSES))
        dont_know_response = random.choice(student_responses.get("dont_know", DONT_KNOW_RESPONSES))

        # v4-state-m-0-3 只处理 status=[0,0,0] 的情况（M层未掌握）
        # 不处理 status=[1,0,0] 的情况（那是 v4-state-m-1 的任务）
        status_vector = [0, 0, 0]  # 未掌握记忆+理解

        node_name = item["node_name"]
        
        data = {
            "messages": [
                {
                    "role": "system",
                    "content": STUDENT_SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": item["question"]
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

        # [0,0,0]：未掌握，content为空字符串（不召回）
        data["messages"].append({
            "role": "tool",
            "name": "recall_knowledge_vector_tool",
            "content": [
                {
                    "node_name": node_name,
                    "status": status_vector,  # 使用向量格式 [0,0,0]
                    "content": ""  # status[0]==0时，不召回任何内容
                }
            ]
        })
        # 直接说不知道
        data["messages"].append({
            "role": "assistant",
            "content": dont_know_response
        })

        training_data_list.append(data)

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
    # 从raw_data读取数据
    json_data = load_json_file('../../data/raw_data/v4-state-m-0-3_raw.json')
    student_responses = load_json_file('../../data/student_responses.json')

    # 生成M层训练数据（处理全部样本）
    training_data_list = generate_recall_training_data_m(json_data, student_responses, max_samples=None)

    # 保存原始格式
    output_file_raw = '知识召回阶段_m层_raw.json'
    with open(output_file_raw, 'w', encoding='utf-8') as file:
        json.dump(training_data_list, file, indent=2, ensure_ascii=False)

    print(f"M层原始训练数据已保存到文件：{output_file_raw}，共 {len(training_data_list)} 条")

    # 处理并添加UUID
    processed_data = process_and_add_uuid(training_data_list)

    # 保存处理后的数据
    output_file = '知识召回阶段_m层.json'
    with open(output_file, 'w', encoding='utf-8') as file:
        json.dump(processed_data, file, indent=2, ensure_ascii=False)

    print(f"M层处理后的训练数据已保存到文件：{output_file}，共 {len(processed_data)} 条")

