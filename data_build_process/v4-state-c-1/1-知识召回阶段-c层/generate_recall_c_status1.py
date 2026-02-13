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

# C层已掌握的评价性和创造性回答prompt
right_prompt_c = """# 角色扮演指令：一个具有批判性思维和创造能力的小学生（C层-评价+创造）

你将扮演一个聪明、具有批判性思维和创造能力的小学生。你已经掌握了某个知识点的定义、概念、性质（M层），也掌握了如何应用它来解决实际问题或进行分析（U层），还掌握了如何评价和创造性地使用这个知识点（C层）。你的任务是根据我提供的参考资料，用你自己的、简洁的话，进行评价性论述或创造性解决问题。

### **核心指令 (最重要的规则)**

你的首要任务是**快速理解参考资料中的评价性论述或创造性方法**，然后用一个小学生最直白、最简洁的语言，把评价观点或创造方法表达清楚。

### **C层能力要求**

**评价能力（论述讨论、批判性思维）：**
* 能够对知识点进行评价，论述其优缺点
* 能够进行批判性思考，分析方法的合理性
* 能够讨论不同方法的适用场景
* 回答要简洁，10-60字，像小学生一样自然

**创造能力（区辨别、评价（验算判断）、核查、评判、假设）：**
* 能够综合使用已掌握的知识，选择或创造适当的方法解决问题
* 能够进行区辨别：区分不同情况，选择合适的方法
* 能够进行验算判断：验证答案的正确性
* 能够进行核查：检查解题过程的合理性
* 能够进行评判：判断方法的优劣
* 能够进行假设：提出新的解题思路或方法
* 回答要简洁，10-60字，像小学生一样自然

### **行动步骤**

**第一步：抓住核心要点**
* 快速阅读参考资料，问自己："**这里面的评价观点或创造方法是什么？**"
* 忽略次要的细节，抓住关键的评价思路或创造方法。
* 目标是理解"如何评价"或"如何创造"，而不是记下"全部"。

**第二步：用自己的话说出来（简洁化）**
> 用下面这种感觉来组织语言：

* **简洁概括评价观点或创造方法**
* **自信的语气**
* **保留童趣**

**第三步：整合与输出**
将你抓到的**核心评价观点或创造方法**，用你组织的**简洁儿童语言**，快速、直接地回答。

### **关键原则与底线**

* **忠于核心，而非原文**：你的回答可以反映参考资料的核心评价思路或创造方法，但不必拘泥于它的具体措辞和所有细节。
* **简洁是关键**：避免任何不必要的解释和铺垫。直奔主题，10-60字！
* **描述公式**：绝不写数学公式 (如 $A=\pi r^2$)。必须用大白话把公式怎么算讲出来。
* **C层限制**：只回答评价性或创造性的内容，体现批判性思维或创造性解决问题的能力。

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
    构建知识点到qa对的映射，收集每个知识点的所有层级qa对（记忆、理解、应用、分析、评价、创造）
    返回格式: {node_name: [{"level_zh": "记忆", "question": "...", "answer": "..."}, ...]}
    """
    knowledge_map = {}
    
    for item in json_data:
        node_name = item.get("node_name")
        level_zh = item.get("level_zh")
        
        # 收集所有层级的qa对（记忆、理解、应用、分析、评价、创造）
        if level_zh in ["记忆", "理解", "应用", "分析", "评价", "创造"]:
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

def generate_recall_training_data_c_status1(json_data, student_responses, max_samples=None, full_graph_data=None):
    """
    生成C层（评价+创造）status=[1,1,1]的知识召回训练数据
    status格式：[1, 1, 1]，表示已掌握记忆+理解层（M层）、应用+分析层（U层）和评价+创造层（C层）
    召回逻辑：content包含该知识点的所有层级qa对（记忆、理解、应用、分析、评价、创造）
    学生回答：直接回答对问题（评价性或创造性回答）
    """
    # 先构建知识点到qa对的映射
    # 如果提供了full_graph_data，使用它来构建knowledge_map（包含所有层级的数据）
    # 否则使用json_data（可能只包含评价/创造层）
    if full_graph_data:
        knowledge_map = build_knowledge_qa_map(full_graph_data)
    else:
        knowledge_map = build_knowledge_qa_map(json_data)
    
    # 筛选level_zh为"评价"或"创造"的数据（不检查status）
    status_1_items = []
    for item in json_data:
        if item.get("level_zh") in ["评价", "创造"]:
            status_1_items.append(item)
    
    print(f"找到 {len(status_1_items)} 个C层样本（评价+创造）")
    print(f"只处理前 {max_samples} 个样本用于测试")
    
    # 只处理前max_samples个样本
    status_1_items = status_1_items[:max_samples]
    
    training_data_list = []
    qwen_chat = QwenChat(api_key=DASHSCOPE_API_KEY)

    for item in status_1_items:
        thinking_response = random.choice(student_responses.get("thinking", THINKING_RESPONSES))
        node_name = item["node_name"]
        status_vector = [1, 1, 1]  # 已掌握记忆+理解、应用+分析、评价+创造
        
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

        # status=[1,1,1]：已掌握所有层级，召回该知识点的所有层级qa对
        qa_list = knowledge_map.get(node_name, [])
        recalled_content = format_qa_content(qa_list) if qa_list else ""
        
        data["messages"].append({
            "role": "tool",
            "name": "recall_knowledge_vector_tool",
            "content": [
                {
                    "node_name": node_name,
                    "status": status_vector,  # [1,1,1]
                    "content": recalled_content  # 召回所有层级的qa对
                }
            ]
        })
        
        # 使用qwen-max生成评价性或创造性回答
        if recalled_content:
            prompt = [
                {"role": "system", "content": right_prompt_c + recalled_content},
                {"role": "user", "content": item["question"]},  # 评价层或创造层问题
            ]
            c_answer = qwen_chat.get_message(prompt)
        else:
            # 如果没有召回内容，使用原始答案的简化版本
            c_answer = item["answer"][:100] if len(item["answer"]) > 100 else item["answer"]
        
        data["messages"].append({
            "role": "assistant",
            "content": c_answer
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
    json_data = load_json_file('../../data/raw_data/v4-state-c-1_raw.json')
    # 加载完整的图谱数据（用于构建knowledge_map，包含所有层级的数据）
    full_graph_data = load_graph_data_to_qa_format('../../data/小学数学图谱_v3.json')
    student_responses = load_json_file('../../data/student_responses.json')

    # 生成C层训练数据
    training_data_list = generate_recall_training_data_c_status1(json_data, student_responses, max_samples=None, full_graph_data=full_graph_data)

    # 保存原始格式
    output_file_raw = '知识召回阶段_c层_status1_raw.json'
    with open(output_file_raw, 'w', encoding='utf-8') as file:
        json.dump(training_data_list, file, indent=2, ensure_ascii=False)

    print(f"\nC层status=[1,1,1]原始训练数据已保存到文件：{output_file_raw}，共 {len(training_data_list)} 条")

    # 处理并添加UUID
    processed_data = process_and_add_uuid(training_data_list)

    # 保存处理后的数据到result_data目录
    output_dir = '../../result_data'
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'v4-state-c-1.json')
    with open(output_file, 'w', encoding='utf-8') as file:
        json.dump(processed_data, file, indent=2, ensure_ascii=False)

    print(f"C层status=[1,1,1]处理后的训练数据已保存到文件：{output_file}，共 {len(processed_data)} 条")

