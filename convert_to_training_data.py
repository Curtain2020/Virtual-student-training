import json
import os
from collections import defaultdict

# 定义工具结构
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "recall_knowledge_vector_tool",
            "description": "召回知识点与三维掌握向量",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "知识点名称"
                    }
                },
                "required": ["name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_knowledge_vector_tool",
            "description": "更新掌握向量的某一维（0/1）",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "知识点名称"
                    },
                    "index": {
                        "type": "integer",
                        "description": "层级索引（0-记忆理解, 1-应用分析, 2-评价创造）"
                    },
                    "value": {
                        "type": "integer",
                        "description": "设置为1（表示已掌握该层）"
                    }
                },
                "required": ["name", "index", "value"]
            }
        }
    }
]

def convert_messages_to_conversations(messages):
    """将messages格式转换为conversations格式"""
    conversations = []
    system_content = None
    # 当模型调用 update_knowledge_vector_tool 且同一 assistant message 中包含学生学会后的回复时，
    # 我们需要把该回复在对应的 tool observation 之后以 gpt 的形式追加到 conversations 中。
    pending_post_tool_gpt = None

    # 采用索引遍历，以便查看后续消息是否存在真实的 tool observation
    for idx, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content", "")
        
        if role == "system":
            system_content = content
            continue
        elif role == "user":
            conversations.append({
                "from": "human",
                "value": content
            })
        elif role == "assistant":
            # 如果包含 tool_calls，保留 function_call。
            # 特别处理 update_knowledge_vector_tool：如果该 assistant 同时包含要作为“学会后回复”的 content，
            # 则延后到对应的 tool observation 之后再追加为 gpt。
            if "tool_calls" in message and message["tool_calls"]:
                for tool_call in message["tool_calls"]:
                    func_info = tool_call.get("function", {})
                    tool_name = func_info.get("name", "")
                    arguments_str = func_info.get("arguments", "{}")
                    try:
                        arguments = json.loads(arguments_str)
                    except:
                        arguments = {}
                    conversations.append({
                        "from": "function_call",
                        "value": json.dumps({
                            "name": tool_name,
                            "arguments": arguments
                        }, ensure_ascii=False)
                    })
                    # 如果是 update_knowledge_vector_tool 并且当前 assistant 有 content（学生学会后的回复）
                    # 则保存到 pending_post_tool_gpt，等遇到下一个 tool (observation) 时追加为 gpt
                    if tool_name == "update_knowledge_vector_tool" and content:
                        pending_post_tool_gpt = content
                    # 如果原始消息序列中没有对应的 tool observation，自动合成一个 observation
                    if tool_name == "update_knowledge_vector_tool":
                        found_tool_msg = False
                        has_real_observation = False
                        for later_msg in messages[idx+1:]:
                            if later_msg.get("role") == "tool" and later_msg.get("name") == "update_knowledge_vector_tool":
                                found_tool_msg = True
                                # 仅当后续 tool message 带有非空 content 时才认为有真实 observation
                                if later_msg.get("content"):
                                    has_real_observation = True
                                    break
                                # 如果找到了 tool message 但 content 为空，继续查找（仍视为无真实 observation）
                        # 仅当没有任何真实 tool observation 且后续也不存在对应的 tool message 时才合成 observation
                        if not has_real_observation and not found_tool_msg:
                            # 合成 observation 内容，包含调用参数作为返回信息
                            synth_tool_data = {
                                "name": arguments.get("name"),
                                "index": arguments.get("index"),
                                "value": arguments.get("value"),
                                "result": "success"
                            }
                            conversations.append({
                                "from": "observation",
                                "value": json.dumps(synth_tool_data, ensure_ascii=False)
                            })
                            # 如果有 pending 的学会后回复，紧跟在合成 observation 后追加
                            if pending_post_tool_gpt:
                                conversations.append({
                                    "from": "gpt",
                                    "value": pending_post_tool_gpt
                                })
                                pending_post_tool_gpt = None
                        else:
                            # 如果找到了后续的 tool message（即 found_tool_msg=True）但 content 为空，
                            # 我们不合成 observation，也不在此处追加 pending_post_tool_gpt。
                            # 若找到了带 content 的真实 observation（has_real_observation=True），后续处理 tool 消息时会追加 pending_post_tool_gpt（保持原有行为）。
                            pass
                # 不在这里直接追加 assistant 的 content（避免插入到 function_call 与 observation 之间）
            else:
                # 普通 assistant 回复（无工具调用）才保留
                if content:
                    conversations.append({
                        "from": "gpt",
                        "value": content
                    })
        elif role == "tool":
            # 处理tool返回
            tool_name = message.get("name", "")
            tool_content = message.get("content", "")
            
            try:
                # 尝试解析tool_content
                if isinstance(tool_content, str):
                    tool_data = json.loads(tool_content)
                else:
                    tool_data = tool_content
            except:
                tool_data = {"content": tool_content}

            # 对于 update_knowledge_vector_tool：如果没有 pending 的学会后回复（assistant 没有 content），则不保留 observation
            if tool_name == "update_knowledge_vector_tool" and not pending_post_tool_gpt:
                # 跳过追加 observation（按用户要求：没有学会回复时删除 observation）
                # 同时不改变 pending_post_tool_gpt（保持为 None）
                continue
            
            conversations.append({
                "from": "observation",
                "value": json.dumps(tool_data, ensure_ascii=False)
            })
            # 如果之前记录了 pending 的学会后回复，在 observation 之后追加为 gpt
            if pending_post_tool_gpt:
                conversations.append({
                    "from": "gpt",
                    "value": pending_post_tool_gpt
                })
                pending_post_tool_gpt = None
    
    # 清理：移除那些 observation 但之后没有紧跟 gpt 的条目（例如孤立的 observation）
    cleaned = []
    for i, item in enumerate(conversations):
        if item.get("from") == "observation":
            if i + 1 < len(conversations) and conversations[i + 1].get("from") == "gpt":
                cleaned.append(item)
            else:
                # 跳过孤立的 observation
                continue
        else:
            cleaned.append(item)

    conversations = cleaned
    return conversations, system_content

def process_file(file_path):
    """处理单个JSON文件"""
    print(f"正在处理: {os.path.basename(file_path)}")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    result = []
    for item in data:
        messages = item.get("messages", [])
        node = item.get("node", "")
        
        conversations, system_content = convert_messages_to_conversations(messages)
        
        if not conversations:
            continue
        
        # 如果没有system_content，使用默认值
        if not system_content:
            system_content = ""
        
        result.append({
            "conversations": conversations,
            "system": system_content,
            "tools": json.dumps(TOOLS, ensure_ascii=False)
        })
    
    return result

def main():
    result_data_dir = "/Users/cuizhanhao/Downloads/常用文件/代码仓库/old-code/认知增强数据构造/result_data"
    output_dir = "/Users/cuizhanhao/Downloads/常用文件/代码仓库/old-code/认知增强数据构造/training_data"
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 定义分组
    groups = {
        "1": [],
        "0-1": [],
        "0-2": [],
        "0-3": []
    }
    
    # 统计信息
    stats = defaultdict(lambda: {"count": 0, "conversations": 0, "files": []})
    
    # 读取所有文件
    files = [
        "v4-state-c-0-1.json",
        "v4-state-c-0-2.json",
        "v4-state-c-0-3.json",
        "v4-state-c-1.json",
        "v4-state-m-0-1.json",
        "v4-state-m-0-2.json",
        "v4-state-m-0-3.json",
        "v4-state-m-1.json",
        "v4-state-u-0-1.json",
        "v4-state-u-0-2.json",
        "v4-state-u-0-3.json",
        "v4-state-u-1.json"
    ]
    
    for filename in files:
        file_path = os.path.join(result_data_dir, filename)
        if not os.path.exists(file_path):
            print(f"文件不存在: {file_path}")
            continue
        
        # 确定分组（先检查更长的模式，避免误匹配）
        if "-0-1.json" in filename:
            group_key = "0-1"
        elif "-0-2.json" in filename:
            group_key = "0-2"
        elif "-0-3.json" in filename:
            group_key = "0-3"
        elif "-1.json" in filename and "-0-1.json" not in filename:
            group_key = "1"
        else:
            continue
        
        # 处理文件
        processed_data = process_file(file_path)
        groups[group_key].extend(processed_data)
        
        # 更新统计
        stats[group_key]["count"] += len(processed_data)
        stats[group_key]["files"].append(filename)
        for item in processed_data:
            stats[group_key]["conversations"] += len(item["conversations"])
        
        print(f"  - {filename}: {len(processed_data)} 条数据 -> {group_key}")
    
    # 保存分组文件
    for group_key, data in groups.items():
        output_file = os.path.join(output_dir, f"training_data_{group_key}.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"\n已保存: {output_file} ({len(data)} 条数据)")
    
    # 输出统计信息
    print("\n" + "="*80)
    print("统计数据")
    print("="*80)
    print(f"{'分组':<10} {'数据条数':<15} {'对话轮次总数':<20} {'来源文件数':<15}")
    print("-"*80)
    for group_key in ["1", "0-1", "0-2", "0-3"]:
        count = stats[group_key]["count"]
        conv_count = stats[group_key]["conversations"]
        file_count = len(stats[group_key]["files"])
        print(f"{group_key:<10} {count:<15} {conv_count:<20} {file_count:<15}")
    
    total_count = sum(s["count"] for s in stats.values())
    total_conv = sum(s["conversations"] for s in stats.values())
    total_files = len(set(f for s in stats.values() for f in s["files"]))
    print("-"*80)
    print(f"{'总计':<10} {total_count:<15} {total_conv:<20} {total_files:<15}")
    print("="*80)
    
    # 详细文件统计
    print("\n详细文件统计:")
    print("-"*80)
    for group_key in ["1", "0-1", "0-2", "0-3"]:
        print(f"\n分组 {group_key} 的文件:")
        for filename in stats[group_key]["files"]:
            print(f"  - {filename}")

if __name__ == "__main__":
    main()

