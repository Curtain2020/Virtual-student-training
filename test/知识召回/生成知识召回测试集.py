"""
从v4数据中提取知识召回测试集
只保留到知识召回阶段的数据，用于评测模型的知识召回能力
"""
import json
import os
import random

def load_json_file(file_path):
    """加载JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_recall_test_data(data_path, output_path, max_nodes=150):
    """
    从v4知识召回数据中提取测试集，按node去重，抽取指定数量的不同node
    
    Args:
        data_path: v4知识召回阶段生成的JSON文件路径
        output_path: 输出测试集路径
        max_nodes: 最大不同node数量，默认150
    """
    # 加载数据
    data = load_json_file(data_path)
    
    # 使用字典按node分组，每个node只保留第一个样本
    node_to_sample = {}
    
    for item in data:
        # 提取到知识召回阶段的数据
        # 只保留：system, user, assistant(带tool_calls), tool
        messages = item.get('messages', [])
        
        # 找到assistant的tool_calls消息和对应的tool消息
        recall_messages = []
        found_tool_call = False
        
        for msg in messages:
            if msg.get('role') == 'system':
                recall_messages.append(msg)
            elif msg.get('role') == 'user':
                recall_messages.append(msg)
            elif msg.get('role') == 'assistant' and 'tool_calls' in msg:
                recall_messages.append(msg)
                found_tool_call = True
            elif msg.get('role') == 'tool' and found_tool_call:
                recall_messages.append(msg)
                break  # 只取第一个tool响应
        
        # 如果找到了完整的召回流程，添加到测试集
        if len(recall_messages) >= 4:  # system, user, assistant, tool
            # 优先使用数据中已有的node字段
            target_node = item.get('node')
            
            # 如果没有node字段，尝试从assistant的tool_calls中提取
            if not target_node:
                for msg in recall_messages:
                    if msg.get('role') == 'assistant' and 'tool_calls' in msg:
                        tool_calls = msg.get('tool_calls', [])
                        if tool_calls and len(tool_calls) > 0:
                            try:
                                func_info = tool_calls[0].get('function', {})
                                if func_info.get('name') == 'recall_knowledge_vector_tool':
                                    args_str = func_info.get('arguments', '{}')
                                    args = json.loads(args_str) if isinstance(args_str, str) else args_str
                                    target_node = args.get('name')
                                    break
                            except Exception as e:
                                pass
            
            # 如果还是没找到，尝试从tool的content中提取
            if not target_node:
                for msg in recall_messages:
                    if msg.get('role') == 'tool':
                        content = msg.get('content', '')
                        if isinstance(content, list) and len(content) > 0:
                            tool_content = content[0]
                            if isinstance(tool_content, dict):
                                target_node = tool_content.get('node_name')
                                break
                        elif isinstance(content, str):
                            try:
                                tool_content = json.loads(content)
                                if isinstance(tool_content, dict):
                                    target_node = tool_content.get('node_name')
                                    break
                            except:
                                pass
                        break
            
            # 如果找到了目标节点，且该node还没有样本，则添加
            if target_node and target_node not in node_to_sample:
                test_item = {
                    "messages": recall_messages,
                    "node": target_node  # 目标节点名称，用于评测
                }
                node_to_sample[target_node] = test_item
    
    # 转换为列表
    test_data = list(node_to_sample.values())
    
    # 如果node数量超过max_nodes，随机抽取
    if len(test_data) > max_nodes:
        test_data = random.sample(test_data, max_nodes)
        print(f"从 {len(node_to_sample)} 个不同node中随机抽取了 {max_nodes} 个")
    else:
        print(f"共找到 {len(test_data)} 个不同node（少于 {max_nodes} 个，全部保留）")
    
    # 保存测试集
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)
    
    print(f"成功生成测试集：{len(test_data)} 个样本（每个node一个样本）")
    print(f"保存路径：{output_path}")
    
    return test_data

if __name__ == "__main__":
    # 从v4-state-m-0-1中提取测试集
    data_path = "../v4-state-m-0-1/1-知识召回阶段-m层/知识召回阶段_m层.json"
    output_path = "./test/知识召回测试集_v4.json"
    
    # 生成测试集（抽取150个不同的node）
    extract_recall_test_data(data_path, output_path, max_nodes=150)

