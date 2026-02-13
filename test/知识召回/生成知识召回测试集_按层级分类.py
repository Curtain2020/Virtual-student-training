"""
从 result_data 中提取知识召回测试集，按层级和 bloom 类别分类
- M层：100 个样本（"记忆" 50 个 + "理解" 50 个）
- U层：100 个样本（"应用" 50 个 + "分析" 50 个）
- C层：100 个样本（"评价" 50 个 + "创造" 50 个）
"""
import json
import os
import random
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

# 层级映射
LEVEL_MAPPING = {
    'm': 'M',
    'u': 'U',
    'c': 'C'
}

# Bloom 类别映射
BLOOM_CATEGORIES = {
    'M': ['记忆', '理解'],
    'U': ['应用', '分析'],
    'C': ['评价', '创造']
}

# 每个 bloom 类别需要的样本数
SAMPLES_PER_BLOOM = 50


def load_json_file(file_path: str) -> any:
    """加载JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_graph_data(graph_file_path: str) -> Dict[str, Dict[str, List[str]]]:
    """
    从图谱数据中加载并建立 node_name -> {level_zh: [question, ...]} 的映射
    
    Args:
        graph_file_path: 图谱数据文件路径
        
    Returns:
        Dict[str, Dict[str, List[str]]]: node_name -> {level_zh: [question, ...]}
    """
    print(f"正在加载图谱数据: {graph_file_path}")
    graph_data = load_json_file(graph_file_path)
    
    node_to_questions = defaultdict(lambda: defaultdict(list))
    
    for node in graph_data.get('nodes', []):
        properties = node.get('properties', {})
        node_name = properties.get('node_name', '')
        bloom_qa_pairs = properties.get('bloom_qa_pairs', [])
        
        for qa_pair in bloom_qa_pairs:
            level_zh = qa_pair.get('level_zh', '')
            question = qa_pair.get('question', '')
            if node_name and level_zh and question:
                node_to_questions[node_name][level_zh].append(question)
    
    print(f"已加载 {len(node_to_questions)} 个节点的图谱数据")
    return node_to_questions


def normalize_text(text: str) -> str:
    """标准化文本，用于模糊匹配"""
    # 去除标点、空格，转换为小写
    text = re.sub(r'[^\w]', '', text)
    return text.lower()


def match_bloom_category(
    node_name: str,
    user_question: str,
    level: str,
    graph_data: Dict[str, Dict[str, List[str]]]
) -> Optional[str]:
    """
    根据 node_name 和 user_question 匹配 bloom 类别
    
    Args:
        node_name: 知识点名称
        user_question: 用户问题
        level: 层级（M/U/C）
        graph_data: 图谱数据映射
        
    Returns:
        Optional[str]: bloom 类别（记忆/理解/应用/分析/评价/创造），如果无法匹配则返回 None
    """
    if node_name not in graph_data:
        return None
    
    node_questions = graph_data[node_name]
    possible_categories = BLOOM_CATEGORIES.get(level, [])
    
    # 标准化用户问题
    normalized_user_question = normalize_text(user_question)
    
    # 1. 优先精确匹配
    for category in possible_categories:
        if category in node_questions:
            for question in node_questions[category]:
                if question.strip() == user_question.strip():
                    return category
    
    # 2. 模糊匹配
    for category in possible_categories:
        if category in node_questions:
            for question in node_questions[category]:
                normalized_question = normalize_text(question)
                if normalized_question == normalized_user_question:
                    return category
    
    # 3. 如果无法匹配，根据层级推断（优先第一个类别）
    if possible_categories:
        return possible_categories[0]
    
    return None


def extract_level_from_filename(filename: str) -> Optional[str]:
    """
    从文件名中提取层级
    
    Args:
        filename: 文件名，如 "v4-state-m-0-1.json"
        
    Returns:
        Optional[str]: 层级（M/U/C），如果无法识别则返回 None
    """
    # 提取 m/u/c
    match = re.search(r'v4-state-([muc])-', filename)
    if match:
        level_char = match.group(1)
        return LEVEL_MAPPING.get(level_char)
    return None


def extract_recall_sample(item: dict) -> Optional[dict]:
    """
    从单个数据项中提取知识召回样本
    
    Args:
        item: result_data 中的单个数据项
        
    Returns:
        Optional[dict]: 提取的样本，如果无法提取则返回 None
    """
    messages = item.get('messages', [])
    
    # 找到知识召回流程：system, user, assistant(tool_calls), tool
    recall_messages = []
    found_tool_call = False
    user_question = None
    
    for msg in messages:
        if msg.get('role') == 'system':
            recall_messages.append(msg)
        elif msg.get('role') == 'user':
            recall_messages.append(msg)
            user_question = msg.get('content', '')
        elif msg.get('role') == 'assistant' and 'tool_calls' in msg:
            tool_calls = msg.get('tool_calls', [])
            # 检查是否是 recall_knowledge_vector_tool
            is_recall_tool = False
            for tool_call in tool_calls:
                func_info = tool_call.get('function', {})
                if func_info.get('name') == 'recall_knowledge_vector_tool':
                    is_recall_tool = True
                    break
            
            if is_recall_tool:
                recall_messages.append(msg)
                found_tool_call = True
        elif msg.get('role') == 'tool' and found_tool_call:
            recall_messages.append(msg)
            break  # 只取第一个tool响应
    
    # 检查是否找到完整的召回流程
    if len(recall_messages) < 4 or not user_question:
        return None
    
    # 提取 node_name 和 status
    target_node = item.get('node')
    status = None
    
    # 从 tool 消息中提取 node_name 和 status
    if not target_node:
        for msg in recall_messages:
            if msg.get('role') == 'tool':
                content = msg.get('content', '')
                if isinstance(content, str):
                    try:
                        tool_content = json.loads(content)
                        if isinstance(tool_content, dict):
                            target_node = tool_content.get('node_name')
                            status = tool_content.get('status')
                            break
                    except:
                        pass
    
    if not target_node:
        return None
    
    return {
        'messages': recall_messages,
        'node': target_node,
        'user_question': user_question,
        'status': status
    }


def process_result_data_files(
    result_data_dir: str,
    graph_data: Dict[str, Dict[str, List[str]]]
) -> Dict[str, Dict[str, List[dict]]]:
    """
    处理所有 result_data 文件，提取知识召回样本并按层级和 bloom 类别分类
    
    Args:
        result_data_dir: result_data 目录路径
        graph_data: 图谱数据映射
        
    Returns:
        Dict[str, Dict[str, List[dict]]]: {层级: {bloom类别: [样本]}}
    """
    # 初始化分类字典
    classified_samples = {
        'M': defaultdict(list),
        'U': defaultdict(list),
        'C': defaultdict(list)
    }
    
    # 统计信息
    stats = {
        'total_files': 0,
        'total_samples': 0,
        'matched_samples': 0,
        'unmatched_samples': 0,
        'by_level': defaultdict(lambda: {'total': 0, 'matched': 0, 'unmatched': 0})
    }
    
    # 遍历所有 v4-state-*.json 文件
    for filename in os.listdir(result_data_dir):
        if not filename.startswith('v4-state-') or not filename.endswith('.json'):
            continue
        
        level = extract_level_from_filename(filename)
        if not level:
            print(f"警告: 无法识别文件 {filename} 的层级，跳过")
            continue
        
        file_path = os.path.join(result_data_dir, filename)
        print(f"\n处理文件: {filename} (层级: {level})")
        
        try:
            data = load_json_file(file_path)
            stats['total_files'] += 1
            
            for item in data:
                sample = extract_recall_sample(item)
                if not sample:
                    continue
                
                stats['total_samples'] += 1
                stats['by_level'][level]['total'] += 1
                
                # 匹配 bloom 类别
                bloom_category = match_bloom_category(
                    sample['node'],
                    sample['user_question'],
                    level,
                    graph_data
                )
                
                if bloom_category:
                    sample['level'] = level
                    sample['level_zh'] = bloom_category
                    classified_samples[level][bloom_category].append(sample)
                    stats['matched_samples'] += 1
                    stats['by_level'][level]['matched'] += 1
                else:
                    stats['unmatched_samples'] += 1
                    stats['by_level'][level]['unmatched'] += 1
                    print(f"  警告: 无法匹配样本的 bloom 类别 - node: {sample['node']}, question: {sample['user_question'][:50]}...")
        
        except Exception as e:
            print(f"错误: 处理文件 {filename} 时出错: {str(e)}")
            continue
    
    # 打印统计信息
    print("\n" + "="*60)
    print("处理统计:")
    print(f"  总文件数: {stats['total_files']}")
    print(f"  总样本数: {stats['total_samples']}")
    print(f"  匹配成功: {stats['matched_samples']}")
    print(f"  匹配失败: {stats['unmatched_samples']}")
    print("\n按层级统计:")
    for level in ['M', 'U', 'C']:
        level_stats = stats['by_level'][level]
        print(f"  {level}层: 总数={level_stats['total']}, 匹配={level_stats['matched']}, 未匹配={level_stats['unmatched']}")
        for bloom in BLOOM_CATEGORIES[level]:
            count = len(classified_samples[level][bloom])
            print(f"    - {bloom}: {count} 个样本")
    
    return classified_samples


def deduplicate_and_sample(
    classified_samples: Dict[str, Dict[str, List[dict]]]
) -> Dict[str, Dict[str, List[dict]]]:
    """
    去重和随机抽取样本
    
    Args:
        classified_samples: 分类后的样本
        
    Returns:
        Dict[str, Dict[str, List[dict]]]: 去重和抽取后的样本
    """
    result = {
        'M': {},
        'U': {},
        'C': {}
    }
    
    for level in ['M', 'U', 'C']:
        for bloom_category in BLOOM_CATEGORIES[level]:
            samples = classified_samples[level][bloom_category]
            
            # 按 (node_name, level_zh) 去重
            unique_samples = {}
            for sample in samples:
                key = (sample['node'], sample.get('level_zh', bloom_category))
                if key not in unique_samples:
                    unique_samples[key] = sample
            
            unique_list = list(unique_samples.values())
            print(f"\n{level}层 - {bloom_category}:")
            print(f"  去重前: {len(samples)} 个样本")
            print(f"  去重后: {len(unique_list)} 个唯一样本")
            
            # 随机抽取
            if len(unique_list) >= SAMPLES_PER_BLOOM:
                sampled = random.sample(unique_list, SAMPLES_PER_BLOOM)
                print(f"  抽取: {SAMPLES_PER_BLOOM} 个样本")
            else:
                sampled = unique_list
                print(f"  样本不足 {SAMPLES_PER_BLOOM}，全部保留: {len(sampled)} 个")
            
            result[level][bloom_category] = sampled
    
    return result


def save_test_sets(
    sampled_samples: Dict[str, Dict[str, List[dict]]],
    output_dir: str
):
    """
    保存测试集文件
    
    Args:
        sampled_samples: 抽取后的样本
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for level in ['M', 'U', 'C']:
        # 合并该层级的所有 bloom 类别样本
        all_samples = []
        for bloom_category in BLOOM_CATEGORIES[level]:
            samples = sampled_samples[level][bloom_category]
            all_samples.extend(samples)
        
        # 打乱顺序
        random.shuffle(all_samples)
        
        # 保存
        output_path = os.path.join(output_dir, f'知识召回测试集_{level}层.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(all_samples, f, ensure_ascii=False, indent=2)
        
        print(f"\n已保存 {level}层测试集: {output_path}")
        print(f"  总样本数: {len(all_samples)}")
        for bloom_category in BLOOM_CATEGORIES[level]:
            count = len(sampled_samples[level][bloom_category])
            print(f"    - {bloom_category}: {count} 个样本")


def main():
    """主函数"""
    # 设置随机种子以确保可重复性
    random.seed(42)
    
    # 路径配置
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    graph_file_path = os.path.join(base_dir, 'data', '小学数学图谱_v3.json')
    result_data_dir = os.path.join(base_dir, 'result_data')
    output_dir = os.path.join(os.path.dirname(__file__), 'test')
    
    print("="*60)
    print("知识召回测试集提取（按层级和 bloom 类别分类）")
    print("="*60)
    
    # 1. 加载图谱数据
    graph_data = load_graph_data(graph_file_path)
    
    # 2. 处理所有 result_data 文件
    classified_samples = process_result_data_files(result_data_dir, graph_data)
    
    # 3. 去重和随机抽取
    sampled_samples = deduplicate_and_sample(classified_samples)
    
    # 4. 保存测试集
    save_test_sets(sampled_samples, output_dir)
    
    print("\n" + "="*60)
    print("完成！")
    print("="*60)


if __name__ == "__main__":
    main()

