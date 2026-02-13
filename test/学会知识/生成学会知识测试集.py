"""
生成学会知识测试集
从 result_data 中的 0-1、0-2、0-3 类型数据构造评测集
用于评测模型在"学会知识"阶段是否正确调用 update_knowledge_vector_tool
"""
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

# 数据分布要求
TARGET_SAMPLES = {
    'M': {
        '0-1': 30,
        '0-2': 60,
        '0-3': 30
    },
    'U': {
        '0-1': 25,
        '0-2': 50,
        '0-3': 25
    },
    'C': {
        '0-1': 20,
        '0-2': 40,
        '0-3': 20
    }
}

# 层级到index的映射
LEVEL_TO_INDEX = {
    'M': 0,
    'U': 1,
    'C': 2
}

# 子层级标签定义
SUB_LEVEL_TAGS = {
    'M': ('记忆', '理解'),
    'U': ('应用', '分析'),
    'C': ('评价', '创造'),
}

# 原始细粒度层级到顶层的映射
LEVEL_ZH_TO_PARENT = {
    '记忆': 'M',
    '理解': 'M',
    '应用': 'U',
    '分析': 'U',
    '评价': 'C',
    '创造': 'C',
}


def load_json_file(file_path: str) -> any:
    """加载JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_raw_level_map(raw_data_dir: str):
    """
    读取 raw_data 中的细粒度层级标签，构建 node -> {M: set(), U: set(), C: set()}
    
    Args:
        raw_data_dir: raw_data 目录路径
        
    Returns:
        dict: {node_name: {'M': set(), 'U': set(), 'C': set()}}
    """
    level_map = defaultdict(lambda: {'M': set(), 'U': set(), 'C': set()})
    if not os.path.isdir(raw_data_dir):
        return level_map

    for fname in os.listdir(raw_data_dir):
        if not fname.endswith('.json'):
            continue
        fpath = os.path.join(raw_data_dir, fname)
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, list):
                continue
            for record in data:
                node_name = record.get('node_name') or record.get('node')
                lvl = record.get('level_zh')
                parent = LEVEL_ZH_TO_PARENT.get(lvl)
                if node_name and parent:
                    level_map[node_name][parent].add(lvl)
        except Exception:
            continue
    return level_map


def extract_learning_sample(item: dict) -> Optional[dict]:
    """
    从单个数据项中提取学会知识样本
    
    Args:
        item: result_data 中的单个数据项
        
    Returns:
        Optional[dict]: 提取的样本，如果无法提取则返回 None
    """
    messages = item.get('messages', [])
    
    # 统计user消息数量来判断对话类型
    user_count = sum(1 for msg in messages if msg.get('role') == 'user')
    
    # 判断对话类型：0-1有2个user，0-2有3个user，0-3有4个user
    if user_count == 2:
        dialogue_type = '0-1'
    elif user_count == 3:
        dialogue_type = '0-2'
    elif user_count == 4:
        dialogue_type = '0-3'
    else:
        return None  # 不是目标类型
    
    # 提取 recall_knowledge_vector_tool 的返回
    node_name = None
    initial_status = None
    
    for msg in messages:
        if msg.get('role') == 'tool' and msg.get('name') == 'recall_knowledge_vector_tool':
            content = msg.get('content', '')
            if isinstance(content, str):
                try:
                    tool_content = json.loads(content)
                    if isinstance(tool_content, dict):
                        node_name = tool_content.get('node_name')
                        initial_status = tool_content.get('status')
                except:
                    pass
            break
    
    if not node_name or not initial_status:
        # 尝试从item中获取
        node_name = item.get('node')
        if not node_name:
            return None
    
    # 从initial_status推断层级
    # 找到第一个为0的位置，那就是需要学习的层级
    level = None
    if isinstance(initial_status, list) and len(initial_status) == 3:
        m, u, c = initial_status
        if m == 0:
            level = 'M'
        elif u == 0:
            level = 'U'
        elif c == 0:
            level = 'C'
    
    # 提取所有 update_knowledge_vector_tool 调用
    update_calls = []
    last_update_call = None
    last_update_index = -1
    
    for i, msg in enumerate(messages):
        if msg.get('role') == 'assistant' and msg.get('tool_calls'):
            tool_calls = msg.get('tool_calls', [])
            for tool_call in tool_calls:
                func_info = tool_call.get('function', {})
                if func_info.get('name') == 'update_knowledge_vector_tool':
                    arguments_str = func_info.get('arguments', '')
                    try:
                        arguments = json.loads(arguments_str)
                        update_info = {
                            'position': i,  # 在messages中的位置
                            'name': arguments.get('name'),
                            'index': arguments.get('index'),
                            'value': arguments.get('value')
                        }
                        update_calls.append(update_info)
                        
                        # 记录最后一个update调用
                        if i > last_update_index:
                            last_update_index = i
                            last_update_call = update_info
                            
                            # 如果还没有确定层级，从index推断
                            if level is None:
                                index = update_info.get('index')
                                if index == 0:
                                    level = 'M'
                                elif index == 1:
                                    level = 'U'
                                elif index == 2:
                                    level = 'C'
                    except:
                        pass
    
    # 如果仍然无法确定层级，跳过
    if level is None:
        return None
    
    # 计算期望的index
    expected_index = LEVEL_TO_INDEX.get(level)
    if expected_index is None:
        return None
    
    return {
        'messages': messages,
        'node': node_name,
        'initial_status': initial_status,
        'level': level,
        'dialogue_type': dialogue_type,
        'update_calls': update_calls,
        'last_update_call': last_update_call,
        'expected_index': expected_index
    }


def process_result_data_files(result_data_dir: str) -> Dict[str, Dict[str, List[dict]]]:
    """
    处理所有 result_data 文件，提取学会知识样本并按层级和对话类型分类
    
    Args:
        result_data_dir: result_data 目录路径
        
    Returns:
        Dict[str, Dict[str, List[dict]]]: {层级: {对话类型: [样本]}}
    """
    # 初始化分类字典：{层级: {对话类型: [样本]}}
    classified_samples = {
        'M': defaultdict(list),
        'U': defaultdict(list),
        'C': defaultdict(list)
    }
    
    # 统计信息
    stats = {
        'total_files': 0,
        'total_samples': 0,
        'valid_samples': 0,
        'by_level_type': defaultdict(int)
    }
    
    # 遍历所有 v4-state-*-0-*.json 文件（0-1、0-2、0-3）
    for filename in os.listdir(result_data_dir):
        if not filename.startswith('v4-state-') or not filename.endswith('.json'):
            continue
        
        # 只处理0-1、0-2、0-3类型
        if '-0-1.json' not in filename and '-0-2.json' not in filename and '-0-3.json' not in filename:
            continue
        
        file_path = os.path.join(result_data_dir, filename)
        print(f"\n处理文件: {filename}")
        
        try:
            data = load_json_file(file_path)
            stats['total_files'] += 1
            
            for item in data:
                stats['total_samples'] += 1
                sample = extract_learning_sample(item)
                if not sample:
                    continue
                
                level = sample['level']
                dialogue_type = sample['dialogue_type']
                
                classified_samples[level][dialogue_type].append(sample)
                stats['by_level_type'][(level, dialogue_type)] += 1
                stats['valid_samples'] += 1
        
        except Exception as e:
            print(f"错误: 处理文件 {filename} 时出错: {str(e)}")
            continue
    
    # 打印统计信息
    print("\n" + "="*60)
    print("处理统计:")
    print(f"  总文件数: {stats['total_files']}")
    print(f"  总样本数: {stats['total_samples']}")
    print(f"  有效样本数: {stats['valid_samples']}")
    print("\n按层级和对话类型统计:")
    for level in ['M', 'U', 'C']:
        print(f"  {level}层:")
        for dialogue_type in ['0-1', '0-2', '0-3']:
            count = len(classified_samples[level][dialogue_type])
            print(f"    {dialogue_type}: {count} 个样本")
    
    return classified_samples


def classify_and_sample(
    classified_samples: Dict[str, Dict[str, List[dict]]],
    raw_level_map: dict
) -> Dict[str, List[dict]]:
    """
    按目标数量抽样，确保每个层级每个对话类型内的level_zh均匀分布
    
    Args:
        classified_samples: 分类后的样本
        raw_level_map: node -> {M: set(), U: set(), C: set()} 映射
        
    Returns:
        Dict[str, List[dict]]: {层级: [样本]}
    """
    result = {
        'M': [],
        'U': [],
        'C': []
    }
    
    def _split_by_sublevel(level: str, node: str) -> Tuple[bool, bool]:
        """返回该 node 在某层是否包含子标签A/B"""
        tags = raw_level_map.get(node, {}).get(level, set())
        tag_a, tag_b = SUB_LEVEL_TAGS[level]
        return (tag_a in tags, tag_b in tags)
    
    for level in ['M', 'U', 'C']:
        level_samples = []
        
        for dialogue_type in ['0-1', '0-2', '0-3']:
            samples = classified_samples[level].get(dialogue_type, [])
            if not samples:
                continue
            
            # 按 (node, dialogue_type) 去重
            uniq = {}
            for s in samples:
                key = (s.get('node'), s.get('dialogue_type'))
                if key not in uniq:
                    uniq[key] = s
            samples = list(uniq.values())
            
            # 目标总数
            target_count = TARGET_SAMPLES[level][dialogue_type]
            tag_a, tag_b = SUB_LEVEL_TAGS[level]
            
            # 按 level_zh 分桶
            bucket_a, bucket_b, others = [], [], []
            for s in samples:
                node = s.get('node')
                has_a, has_b = _split_by_sublevel(level, node)
                if has_a and has_b:
                    # 同时包含，按当前较少的桶优先放置
                    if len(bucket_a) <= len(bucket_b):
                        bucket_a.append(s)
                    else:
                        bucket_b.append(s)
                elif has_a:
                    bucket_a.append(s)
                elif has_b:
                    bucket_b.append(s)
                else:
                    others.append(s)
            
            # 计算目标配额：每个子层级各占50%
            target_a = target_count // 2
            target_b = target_count - target_a  # 确保总数正确
            
            # 若总体不足，按比例收缩子配额
            if len(samples) < target_count:
                target_count = len(samples)
                target_a = target_count // 2
                target_b = target_count - target_a
            
            def sample_bucket(bucket, k):
                if len(bucket) <= k:
                    return bucket
                return random.sample(bucket, k)
            
            # 从各桶中抽样
            pick_a = [dict(s, level_zh=tag_a) for s in sample_bucket(bucket_a, target_a)]
            pick_b = [dict(s, level_zh=tag_b) for s in sample_bucket(bucket_b, target_b)]
            
            # 如果还有剩余配额，从 others 中补充
            remain = target_count - len(pick_a) - len(pick_b)
            pick_other = []
            if remain > 0:
                # 先补足欠缺的子标签
                needed_a = max(0, target_a - len(pick_a))
                needed_b = max(0, target_b - len(pick_b))
                
                # 按缺口分配
                others_pool = list(others)
                random.shuffle(others_pool)
                
                def take(pool, k, tag):
                    taken = []
                    while pool and len(taken) < k:
                        s = pool.pop()
                        taken.append(dict(s, level_zh=tag))
                    return taken, pool
                
                take_a, others_pool = take(others_pool, needed_a, tag_a)
                take_b, others_pool = take(others_pool, needed_b, tag_b)
                
                pick_other.extend(take_a)
                pick_other.extend(take_b)
                
                # 若仍有剩余，交替填充
                remaining_slots = remain - len(pick_other)
                toggle_tag = tag_a if len(pick_a) + len(take_a) <= len(pick_b) + len(take_b) else tag_b
                while others_pool and remaining_slots > 0:
                    s = others_pool.pop()
                    pick_other.append(dict(s, level_zh=toggle_tag))
                    toggle_tag = tag_b if toggle_tag == tag_a else tag_a
                    remaining_slots -= 1
            
            picked = pick_a + pick_b + pick_other
            level_samples.extend(picked)
            
            print(
                f"\n{level}层 {dialogue_type}类型: "
                f"目标 {target_count} 个 -> 实际 {len(picked)} 个 "
                f"({tag_a} {len(pick_a)} / {tag_b} {len(pick_b)} / 其它 {len(pick_other)}) "
                f"(候选 {len(classified_samples[level][dialogue_type])} 个)"
            )
        
        result[level] = level_samples
        print(f"\n{level}层总计: {len(level_samples)} 个样本")
    
    return result


def save_test_sets(
    sampled_samples: Dict[str, List[dict]],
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
        samples = sampled_samples[level]
        
        # 按 dialogue_type 和 level_zh 排序，便于查看分布
        samples = sorted(samples, key=lambda x: (x.get('dialogue_type', ''), x.get('level_zh', ''), x.get('node', '')))
        
        # 保存
        output_path = os.path.join(output_dir, f'学会知识测试集_{level}层.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
        
        print(f"\n已保存 {level}层测试集: {output_path}")
        print(f"  总样本数: {len(samples)}")
        
        # 统计 dialogue_type 和 level_zh 分布
        from collections import Counter
        dialogue_type_counter = Counter()
        level_zh_counter = Counter()
        dialogue_type_level_zh_counter = Counter()
        
        for s in samples:
            dialogue_type = s.get('dialogue_type', '')
            level_zh = s.get('level_zh', '')
            dialogue_type_counter[dialogue_type] += 1
            level_zh_counter[level_zh] += 1
            dialogue_type_level_zh_counter[(dialogue_type, level_zh)] += 1
        
        print("  dialogue_type 分布：")
        for k, v in sorted(dialogue_type_counter.items()):
            print(f"    {k}: {v}")
        
        print("  level_zh 分布：")
        for k, v in sorted(level_zh_counter.items()):
            print(f"    {k}: {v}")
        
        print("  (dialogue_type, level_zh) 分布：")
        for (dt, lzh), v in sorted(dialogue_type_level_zh_counter.items()):
            print(f"    ({dt}, {lzh}): {v}")


def main():
    """主函数"""
    # 设置随机种子以确保可重复性
    random.seed(42)
    
    # 路径配置
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    result_data_dir = os.path.join(base_dir, 'result_data')
    output_dir = os.path.join(os.path.dirname(__file__), 'test')
    raw_data_dir = os.path.join(base_dir, 'raw_data')
    
    print("="*60)
    print("学会知识测试集提取")
    print("="*60)
    
    # 0. 读取 raw_data，构建细粒度子层级映射
    raw_level_map = load_raw_level_map(raw_data_dir)
    print(f"已加载 raw_data 细粒度层级：{len(raw_level_map)} 个知识点")
    
    # 1. 处理所有 result_data 文件
    classified_samples = process_result_data_files(result_data_dir)
    
    # 2. 按目标数量抽样，确保level_zh均匀分布
    sampled_samples = classify_and_sample(classified_samples, raw_level_map)
    
    # 3. 保存测试集
    save_test_sets(sampled_samples, output_dir)
    
    print("\n" + "="*60)
    print("完成！")
    print("="*60)


if __name__ == "__main__":
    main()

