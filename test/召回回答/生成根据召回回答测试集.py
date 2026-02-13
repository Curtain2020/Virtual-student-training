
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

# 层级中文名称（粗粒度，用于标注）
LEVEL_ZH_MAPPING = {
    'M': '记忆',
    'U': '应用',
    'C': '评价'
}

# 层级期望行为
EXPECTED_BEHAVIOR = {
    'M': '可以解释概念/性质，不要给出具体解题步骤',
    'U': '可以给出做题步骤分析，不要强行做评价或创造性的延伸',
    'C': '可以辨别、评价、核查方法与举一反三和假设证明'
}

# 每个层级每个状态组合需要的样本数（总数），会在内部按子层级均分
# 2 个 status * 100 = 200 个样本/层
SAMPLES_PER_STATUS = 200

# 层级状态组合定义（每层仅保留两种状态）
LEVEL_STATUS_COMBINATIONS = {
    'M': [
        (0, 0, 0),
        (1, 0, 0),
    ],
    'U': [
        (1, 1, 0),
        (1, 0, 0),
    ],
    'C': [
        (1, 1, 1),
        (1, 1, 0),
    ],
}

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


def extract_student_response_sample(item: dict, raw_level_map=None) -> Optional[dict]:
    """
    从单个数据项中提取知识召回后的学生回答样本
    
    Args:
        item: result_data 中的单个数据项
        
    Returns:
        Optional[dict]: 提取的样本，如果无法提取则返回 None
    """
    messages = item.get('messages', [])
    
    # 找到知识召回流程：system, user, assistant(tool_call), tool, assistant(学生回答)
    recall_messages = []
    found_tool_call = False
    found_tool_response = False
    user_question = None
    target_node = None
    status = None
    student_response = None
    
    for i, msg in enumerate(messages):
        role = msg.get('role')
        
        if role == 'system':
            recall_messages.append(msg)
        elif role == 'user' and not found_tool_call:
            recall_messages.append(msg)
            user_question = msg.get('content', '')
        elif role == 'assistant' and 'tool_calls' in msg and not found_tool_call:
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
        elif role == 'tool' and found_tool_call and not found_tool_response:
            if msg.get('name') == 'recall_knowledge_vector_tool':
                recall_messages.append(msg)
                found_tool_response = True
                
                # 从 tool 消息中提取 node_name 和 status
                content = msg.get('content', '')
                if isinstance(content, str):
                    try:
                        tool_content = json.loads(content)
                        if isinstance(tool_content, dict):
                            target_node = tool_content.get('node_name')
                            status = tool_content.get('status')
                    except:
                        pass
        elif role == 'assistant' and found_tool_response and not student_response:
            # 检查是否是学生回答（没有 tool_calls）
            if not msg.get('tool_calls'):
                content = msg.get('content', '')
                if content and content.strip():
                    recall_messages.append(msg)
                    student_response = content
                    break  # 找到学生回答后停止
    
    # 检查是否找到完整的流程
    if not (found_tool_call and found_tool_response and student_response and user_question):
        return None
    
    # 验证 status 是否有效
    if not status or not isinstance(status, list) or len(status) != 3:
        return None
    
    status_tuple = tuple(status)
    
    # 先判断是否在允许的状态集合内
    if status_tuple not in LEVEL_STATUS_COMBINATIONS['M'] \
       and status_tuple not in LEVEL_STATUS_COMBINATIONS['U'] \
       and status_tuple not in LEVEL_STATUS_COMBINATIONS['C']:
        return None
    
    # 如果没有 target_node，尝试从 item 中获取
    if not target_node:
        target_node = item.get('node')
    
    if not target_node:
        return None
    
    raw_level_map = raw_level_map or {}

    # 细粒度子层级（记忆/理解、应用/分析、评价/创造），来源于 raw_data
    node_sub_levels = raw_level_map.get(target_node, {'M': set(), 'U': set(), 'C': set()})

    return {
        'messages': recall_messages,
        'node': target_node,
        'status': status,
        'level': None,  # 后续按 status 分发到各层
        'level_zh': '',  # 不再输出子层级
        'expected_behavior': EXPECTED_BEHAVIOR.get('', ''),
        'user_question': user_question,
        'student_response': student_response,
    }


def process_result_data_files(result_data_dir: str, raw_level_map: dict) -> Dict[str, Dict[Tuple, List[dict]]]:
    """
    处理所有 result_data 文件，提取知识召回后的学生回答样本并按层级和状态分类
    
    Args:
        result_data_dir: result_data 目录路径
        
    Returns:
        Dict[str, Dict[Tuple, List[dict]]]: {层级: {状态组合: [样本]}}
    """
    # 初始化分类字典：{层级: {状态组合: [样本]}}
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
        'by_level_status': defaultdict(int)
    }
    
    # 遍历所有 v4-state-*.json 文件
    for filename in os.listdir(result_data_dir):
        if not filename.startswith('v4-state-') or not filename.endswith('.json'):
            continue
        
        file_path = os.path.join(result_data_dir, filename)
        print(f"\n处理文件: {filename}")
        
        try:
            data = load_json_file(file_path)
            stats['total_files'] += 1
            
            for item in data:
                stats['total_samples'] += 1
                sample = extract_student_response_sample(item, raw_level_map=raw_level_map)
                if not sample:
                    continue
                
                status_tuple = tuple(sample['status'])
                m, u, c = status_tuple
                
                # 根据简化规则：每层仅保留两种状态，不交叉复用
                if status_tuple in LEVEL_STATUS_COMBINATIONS['M']:
                    classified_samples['M'][status_tuple].append(sample)
                    stats['by_level_status'][('M', status_tuple)] += 1
                if status_tuple in LEVEL_STATUS_COMBINATIONS['U']:
                    classified_samples['U'][status_tuple].append(sample)
                    stats['by_level_status'][('U', status_tuple)] += 1
                if status_tuple in LEVEL_STATUS_COMBINATIONS['C']:
                    classified_samples['C'][status_tuple].append(sample)
                    stats['by_level_status'][('C', status_tuple)] += 1
                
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
    print("\n按层级和状态统计:")
    for level in ['M', 'U', 'C']:
        print(f"  {level}层:")
        for status_tuple in LEVEL_STATUS_COMBINATIONS[level]:
            count = len(classified_samples[level][status_tuple])
            print(f"    {status_tuple}: {count} 个样本")
    
    return classified_samples


def deduplicate_and_sample(
    classified_samples: Dict[str, Dict[Tuple, List[dict]]],
    raw_level_map: dict
) -> Dict[str, List[dict]]:
    """
    去重和随机抽取样本（按子层级对半抽样）
    
    规则：
    - 每个层级仅使用 LEVEL_STATUS_COMBINATIONS 中定义的两个 status
    - 每个 (level, status) 抽取最多 SAMPLES_PER_STATUS 个样本
    - 在一个 (level, status) 内，再按细粒度子层级（记忆/理解、应用/分析、评价/创造）对半分配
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

    # 每个 (level, status) 的子层级目标配额
    TARGETS = {
        'M': {(0, 0, 0): (100, 100), (1, 0, 0): (100, 100)},  # 记忆/理解
        'U': {(1, 0, 0):  (100, 100), (1, 1, 0):  (100, 100)},  # 应用/分析
        'C': {(1, 1, 0):  (100, 100), (1, 1, 1):  (100, 100)},  # 评价/创造
    }

    for level in ['M', 'U', 'C']:
        level_samples = []
        for status_tuple in LEVEL_STATUS_COMBINATIONS[level]:
            samples = classified_samples[level].get(status_tuple, [])
            if not samples:
                continue

            # 按 node 去重
            uniq = {}
            for s in samples:
                key = (s.get('node'), s.get('level'))
                if key not in uniq:
                    uniq[key] = s
            samples = list(uniq.values())

            # 子层级分桶
            bucket_a, bucket_b, others = [], [], []
            tag_a, tag_b = SUB_LEVEL_TAGS[level]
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

            # 每个 (level, status) 的目标总数及子配额
            target_a, target_b = TARGETS[level][status_tuple]
            total_target = min(target_a + target_b, len(samples))
            # 若总体不足，按比例收缩子配额
            if len(samples) < target_a + target_b:
                ratio = len(samples) / (target_a + target_b)
                target_a = max(0, int(target_a * ratio))
                target_b = max(0, int(target_b * ratio))
                # 可能有余数，后续用 others 填

            def sample_bucket(bucket, k):
                if len(bucket) <= k:
                    return bucket
                return random.sample(bucket, k)

            pick_a = [dict(s, level_zh=tag_a) for s in sample_bucket(bucket_a, target_a)]
            pick_b = [dict(s, level_zh=tag_b) for s in sample_bucket(bucket_b, target_b)]

            remain = total_target - len(pick_a) - len(pick_b)
            pick_other = []
            if remain > 0:
                # 先补足欠缺的子标签，再均衡分配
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

                # 若仍有剩余（比例缩放场景），交替填充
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
                f"\n{level}层 status={status_tuple}: 目标 {total_target} 个 -> "
                f"{tag_a} {len(pick_a)} / {tag_b} {len(pick_b)} / 其它 {len(pick_other)} "
                f"(候选 {len(samples)})"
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

        # 补全输出中的 level / level_zh / expected_behavior
        for s in samples:
            s['level'] = level
            # 保留子层级标签（记忆/理解、应用/分析、评价/创造）不被覆盖
            if 'level_zh' not in s or not s['level_zh']:
                s['level_zh'] = LEVEL_ZH_MAPPING.get(level, '')
            s['expected_behavior'] = EXPECTED_BEHAVIOR.get(level, '')

        # 按 status、level_zh 排序，便于查看分布
        def sort_key(item):
            st = tuple(item.get('status', [])) if isinstance(item.get('status'), list) else item.get('status')
            return (st, item.get('level_zh', ''))
        samples = sorted(samples, key=sort_key)

        # 保存
        output_path = os.path.join(output_dir, f'根据召回回答测试集_{level}层.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
        
        print(f"\n已保存 {level}层测试集: {output_path}")
        print(f"  总样本数: {len(samples)}")

        # 统计 status 和 level_zh 分布
        from collections import Counter

        status_counter = Counter()
        level_zh_counter = Counter()

        for s in samples:
            status_tuple = tuple(s.get('status', [])) if isinstance(s.get('status'), list) else s.get('status')
            status_counter[status_tuple] += 1
            level_zh_counter[s.get('level_zh', '')] += 1

        print("  status 分布：")
        for k, v in sorted(status_counter.items(), key=lambda x: str(x[0])):
            print(f"    {k}: {v}")

        print("  level_zh 分布：")
        for k, v in level_zh_counter.items():
            print(f"    {k}: {v}")


def main():
    """主函数"""
    # 设置随机种子以确保可重复性
    random.seed(42)
    
    # 路径配置
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    result_data_dir = os.path.join(base_dir, 'result_data')
    output_dir = os.path.join(os.path.dirname(__file__), 'test')
    raw_data_dir = os.path.join(base_dir, 'data', 'raw_data')
    
    print("="*60)
    print("根据召回回答测试集提取")
    print("="*60)
    
    # 0. 读取 raw_data，构建细粒度子层级映射
    raw_level_map = load_raw_level_map(raw_data_dir)
    print(f"已加载 raw_data 细粒度层级：{len(raw_level_map)} 个知识点")
    
    # 1. 处理所有 result_data 文件
    classified_samples = process_result_data_files(result_data_dir, raw_level_map=raw_level_map)
    
    # 2. 去重和随机抽取
    sampled_samples = deduplicate_and_sample(classified_samples, raw_level_map=raw_level_map)
    
    # 3. 保存测试集
    save_test_sets(sampled_samples, output_dir)
    
    print("\n" + "="*60)
    print("完成！")
    print("="*60)


if __name__ == "__main__":
    main()

