# -*- coding: utf-8 -*-
"""
按知识点（node）筛选raw数据
策略：
1. 知识召回阶段：100%保留（~8,646条）
2. M/U/C三层中，每层node各一半，然后按轮数分层：
   - M层：100%node
   - U层：70%node
   - C层：50%node
   - 0-1类型：保留0-2中的50%node
   - 0-2类型：保留对应比例的node
   - 0-3类型：保留0-2中的50%node（可以与0-1重叠）
3. M/U/C-1类型，保留对应比例的node
"""
import json
import os
import random
from collections import defaultdict

def load_graph_data_to_qa_format(graph_file_path):
    """
    从图谱数据中提取QA数据，转换为扁平化格式
    返回格式: [{"node_name": "...", "level_zh": "...", "question": "...", "answer": "...", "status": ...}, ...]
    """
    with open(graph_file_path, 'r', encoding='utf-8') as file:
        graph_data = json.load(file)
    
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


def group_by_node_and_level(json_data):
    """
    按node和level分组数据
    返回: {node_name: {"记忆": [...], "理解": [...], "应用": [...], "分析": [...], "评价": [...], "创造": [...]}}
    """
    grouped = defaultdict(lambda: defaultdict(list))
    
    for item in json_data:
        node_name = item.get("node_name")
        level_zh = item.get("level_zh")
        if node_name and level_zh:
            grouped[node_name][level_zh].append(item)
    
    return grouped


def filter_recall_stage(json_data):
    """
    知识召回阶段：100%保留所有数据
    """
    return json_data


def filter_m_layer_by_node_half(grouped_data, selected_nodes=None):
    """
    M层：每个node各一半（记忆或理解）
    如果selected_nodes不为None，只从这些node中选择
    """
    if selected_nodes is None:
        # 获取所有有M层数据的node
        selected_nodes = set(grouped_data.keys())
    
    filtered = []
    nodes_list = sorted(selected_nodes)  # 排序保证可复现
    
    for i, node_name in enumerate(nodes_list):
        node_data = grouped_data.get(node_name, {})
        memory_items = node_data.get("记忆", [])
        understand_items = node_data.get("理解", [])
        
        # 每个node各一半：偶数索引选"记忆"，奇数索引选"理解"
        if i % 2 == 0:
            # 选"记忆"
            if memory_items:
                filtered.extend(memory_items)
            elif understand_items:
                # 如果没有记忆，选理解
                filtered.extend(understand_items)
        else:
            # 选"理解"
            if understand_items:
                filtered.extend(understand_items)
            elif memory_items:
                # 如果没有理解，选记忆
                filtered.extend(memory_items)
    
    return filtered


def filter_u_layer_by_node_half(grouped_data, selected_nodes=None):
    """
    U层：每个node各一半（应用或分析）
    """
    if selected_nodes is None:
        selected_nodes = set(grouped_data.keys())
    
    filtered = []
    nodes_list = sorted(selected_nodes)
    
    for i, node_name in enumerate(nodes_list):
        node_data = grouped_data.get(node_name, {})
        apply_items = node_data.get("应用", [])
        analyze_items = node_data.get("分析", [])
        
        # 每个node各一半：偶数索引选"应用"，奇数索引选"分析"
        if i % 2 == 0:
            if apply_items:
                filtered.extend(apply_items)
            elif analyze_items:
                filtered.extend(analyze_items)
        else:
            if analyze_items:
                filtered.extend(analyze_items)
            elif apply_items:
                filtered.extend(apply_items)
    
    return filtered


def filter_c_layer_by_node_half(grouped_data, selected_nodes=None):
    """
    C层：每个node各一半（评价或创造）
    """
    if selected_nodes is None:
        selected_nodes = set(grouped_data.keys())
    
    filtered = []
    nodes_list = sorted(selected_nodes)
    
    for i, node_name in enumerate(nodes_list):
        node_data = grouped_data.get(node_name, {})
        evaluate_items = node_data.get("评价", [])
        create_items = node_data.get("创造", [])
        
        # 每个node各一半：偶数索引选"评价"，奇数索引选"创造"
        if i % 2 == 0:
            if evaluate_items:
                filtered.extend(evaluate_items)
            elif create_items:
                filtered.extend(create_items)
        else:
            if create_items:
                filtered.extend(create_items)
            elif evaluate_items:
                filtered.extend(evaluate_items)
    
    return filtered


def get_nodes_with_layer(grouped_data, layers):
    """
    获取包含指定层级数据的node集合
    """
    nodes = set()
    for node_name, node_data in grouped_data.items():
        for layer in layers:
            if layer in node_data and node_data[layer]:
                nodes.add(node_name)
                break
    return nodes


def sample_nodes(nodes, ratio):
    """
    按比例采样node
    ratio: 0-1之间的浮点数，表示保留的比例
    """
    nodes_list = sorted(nodes)
    sample_count = int(len(nodes_list) * ratio)
    return set(nodes_list[:sample_count])


def main():
    # 加载图谱数据
    print("=" * 80)
    print("开始筛选raw数据（按node策略）")
    print("=" * 80)
    print("\n正在加载图谱数据...")
    json_data = load_graph_data_to_qa_format('data/小学数学图谱_v3.json')
    print(f"✓ 加载完成，共 {len(json_data):,} 条QA数据\n")
    
    # 按node和level分组
    print("正在按node和level分组...")
    grouped_data = group_by_node_and_level(json_data)
    all_nodes = set(grouped_data.keys())
    print(f"✓ 分组完成，共 {len(all_nodes):,} 个唯一知识点\n")
    
    # 创建输出目录
    output_dir = 'data/raw_data'
    os.makedirs(output_dir, exist_ok=True)
    
    # 固定随机种子，保证可复现
    random.seed(42)
    
    # 1. 知识召回阶段：100%保留
    print("=" * 80)
    print("1. 知识召回阶段：100%保留")
    print("=" * 80)
    recall_data = filter_recall_stage(json_data)
    recall_file = os.path.join(output_dir, '知识召回阶段_all_raw.json')
    with open(recall_file, 'w', encoding='utf-8') as f:
        json.dump(recall_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 输出路径: {recall_file}")
    print(f"  数据量: {len(recall_data):,} 条 (100%保留)\n")
    
    # 2. M/U/C层按node筛选
    # 获取各层的node集合
    m_nodes = get_nodes_with_layer(grouped_data, ["记忆", "理解"])
    u_nodes = get_nodes_with_layer(grouped_data, ["应用", "分析"])
    c_nodes = get_nodes_with_layer(grouped_data, ["评价", "创造"])
    
    print(f"M层node数量: {len(m_nodes):,} (100%)")
    print(f"U层node数量: {len(u_nodes):,} (原始)")
    print(f"C层node数量: {len(c_nodes):,} (原始)\n")
    
    # U层和C层按比例采样
    u_nodes_70 = sample_nodes(u_nodes, 0.7)  # 70%
    c_nodes_50 = sample_nodes(c_nodes, 0.5)   # 50%
    
    print(f"U层采样后node数量: {len(u_nodes_70):,} (70%)")
    print(f"C层采样后node数量: {len(c_nodes_50):,} (50%)\n")
    
    # 2.1 0-2类型：保留对应比例的node
    print("=" * 80)
    print("2.1 0-2类型：保留对应比例的node")
    print("=" * 80)
    
    # M层0-2：100%node，每个node各一半
    m_0_2_data = filter_m_layer_by_node_half(grouped_data, m_nodes)
    m_0_2_file = os.path.join(output_dir, 'v4-state-m-0-2_raw.json')
    with open(m_0_2_file, 'w', encoding='utf-8') as f:
        json.dump(m_0_2_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 输出路径: {m_0_2_file}")
    print(f"  数据量: {len(m_0_2_data):,} 条 (100%node，每个node各一半)")
    
    # U层0-2：70%node，每个node各一半
    u_0_2_data = filter_u_layer_by_node_half(grouped_data, u_nodes_70)
    u_0_2_file = os.path.join(output_dir, 'v4-state-u-0-2_raw.json')
    with open(u_0_2_file, 'w', encoding='utf-8') as f:
        json.dump(u_0_2_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 输出路径: {u_0_2_file}")
    print(f"  数据量: {len(u_0_2_data):,} 条 (70%node，每个node各一半)")
    
    # C层0-2：50%node，每个node各一半
    c_0_2_data = filter_c_layer_by_node_half(grouped_data, c_nodes_50)
    c_0_2_file = os.path.join(output_dir, 'v4-state-c-0-2_raw.json')
    with open(c_0_2_file, 'w', encoding='utf-8') as f:
        json.dump(c_0_2_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 输出路径: {c_0_2_file}")
    print(f"  数据量: {len(c_0_2_data):,} 条 (50%node，每个node各一半)\n")
    
    # 2.2 0-1类型：保留0-2中的50%node
    print("=" * 80)
    print("2.2 0-1类型：保留0-2中的50%node")
    print("=" * 80)
    
    # 从0-2的node中选50%
    m_0_2_nodes_list = sorted(m_nodes)
    m_0_1_nodes = set(m_0_2_nodes_list[:len(m_0_2_nodes_list)//2])
    
    u_0_2_nodes_list = sorted(u_nodes_70)
    u_0_1_nodes = set(u_0_2_nodes_list[:len(u_0_2_nodes_list)//2])
    
    c_0_2_nodes_list = sorted(c_nodes_50)
    c_0_1_nodes = set(c_0_2_nodes_list[:len(c_0_2_nodes_list)//2])
    
    # M层0-1：50%node，每个node各一半
    m_0_1_data = filter_m_layer_by_node_half(grouped_data, m_0_1_nodes)
    m_0_1_file = os.path.join(output_dir, 'v4-state-m-0-1_raw.json')
    with open(m_0_1_file, 'w', encoding='utf-8') as f:
        json.dump(m_0_1_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 输出路径: {m_0_1_file}")
    print(f"  数据量: {len(m_0_1_data):,} 条 (50%node，每个node各一半)")
    
    # U层0-1：35%node（70%的50%），每个node各一半
    u_0_1_data = filter_u_layer_by_node_half(grouped_data, u_0_1_nodes)
    u_0_1_file = os.path.join(output_dir, 'v4-state-u-0-1_raw.json')
    with open(u_0_1_file, 'w', encoding='utf-8') as f:
        json.dump(u_0_1_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 输出路径: {u_0_1_file}")
    print(f"  数据量: {len(u_0_1_data):,} 条 (35%node，70%的50%，每个node各一半)")
    
    # C层0-1：25%node（50%的50%），每个node各一半
    c_0_1_data = filter_c_layer_by_node_half(grouped_data, c_0_1_nodes)
    c_0_1_file = os.path.join(output_dir, 'v4-state-c-0-1_raw.json')
    with open(c_0_1_file, 'w', encoding='utf-8') as f:
        json.dump(c_0_1_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 输出路径: {c_0_1_file}")
    print(f"  数据量: {len(c_0_1_data):,} 条 (25%node，50%的50%，每个node各一半)\n")
    
    # 2.3 0-3类型：保留0-2中的50%node（可以与0-1重叠）
    print("=" * 80)
    print("2.3 0-3类型：保留0-2中的50%node（可以与0-1重叠）")
    print("=" * 80)
    
    # 从0-2的node中选50%（可以与0-1重叠，所以可以选后50%）
    m_0_3_nodes = set(m_0_2_nodes_list[len(m_0_2_nodes_list)//2:])
    u_0_3_nodes = set(u_0_2_nodes_list[len(u_0_2_nodes_list)//2:])
    c_0_3_nodes = set(c_0_2_nodes_list[len(c_0_2_nodes_list)//2:])
    
    # M层0-3：50%node，每个node各一半
    m_0_3_data = filter_m_layer_by_node_half(grouped_data, m_0_3_nodes)
    m_0_3_file = os.path.join(output_dir, 'v4-state-m-0-3_raw.json')
    with open(m_0_3_file, 'w', encoding='utf-8') as f:
        json.dump(m_0_3_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 输出路径: {m_0_3_file}")
    print(f"  数据量: {len(m_0_3_data):,} 条 (50%node，每个node各一半)")
    
    # U层0-3：35%node（70%的50%），每个node各一半
    u_0_3_data = filter_u_layer_by_node_half(grouped_data, u_0_3_nodes)
    u_0_3_file = os.path.join(output_dir, 'v4-state-u-0-3_raw.json')
    with open(u_0_3_file, 'w', encoding='utf-8') as f:
        json.dump(u_0_3_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 输出路径: {u_0_3_file}")
    print(f"  数据量: {len(u_0_3_data):,} 条 (35%node，70%的50%，每个node各一半)")
    
    # C层0-3：25%node（50%的50%），每个node各一半
    c_0_3_data = filter_c_layer_by_node_half(grouped_data, c_0_3_nodes)
    c_0_3_file = os.path.join(output_dir, 'v4-state-c-0-3_raw.json')
    with open(c_0_3_file, 'w', encoding='utf-8') as f:
        json.dump(c_0_3_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 输出路径: {c_0_3_file}")
    print(f"  数据量: {len(c_0_3_data):,} 条 (25%node，50%的50%，每个node各一半)\n")
    
    # 3. M/U/C-1类型：保留对应比例的node
    print("=" * 80)
    print("3. M/U/C-1类型：保留对应比例的node")
    print("=" * 80)
    
    # M层1：100%node，每个node各一半（与0-2相同）
    m_1_data = filter_m_layer_by_node_half(grouped_data, m_nodes)
    m_1_file = os.path.join(output_dir, 'v4-state-m-1_raw.json')
    with open(m_1_file, 'w', encoding='utf-8') as f:
        json.dump(m_1_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 输出路径: {m_1_file}")
    print(f"  数据量: {len(m_1_data):,} 条 (100%node，每个node各一半)")
    
    # U层1：70%node，每个node各一半（与0-2相同）
    u_1_data = filter_u_layer_by_node_half(grouped_data, u_nodes_70)
    u_1_file = os.path.join(output_dir, 'v4-state-u-1_raw.json')
    with open(u_1_file, 'w', encoding='utf-8') as f:
        json.dump(u_1_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 输出路径: {u_1_file}")
    print(f"  数据量: {len(u_1_data):,} 条 (70%node，每个node各一半)")
    
    # C层1：50%node，每个node各一半（与0-2相同）
    c_1_data = filter_c_layer_by_node_half(grouped_data, c_nodes_50)
    c_1_file = os.path.join(output_dir, 'v4-state-c-1_raw.json')
    with open(c_1_file, 'w', encoding='utf-8') as f:
        json.dump(c_1_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 输出路径: {c_1_file}")
    print(f"  数据量: {len(c_1_data):,} 条 (50%node，每个node各一半)\n")
    
    # 统计汇总
    print("=" * 80)
    print("数据量统计汇总")
    print("=" * 80)
    
    stats = {
        "知识召回阶段": len(recall_data),
        "v4-state-m-0-1": len(m_0_1_data),
        "v4-state-m-0-2": len(m_0_2_data),
        "v4-state-m-0-3": len(m_0_3_data),
        "v4-state-m-1": len(m_1_data),
        "v4-state-u-0-1": len(u_0_1_data),
        "v4-state-u-0-2": len(u_0_2_data),
        "v4-state-u-0-3": len(u_0_3_data),
        "v4-state-u-1": len(u_1_data),
        "v4-state-c-0-1": len(c_0_1_data),
        "v4-state-c-0-2": len(c_0_2_data),
        "v4-state-c-0-3": len(c_0_3_data),
        "v4-state-c-1": len(c_1_data),
    }
    
    print(f"\n{'流程名称':<25} {'输出路径':<50} {'数据量':>10}")
    print("-" * 80)
    
    file_mapping = {
        "知识召回阶段": recall_file,
        "v4-state-m-0-1": m_0_1_file,
        "v4-state-m-0-2": m_0_2_file,
        "v4-state-m-0-3": m_0_3_file,
        "v4-state-m-1": m_1_file,
        "v4-state-u-0-1": u_0_1_file,
        "v4-state-u-0-2": u_0_2_file,
        "v4-state-u-0-3": u_0_3_file,
        "v4-state-u-1": u_1_file,
        "v4-state-c-0-1": c_0_1_file,
        "v4-state-c-0-2": c_0_2_file,
        "v4-state-c-0-3": c_0_3_file,
        "v4-state-c-1": c_1_file,
    }
    
    for name in sorted(stats.keys()):
        count = stats[name]
        file_path = file_mapping[name]
        print(f"{name:<25} {file_path:<50} {count:>10,}")
    
    print("\n" + "=" * 80)
    print("按类型分组统计")
    print("=" * 80)
    
    # 知识召回
    print(f"\n知识召回阶段:")
    print(f"  - 总计: {stats['知识召回阶段']:,} 条")
    
    # M层
    print(f"\nM层相关（记忆+理解，100%node）:")
    print(f"  - m-0-1（50%node）: {stats['v4-state-m-0-1']:,} 条")
    print(f"  - m-0-2（100%node）: {stats['v4-state-m-0-2']:,} 条")
    print(f"  - m-0-3（50%node）: {stats['v4-state-m-0-3']:,} 条")
    print(f"  - m-1（100%node）: {stats['v4-state-m-1']:,} 条")
    m_total = stats['v4-state-m-0-1'] + stats['v4-state-m-0-2'] + stats['v4-state-m-0-3'] + stats['v4-state-m-1']
    print(f"  小计: {m_total:,} 条")
    
    # U层
    print(f"\nU层相关（应用+分析，70%node）:")
    print(f"  - u-0-1（35%node）: {stats['v4-state-u-0-1']:,} 条")
    print(f"  - u-0-2（70%node）: {stats['v4-state-u-0-2']:,} 条")
    print(f"  - u-0-3（35%node）: {stats['v4-state-u-0-3']:,} 条")
    print(f"  - u-1（70%node）: {stats['v4-state-u-1']:,} 条")
    u_total = stats['v4-state-u-0-1'] + stats['v4-state-u-0-2'] + stats['v4-state-u-0-3'] + stats['v4-state-u-1']
    print(f"  小计: {u_total:,} 条")
    
    # C层
    print(f"\nC层相关（评价+创造，50%node）:")
    print(f"  - c-0-1（25%node）: {stats['v4-state-c-0-1']:,} 条")
    print(f"  - c-0-2（50%node）: {stats['v4-state-c-0-2']:,} 条")
    print(f"  - c-0-3（25%node）: {stats['v4-state-c-0-3']:,} 条")
    print(f"  - c-1（50%node）: {stats['v4-state-c-1']:,} 条")
    c_total = stats['v4-state-c-0-1'] + stats['v4-state-c-0-2'] + stats['v4-state-c-0-3'] + stats['v4-state-c-1']
    print(f"  小计: {c_total:,} 条")
    
    # 总计
    total = stats['知识召回阶段'] + m_total + u_total + c_total
    print(f"\n总计: {total:,} 条（raw数据）")
    print(f"\n所有raw数据已保存到: {output_dir}/")
    
    # 计算预计生成的数据量（考虑多轮对话）
    print("\n" + "=" * 80)
    print("预计生成的数据量（考虑多轮对话）")
    print("=" * 80)
    
    # 知识召回阶段：单轮，1:1
    recall_generated = stats['知识召回阶段']
    
    # 0-1类型：约3轮对话（知识召回+老师讲解+学生学会），1:3
    m_0_1_generated = stats['v4-state-m-0-1'] * 3
    u_0_1_generated = stats['v4-state-u-0-1'] * 3
    c_0_1_generated = stats['v4-state-c-0-1'] * 3
    
    # 0-2类型：约5轮对话（知识召回+老师第一轮+学生回应+老师第二轮+学生学会），1:5
    m_0_2_generated = stats['v4-state-m-0-2'] * 5
    u_0_2_generated = stats['v4-state-u-0-2'] * 5
    c_0_2_generated = stats['v4-state-c-0-2'] * 5
    
    # 0-3类型：约7轮对话（知识召回+三轮苏格拉底式对话+学生学会），1:7
    m_0_3_generated = stats['v4-state-m-0-3'] * 7
    u_0_3_generated = stats['v4-state-u-0-3'] * 7
    c_0_3_generated = stats['v4-state-c-0-3'] * 7
    
    # 已掌握类型：单轮，1:1
    m_1_generated = stats['v4-state-m-1']
    u_1_generated = stats['v4-state-u-1']
    c_1_generated = stats['v4-state-c-1']
    
    print(f"\n知识召回阶段:")
    print(f"  - raw: {stats['知识召回阶段']:,} 条")
    print(f"  - 预计生成: {recall_generated:,} 条（单轮）")
    
    print(f"\nM层相关:")
    print(f"  - m-0-1: raw {stats['v4-state-m-0-1']:,} 条 -> 预计生成 {m_0_1_generated:,} 条（3轮）")
    print(f"  - m-0-2: raw {stats['v4-state-m-0-2']:,} 条 -> 预计生成 {m_0_2_generated:,} 条（5轮）")
    print(f"  - m-0-3: raw {stats['v4-state-m-0-3']:,} 条 -> 预计生成 {m_0_3_generated:,} 条（7轮）")
    print(f"  - m-1: raw {stats['v4-state-m-1']:,} 条 -> 预计生成 {m_1_generated:,} 条（单轮）")
    m_generated_total = m_0_1_generated + m_0_2_generated + m_0_3_generated + m_1_generated
    print(f"  小计: {m_generated_total:,} 条")
    
    print(f"\nU层相关（70%node）:")
    print(f"  - u-0-1: raw {stats['v4-state-u-0-1']:,} 条 -> 预计生成 {u_0_1_generated:,} 条（3轮）")
    print(f"  - u-0-2: raw {stats['v4-state-u-0-2']:,} 条 -> 预计生成 {u_0_2_generated:,} 条（5轮）")
    print(f"  - u-0-3: raw {stats['v4-state-u-0-3']:,} 条 -> 预计生成 {u_0_3_generated:,} 条（7轮）")
    print(f"  - u-1: raw {stats['v4-state-u-1']:,} 条 -> 预计生成 {u_1_generated:,} 条（单轮）")
    u_generated_total = u_0_1_generated + u_0_2_generated + u_0_3_generated + u_1_generated
    print(f"  小计: {u_generated_total:,} 条")
    
    print(f"\nC层相关（50%node）:")
    print(f"  - c-0-1: raw {stats['v4-state-c-0-1']:,} 条 -> 预计生成 {c_0_1_generated:,} 条（3轮）")
    print(f"  - c-0-2: raw {stats['v4-state-c-0-2']:,} 条 -> 预计生成 {c_0_2_generated:,} 条（5轮）")
    print(f"  - c-0-3: raw {stats['v4-state-c-0-3']:,} 条 -> 预计生成 {c_0_3_generated:,} 条（7轮）")
    print(f"  - c-1: raw {stats['v4-state-c-1']:,} 条 -> 预计生成 {c_1_generated:,} 条（单轮）")
    c_generated_total = c_0_1_generated + c_0_2_generated + c_0_3_generated + c_1_generated
    print(f"  小计: {c_generated_total:,} 条")
    
    total_generated = recall_generated + m_generated_total + u_generated_total + c_generated_total
    print(f"\n预计生成总计: {total_generated:,} 条（多轮对话）")
    
    # 如果拆分成单轮，预计数据量
    print("\n" + "=" * 80)
    print("如果拆分成单轮对话，预计数据量")
    print("=" * 80)
    
    single_turn_total = (
        recall_generated +
        m_0_1_generated + m_0_2_generated + m_0_3_generated + m_1_generated +
        u_0_1_generated + u_0_2_generated + u_0_3_generated + u_1_generated +
        c_0_1_generated + c_0_2_generated + c_0_3_generated + c_1_generated
    )
    
    print(f"预计单轮对话总计: {single_turn_total:,} 条")
    print(f"\n说明：")
    print(f"  - 知识召回阶段：1条raw -> 1条单轮")
    print(f"  - 0-1类型：1条raw -> 约3条单轮（知识召回+老师讲解+学生学会）")
    print(f"  - 0-2类型：1条raw -> 约5条单轮（知识召回+两轮讲解+学生学会）")
    print(f"  - 0-3类型：1条raw -> 约7条单轮（知识召回+三轮苏格拉底式对话+学生学会）")
    print(f"  - 已掌握类型：1条raw -> 1条单轮")
    print(f"\n注意：")
    print(f"  - M层：100%node")
    print(f"  - U层：70%node")
    print(f"  - C层：50%node")


if __name__ == "__main__":
    main()

