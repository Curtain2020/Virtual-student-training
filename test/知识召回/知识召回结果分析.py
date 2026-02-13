"""
知识召回评测结果分析脚本
计算准确率指标（hit@1, hit@3, hit@5）并生成Excel报告
# 分析单个文件
python 知识召回结果分析.py --input ./知识召回_result/qwen/xxx.json --output result.xlsx

# 分析整个目录（包括子目录）
python 知识召回结果分析.py --input ./知识召回_result2 --output result2.xlsx
python 知识召回结果分析.py --input ./知识召回_result_本地 --output recall_results_本地.xlsx
"""
from neo4j import GraphDatabase
import jellyfish
import json
import os
import pandas as pd
from tqdm import tqdm

# Neo4j连接配置
uri = "bolt://localhost:7687"
driver = GraphDatabase.driver(uri, auth=("neo4j", "51265903089"))


def get_all_knowledge_points(tx):
    """获取所有知识节点"""
    result = tx.run("""
    MATCH (n:KnowledgePoint_Cuizhanhao)
    RETURN n
    """)
    return [record["n"] for record in result]


def find_top_similar_nodes(all_nodes, target_name, top_n=5):
    """
    找到最相似的top_n个节点
    
    Args:
        all_nodes: 所有知识节点列表
        target_name: 目标节点名称
        top_n: 返回前N个相似节点
    
    Returns:
        [(node_name, score, node), ...] 按相似度降序排列
    """
    if not target_name:
        return []
    
    # 去重
    unique_nodes = {}
    for node in all_nodes:
        node_name = node.get("node_name") or node.get("name", "")
        if node_name and node_name not in unique_nodes:
            unique_nodes[node_name] = node
    
    # 计算相似度
    scored_nodes = []
    for node_name, node in unique_nodes.items():
        score = jellyfish.jaro_winkler_similarity(target_name, node_name)
        scored_nodes.append((node_name, score, node))
    
    # 按相似度降序排序
    scored_nodes.sort(key=lambda x: x[1], reverse=True)
    
    # 返回top_n个节点
    return scored_nodes[:top_n]


def process_json_file(filepath, all_nodes):
    """
    处理单个JSON文件，返回该文件的汇总结果和明细结果
    
    Args:
        filepath: JSON文件路径
        all_nodes: 所有知识节点列表
    
    Returns:
        (file_result, detail_results): 文件汇总结果和明细结果列表
    """
    file_result = None
    detail_results = []
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        filename = os.path.basename(filepath)
        hit_1_count = 0
        hit_3_count = 0
        hit_5_count = 0
        exact_match_count = 0  # 精确匹配计数
        total_items = 0
        
        # 从数据和文件名中提取层级和模型信息
        level = "Unknown"
        if isinstance(data, list) and len(data) > 0:
            level = data[0].get("level", "Unknown")

        # 从文件名中解析模型名称，例如: 知识召回测试集_C层_qwen3_4b.json -> qwen3_4b
        name_no_ext = os.path.splitext(filename)[0]
        parts = name_no_ext.split("_")
        model = "Unknown"
        if len(parts) >= 3:
            model = "_".join(parts[2:])
        level_model = f"{level}_{model}" if level and model else f"{level}_{model}"

        for item in data:
            recall_node = item.get("recall_node")
            target_node = item.get("node")
            messages = item.get("messages", [])
            is_match = item.get("is_match", False)  # 精确匹配结果
            
            # 提取问题
            question = ""
            for msg in messages:
                if msg.get("role") == "user":
                    question = msg.get("content", "")
                    break
            
            total_items += 1
            
            # 统计精确匹配
            if is_match:
                exact_match_count += 1
            
            # 查找相似节点
            top_nodes = find_top_similar_nodes(all_nodes, recall_node, 5) if recall_node else []
            top_1_names = [n[0] for n in top_nodes[:1]] if top_nodes else []
            top_3_names = [n[0] for n in top_nodes[:3]] if top_nodes else []
            top_5_names = [n[0] for n in top_nodes[:5]] if top_nodes else []
            top_1_scores = [n[1] for n in top_nodes[:1]] if top_nodes else []
            top_3_scores = [n[1] for n in top_nodes[:3]] if top_nodes else []
            top_5_scores = [n[1] for n in top_nodes[:5]] if top_nodes else []
            
            # 检查目标节点是否在top 1/3/5中
            hit_1 = target_node in top_1_names if target_node else False
            hit_3 = target_node in top_3_names if target_node else False
            hit_5 = target_node in top_5_names if target_node else False
            
            if hit_1:
                hit_1_count += 1
            if hit_3:
                hit_3_count += 1
            if hit_5:
                hit_5_count += 1
            
            # 记录明细数据
            detail_results.append({
                "filename": filename,
                "question": question,
                "recall_node": recall_node or "",
                "target_node": target_node or "",
                "exact_match": "是" if is_match else "否",  # 添加精确匹配结果
                "top_1_nodes": ", ".join(top_1_names),
                "top_1_scores": ", ".join([f"{s:.4f}" for s in top_1_scores]),
                "top_3_nodes": ", ".join(top_3_names),
                "top_3_scores": ", ".join([f"{s:.4f}" for s in top_3_scores]),
                "top_5_nodes": ", ".join(top_5_names),
                "top_5_scores": ", ".join([f"{s:.4f}" for s in top_5_scores]),
                "hit@1": "是" if hit_1 else "否",
                "hit@3": "是" if hit_3 else "否",
                "hit@5": "是" if hit_5 else "否"
            })
        
        # 计算文件汇总统计
        file_result = {
            "filename": filename,
            "level": level,
            "model": model,
            # 层级_模型：例如 'C_qwen3_4b'
            "层级_模型": level_model,
            "total_items": total_items,
            "exact_match": exact_match_count,  # 精确匹配数
            "exact_match_accuracy": exact_match_count / total_items if total_items > 0 else 0.0,  # 精确匹配准确率
            "hit@1": hit_1_count,
            "hit@3": hit_3_count,
            "hit@5": hit_5_count,
            "accuracy@1": hit_1_count / total_items if total_items > 0 else 0.0,
            "accuracy@3": hit_3_count / total_items if total_items > 0 else 0.0,
            "accuracy@5": hit_5_count / total_items if total_items > 0 else 0.0
        }
        
    except Exception as e:
        print(f"处理文件 {filepath} 时出错: {str(e)}")
        return None, []
    
    return file_result, detail_results


def process_json_files(input_path):
    """
    处理JSON文件或目录，返回每个文件的汇总结果和明细结果
    
    Args:
        input_path: JSON文件路径或目录路径
    
    Returns:
        (file_results, detail_results): 文件汇总结果和明细结果
    """
    file_results = []
    detail_results = []
    
    with driver.session() as session:
        # 预加载所有知识节点以提高性能
        print("正在加载知识节点...")
        all_nodes = session.execute_read(get_all_knowledge_points)
        print(f"已加载 {len(all_nodes)} 个知识节点")
        
        # 判断是文件还是目录
        if os.path.isfile(input_path):
            # 单个文件
            json_files = [input_path]
        elif os.path.isdir(input_path):
            # 目录，遍历所有JSON文件（包括子目录）
            json_files = []
            for root, dirs, files in os.walk(input_path):
                for file in files:
                    if file.endswith('.json') and file != "评测结果汇总.json":  # 排除汇总文件
                        json_files.append(os.path.join(root, file))
        else:
            print(f"错误: {input_path} 不是有效的文件或目录")
            return [], []
        
        print(f"找到 {len(json_files)} 个JSON文件")
        
        # 遍历所有JSON文件
        for filepath in tqdm(json_files, desc="处理文件"):
            file_result, file_details = process_json_file(filepath, all_nodes)
            if file_result:
                file_results.append(file_result)
                detail_results.extend(file_details)
    
    return file_results, detail_results


def save_to_excel(results, details, output_file):
    """
    将汇总结果和明细保存为Excel文件
    
    Args:
        results: 文件汇总结果列表
        details: 明细结果列表
        output_file: 输出Excel文件路径
    """
    # 准备DataFrame
    df_summary = pd.DataFrame(results)
    df_detail = pd.DataFrame(details)
    
    # 计算全局汇总统计
    if not df_summary.empty and df_summary['total_items'].sum() > 0:
        total_items = df_summary['total_items'].sum()
        global_summary = pd.DataFrame({
            "Metric": ["精确匹配", "@1", "@3", "@5"],
            "Total Hits": [
                df_summary['exact_match'].sum() if 'exact_match' in df_summary.columns else 0,
                df_summary['hit@1'].sum(),
                df_summary['hit@3'].sum(),
                df_summary['hit@5'].sum()
            ],
            "Total Items": [total_items, total_items, total_items, total_items],
            "Global Accuracy": [
                df_summary['exact_match'].sum() / total_items if 'exact_match' in df_summary.columns else 0.0,
                df_summary['hit@1'].sum() / total_items,
                df_summary['hit@3'].sum() / total_items,
                df_summary['hit@5'].sum() / total_items
            ]
        })
    else:
        global_summary = pd.DataFrame({
            "Metric": ["精确匹配", "@1", "@3", "@5"],
            "Total Hits": [0, 0, 0, 0],
            "Total Items": [0, 0, 0, 0],
            "Global Accuracy": [0.0, 0.0, 0.0, 0.0]
        })
    
    # 写入Excel（参考学会知识结果分析的结构）
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        # 全局汇总优先，方便查看总体表现
        global_summary.to_excel(writer, sheet_name="Global Summary", index=False)

        # 每个文件的汇总结果
        if not df_summary.empty:
            df_summary.to_excel(writer, sheet_name="File Summaries", index=False)

        # 明细结果
        if not df_detail.empty:
            df_detail.to_excel(writer, sheet_name="Detail Results", index=False)
    
    print(f"\n结果已保存到: {output_file}")
    print(f"\n全局准确率:")
    if len(global_summary) >= 4:
        print(f"  精确匹配: {global_summary.iloc[0]['Global Accuracy']:.4f}")
        print(f"  Hit@1: {global_summary.iloc[1]['Global Accuracy']:.4f}")
        print(f"  Hit@3: {global_summary.iloc[2]['Global Accuracy']:.4f}")
        print(f"  Hit@5: {global_summary.iloc[3]['Global Accuracy']:.4f}")
    else:
        print(f"  Hit@1: {global_summary.iloc[0]['Global Accuracy']:.4f}")
        print(f"  Hit@3: {global_summary.iloc[1]['Global Accuracy']:.4f}")
        print(f"  Hit@5: {global_summary.iloc[2]['Global Accuracy']:.4f}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='知识召回结果分析')
    parser.add_argument('--input', type=str, default='./知识召回_result',
                        help='评测结果JSON文件路径或目录（支持单个文件或目录）')
    parser.add_argument('--output', type=str, default='recall_results_v4.xlsx',
                        help='输出Excel文件路径')
    
    args = parser.parse_args()
    
    # 处理JSON文件并获取结果
    if os.path.isfile(args.input):
        print(f"开始分析文件: {args.input}")
    elif os.path.isdir(args.input):
        print(f"开始分析目录: {args.input}")
    else:
        print(f"错误: {args.input} 不是有效的文件或目录")
        return
    
    summary_results, detail_results = process_json_files(args.input)
    
    # 保存结果到Excel
    save_to_excel(summary_results, detail_results, args.output)
    
    # 关闭Neo4j驱动
    driver.close()
    print("\n分析完成！")


if __name__ == "__main__":
    main()

