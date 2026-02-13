"""
学会知识评测结果分析脚本
整合所有评测结果，计算准确率并生成Excel报告
# 分析单个文件
python 学会知识结果分析.py --input ./学会知识_judge/M/qwen/xxx_judged.json --output result.xlsx

# 分析整个目录（包括子目录）
python 学会知识结果分析.py --input ./学会知识_judge_本地 --output result_本地.xlsx
python 学会知识结果分析.py --input ./学会知识_judge2 --output result2.xlsx
"""
import json
import os
import pandas as pd
from tqdm import tqdm
import argparse
from collections import defaultdict


def process_json_file(filepath):
    """
    处理单个JSON文件，返回该文件的汇总结果和明细结果
    
    Args:
        filepath: JSON文件路径
    
    Returns:
        (file_result, detail_results): 文件汇总结果和明细结果列表
    """
    file_result = None
    detail_results = []
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        filename = os.path.basename(filepath)
        
        # 提取summary和results
        if isinstance(data, dict) and 'results' in data:
            summary = data.get('summary', {})
            results = data.get('results', [])
        else:
            # 兼容旧格式（直接是results列表）
            summary = {}
            results = data if isinstance(data, list) else []
        
        # 从summary或文件名中提取信息
        level = summary.get('level', 'Unknown')

        # 从model_path和peft_path提取模型信息
        model_path = summary.get('model_path', '')
        peft_path = summary.get('peft_path', '')

        if peft_path and model_path:
            # 如果有PEFT路径和基础模型路径
            # 从model_path提取基础模型名，从peft_path提取PEFT参数
            model_base = os.path.basename(model_path.rstrip('/'))
            peft_parts = peft_path.rstrip('/').split('/')
            peft_info = peft_parts[-1] if peft_parts else ''
            model = f"{model_base}_{peft_info}" if peft_info else model_base
        elif model_path:
            # 如果只有基础模型路径
            model = os.path.basename(model_path.rstrip('/'))
        elif peft_path:
            # 如果只有PEFT路径，尝试从中提取
            peft_parts = peft_path.rstrip('/').split('/')
            if len(peft_parts) >= 3:
                model_base = peft_parts[-3]  # Qwen3-4B
                peft_info = peft_parts[-1]   # rank_8_ep_1_lr_1e-4
                model = f"{model_base}_{peft_info}"
            else:
                model = peft_parts[-1] if peft_parts else 'Unknown'
        else:
            # 从文件名中提取（备用方案）
            if 'Qwen' in filename:
                # 从文件名提取Qwen模型信息
                import re
                qwen_match = re.search(r'Qwen[^_]*', filename)
                if qwen_match:
                    model = qwen_match.group()
                    # 如果文件名包含更多信息，继续提取
                    if '_rank_' in filename or '_ep_' in filename or '_lr_' in filename:
                        model_parts = []
                        model_parts.append(model)
                        if '_rank_' in filename:
                            rank_match = re.search(r'_rank_(\d+)', filename)
                            if rank_match:
                                model_parts.append(f"rank_{rank_match.group(1)}")
                        if '_ep_' in filename:
                            ep_match = re.search(r'_ep_(\d+)', filename)
                            if ep_match:
                                model_parts.append(f"ep_{ep_match.group(1)}")
                        if '_lr_' in filename:
                            lr_match = re.search(r'_lr_([^.]+)', filename)
                            if lr_match:
                                model_parts.append(f"lr_{lr_match.group(1)}")
                        model = '_'.join(model_parts)
                else:
                    model = 'Unknown'
            else:
                model = 'Unknown'

        provider = summary.get('provider', 'local')  # 本地模型默认为'local'
        total_count = summary.get('total_count', len(results))
        correct_count = summary.get('correct_count', 0)
        accuracy = summary.get('accuracy', 0.0)
        
        # 如果没有summary，从results中计算
        if total_count == 0 and len(results) > 0:
            total_count = len(results)
            correct_count = sum(1 for r in results if r.get('is_correct', False))
            accuracy = correct_count / total_count if total_count > 0 else 0.0
        
        # 文件汇总结果
        file_result = {
            "filename": filename,
            "level": level,
            "model": model,
            "provider": provider,
            # 层级_模型：例如 'C_qwen3_4b'
            "层级_模型": f"{level}_{model}" if level and model else f"{level}_{model}",
            "total_count": total_count,
            "correct_count": correct_count,
            "accuracy": accuracy
        }
        
        # 明细结果
        for i, result_item in enumerate(results, 1):
            original_item = result_item.get('original_item', result_item)
            is_correct = result_item.get('is_correct', False)
            judge_reason = result_item.get('judge_reason', '')
            dialogue_type = original_item.get('dialogue_type', '')
            round_judgments = result_item.get('round_judgments', [])
            round_responses = result_item.get('round_responses', [])
            
            # 提取问题
            question = original_item.get('user_question', '')
            if not question:
                messages = original_item.get('messages', [])
                for msg in messages:
                    if msg.get('role') == 'user':
                        question = msg.get('content', '')
                        break
            
            # 如果有round_judgments，为每一轮创建明细
            if round_judgments:
                for round_judgment in round_judgments:
                    round_num = round_judgment.get('round', 1)
                    round_is_correct = round_judgment.get('is_correct', False)
                    round_reason = round_judgment.get('reason', '')
                    round_response = round_judgment.get('generated_response', '')
                    round_tool_call = round_judgment.get('tool_call_info')
                    
                    detail_results.append({
                        "filename": filename,
                        "level": level,
                        "model": model,
                        "provider": provider,
                        "dialogue_type": dialogue_type,
                        "round": round_num,
                        "question": question,
                        "node": original_item.get('node', ''),
                        "expected_index": original_item.get('expected_index', ''),
                        "tool_call_info": json.dumps(round_tool_call, ensure_ascii=False) if round_tool_call else '',
                        "generated_response": round_response[:200] + "..." if len(round_response) > 200 else round_response,
                        "round_is_correct": "是" if round_is_correct else "否",
                        "round_reason": round_reason[:200] + "..." if len(round_reason) > 200 else round_reason,
                        "overall_is_correct": "是" if is_correct else "否",
                        "overall_reason": judge_reason[:200] + "..." if len(judge_reason) > 200 else judge_reason
                    })
            else:
                # 兼容旧格式（没有round_judgments）
                generated_response = result_item.get('generated_response', '')
                tool_call_info = result_item.get('tool_call_info')
                
                detail_results.append({
                    "filename": filename,
                    "level": level,
                    "model": model,
                    "provider": provider,
                    "dialogue_type": dialogue_type,
                    "round": 1,
                    "question": question,
                    "node": original_item.get('node', ''),
                    "expected_index": original_item.get('expected_index', ''),
                    "tool_call_info": json.dumps(tool_call_info, ensure_ascii=False) if tool_call_info else '',
                    "generated_response": generated_response[:200] + "..." if len(generated_response) > 200 else generated_response,
                    "round_is_correct": "是" if is_correct else "否",
                    "round_reason": judge_reason[:200] + "..." if len(judge_reason) > 200 else judge_reason,
                    "overall_is_correct": "是" if is_correct else "否",
                    "overall_reason": judge_reason[:200] + "..." if len(judge_reason) > 200 else judge_reason
                })
        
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
        file_result, file_details = process_json_file(filepath)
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
    if not results:
        print("没有找到有效的结果数据")
        return
    
    # 准备DataFrame
    df_summary = pd.DataFrame(results)
    df_detail = pd.DataFrame(details)
    
    # 按层级汇总
    level_summary = []
    if 'level' in df_summary.columns:
        for level in ['M', 'U', 'C']:
            level_data = df_summary[df_summary['level'] == level]
            if len(level_data) > 0:
                total_count = level_data['total_count'].sum()
                correct_count = level_data['correct_count'].sum()
                accuracy = correct_count / total_count if total_count > 0 else 0.0
                level_summary.append({
                    "level": level,
                    "total_files": len(level_data),
                    "total_count": total_count,
                    "correct_count": correct_count,
                    "accuracy": accuracy
                })
    
    df_level_summary = pd.DataFrame(level_summary)
    
    # 按模型汇总
    model_summary = []
    if 'model' in df_summary.columns and 'provider' in df_summary.columns:
        model_groups = df_summary.groupby(['provider', 'model'])
        for (provider, model), group_data in model_groups:
            total_count = group_data['total_count'].sum()
            correct_count = group_data['correct_count'].sum()
            accuracy = correct_count / total_count if total_count > 0 else 0.0
            model_summary.append({
                "provider": provider,
                "model": model,
                "total_files": len(group_data),
                "total_count": total_count,
                "correct_count": correct_count,
                "accuracy": accuracy
            })
    
    df_model_summary = pd.DataFrame(model_summary)
    
    # 按层级和模型汇总
    level_model_summary = []
    if 'level' in df_summary.columns and 'model' in df_summary.columns and 'provider' in df_summary.columns:
        level_model_groups = df_summary.groupby(['level', 'provider', 'model'])
        for (level, provider, model), group_data in level_model_groups:
            total_count = group_data['total_count'].sum()
            correct_count = group_data['correct_count'].sum()
            accuracy = correct_count / total_count if total_count > 0 else 0.0
            level_model_summary.append({
                "level": level,
                "provider": provider,
                "model": model,
                "total_count": total_count,
                "correct_count": correct_count,
                "accuracy": accuracy
            })
    
    df_level_model_summary = pd.DataFrame(level_model_summary)
    
    # 按对话类型汇总（基于每轮判断结果 round_is_correct）
    dialogue_type_summary = []
    if 'dialogue_type' in df_detail.columns:
        dialogue_type_groups = df_detail.groupby('dialogue_type')
        for dialogue_type, group_data in dialogue_type_groups:
            total_count = len(group_data)
            # 使用 round_is_correct 列统计每轮是否正确
            correct_count = sum(1 for r in group_data['round_is_correct'] if r == "是")
            accuracy = correct_count / total_count if total_count > 0 else 0.0
            dialogue_type_summary.append({
                "dialogue_type": dialogue_type,
                "total_count": total_count,
                "correct_count": correct_count,
                "accuracy": accuracy
            })
    
    df_dialogue_type_summary = pd.DataFrame(dialogue_type_summary)
    
    # 按层级和对话类型汇总（基于每轮判断结果 round_is_correct）
    level_dialogue_type_summary = []
    if 'level' in df_detail.columns and 'dialogue_type' in df_detail.columns:
        level_dialogue_type_groups = df_detail.groupby(['level', 'dialogue_type'])
        for (level, dialogue_type), group_data in level_dialogue_type_groups:
            total_count = len(group_data)
            # 使用 round_is_correct 列统计每轮是否正确
            correct_count = sum(1 for r in group_data['round_is_correct'] if r == "是")
            accuracy = correct_count / total_count if total_count > 0 else 0.0
            level_dialogue_type_summary.append({
                "level": level,
                "dialogue_type": dialogue_type,
                "total_count": total_count,
                "correct_count": correct_count,
                "accuracy": accuracy
            })
    
    df_level_dialogue_type_summary = pd.DataFrame(level_dialogue_type_summary)
    
    # 全局汇总
    total_count = df_summary['total_count'].sum()
    correct_count = df_summary['correct_count'].sum()
    global_accuracy = correct_count / total_count if total_count > 0 else 0.0
    
    global_summary = pd.DataFrame({
        "Metric": ["总体准确率"],
        "Total Count": [total_count],
        "Correct Count": [correct_count],
        "Accuracy": [global_accuracy]
    })
    
    # 写入Excel
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        # 全局汇总
        global_summary.to_excel(writer, sheet_name="Global Summary", index=False)
        
        # 按层级汇总
        if not df_level_summary.empty:
            df_level_summary.to_excel(writer, sheet_name="Level Summary", index=False)
        
        # 按模型汇总
        if not df_model_summary.empty:
            df_model_summary.to_excel(writer, sheet_name="Model Summary", index=False)
        
        # 按层级和模型汇总
        if not df_level_model_summary.empty:
            df_level_model_summary.to_excel(writer, sheet_name="Level-Model Summary", index=False)
        
        # 按对话类型汇总
        if not df_dialogue_type_summary.empty:
            df_dialogue_type_summary.to_excel(writer, sheet_name="Dialogue Type Summary", index=False)
        
        # 按层级和对话类型汇总
        if not df_level_dialogue_type_summary.empty:
            df_level_dialogue_type_summary.to_excel(writer, sheet_name="Level-Dialogue Type Summary", index=False)
        
        # 文件汇总
        df_summary.to_excel(writer, sheet_name="File Summaries", index=False)
        
        # 明细结果
        if not df_detail.empty:
            df_detail.to_excel(writer, sheet_name="Detail Results", index=False)
    
    print(f"\n结果已保存到: {output_file}")
    print(f"\n全局统计:")
    print(f"  总样本数: {total_count}")
    print(f"  正确数: {correct_count}")
    print(f"  准确率: {global_accuracy:.2%}")
    
    if not df_level_summary.empty:
        print(f"\n按层级统计:")
        for _, row in df_level_summary.iterrows():
            print(f"  {row['level']}层: {row['correct_count']}/{row['total_count']} = {row['accuracy']:.2%}")
    
    if not df_model_summary.empty:
        print(f"\n按模型统计（Top 10）:")
        df_model_sorted = df_model_summary.sort_values('accuracy', ascending=False).head(10)
        for _, row in df_model_sorted.iterrows():
            print(f"  {row['provider']}/{row['model']}: {row['correct_count']}/{row['total_count']} = {row['accuracy']:.2%}")
    
    if not df_dialogue_type_summary.empty:
        print(f"\n按对话类型统计:")
        for _, row in df_dialogue_type_summary.iterrows():
            print(f"  {row['dialogue_type']}: {row['correct_count']}/{row['total_count']} = {row['accuracy']:.2%}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='学会知识结果分析')
    parser.add_argument('--input', type=str, default='./学会知识_judge',
                        help='评测结果JSON文件路径或目录（支持单个文件或目录），默认读取学会知识_judge')
    parser.add_argument('--output', type=str, default='学会知识结果分析.xlsx',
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
    
    if not summary_results:
        print("没有找到有效的结果数据")
        return
    
    # 保存结果到Excel
    save_to_excel(summary_results, detail_results, args.output)
    
    print("\n分析完成！")


if __name__ == "__main__":
    main()

