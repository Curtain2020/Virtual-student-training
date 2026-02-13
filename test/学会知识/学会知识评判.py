"""
python 学会知识评判.py --results ./学会知识_result/M/qwen/学会知识测试集_M层_qwen2_5_72b_instruct.json
python 学会知识评判.py \
  --results ./学会知识_result_本地 \
  --output-dir ./学会知识_judge_本地

  python 学会知识评判.py \
  --results ./学会知识_result2 \
  --output-dir ./学会知识_judge2
学会知识评判脚本
使用规则判断模型生成的update_knowledge_vector_tool调用是否正确（不再使用模型判断）
"""
import json
import time
import os
import argparse
from typing import Optional, Dict, Any, List
from datetime import datetime

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

# 配置参数
OPENAI_API_KEY = "sk-Rg8ebCFC8Hs7rw7V8a2e93B4002c44328336C8144667378c"
OPENAI_BASE_URL = "https://xiaoai.plus/v1"

DEFAULT_MODEL_JUDGE = "gpt-4.1"  # GPT-4.1 用于判断
REQUEST_DELAY_SECONDS = 0.5

# 层级到index的映射
LEVEL_TO_INDEX = {
    'M': 0,
    'U': 1,
    'C': 2
}


class LearningJudge:
    """学会知识评判器"""
    
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        """
        初始化评判器
        
        Args:
            api_key: API密钥
            base_url: OpenAI的base_url
        """
        if not HAS_OPENAI:
            raise ImportError("需要安装openai: pip install openai")
        
        # 注意：虽然保留了OpenAI客户端初始化，但实际判断已改为基于规则，不再使用模型
        self.api_key = api_key or OPENAI_API_KEY
        self.base_url = base_url or OPENAI_BASE_URL
        # self.judge_client = OpenAI(api_key=self.api_key, base_url=self.base_url)  # 不再使用
        # self.judge_model = DEFAULT_MODEL_JUDGE  # 不再使用
        
        self.judgment_results = None
    
    def _derive_output_path(self, results_path: str, output_path: Optional[str], output_dir: Optional[str], base_input_dir: Optional[str]) -> str:
        """
        根据输入路径/输出目录生成输出文件路径
        """
        if output_path:
            return output_path

        base_dir = output_dir
        if base_dir is None:
            # 默认替换根目录名，学会知识_result -> 学会知识_judge
            parent = os.path.dirname(results_path)
            if "学会知识_result" in parent:
                base_dir = parent.replace("学会知识_result", "学会知识_judge")
            else:
                base_dir = parent

        filename = os.path.splitext(os.path.basename(results_path))[0] + "_judged.json"

        # 若有 base_input_dir，按相对路径保留层级
        if base_input_dir:
            rel_dir = os.path.relpath(os.path.dirname(results_path), base_input_dir)
            base_dir = os.path.join(base_dir, rel_dir)

        os.makedirs(base_dir, exist_ok=True)
        return os.path.join(base_dir, filename)

    def judge_results_file(self, results_path: str, output_path: Optional[str] = None, output_dir: Optional[str] = None, base_input_dir: Optional[str] = None):
        """
        评判结果文件中的回答
        
        Args:
            results_path: 包含生成回答的结果文件路径
            output_path: 输出结果路径，如果为None则自动生成
            output_dir: 输出目录（目录模式用），若提供则输出到该目录下保持层级结构
            base_input_dir: 输入目录根路径，用于保持相对层级
        """
        # 加载结果文件
        with open(results_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 提取summary和results
        if isinstance(data, dict) and 'results' in data:
            summary = data.get('summary', {})
            results = data.get('results', [])
            level = summary.get('level', 'M')
        else:
            # 兼容旧格式（直接是results列表）
            summary = {}
            results = data if isinstance(data, list) else []
            level = 'M'
        
        # 初始化评判结果
        self.judgment_results = []
        
        # 如果没有指定输出路径，自动生成
        output_path = self._derive_output_path(
            results_path=results_path,
            output_path=output_path,
            output_dir=output_dir,
            base_input_dir=base_input_dir
        )
        
        # 统计信息
        total_count = 0
        correct_count = 0
        
        # 评判每个样本
        for i, result_item in enumerate(results, 1):
            print(f"\n评判样本 {i}/{len(results)}...")
            try:
                # 获取原始数据
                original_item = result_item.get('original_item', result_item)
                round_responses = result_item.get('round_responses', [])
                
                # 如果没有round_responses，尝试兼容旧格式
                if not round_responses:
                    generated_response = result_item.get('generated_response', '')
                    tool_call_info = result_item.get('tool_call_info')
                    if generated_response or tool_call_info:
                        round_responses = [{
                            'round': 1,
                            'generated_response': generated_response,
                            'tool_call_info': tool_call_info
                        }]
                
                # 提取必要信息
                node = original_item.get('node', '')
                item_level = original_item.get('level', level)
                dialogue_type = original_item.get('dialogue_type', '0-1')
                expected_index = original_item.get('expected_index', LEVEL_TO_INDEX.get(item_level, 0))
                
                # 确定总轮数
                if dialogue_type == '0-1':
                    num_rounds = 1
                elif dialogue_type == '0-2':
                    num_rounds = 2
                elif dialogue_type == '0-3':
                    num_rounds = 3
                else:
                    num_rounds = 1
                
                # 逐轮评判
                round_judgments = []
                all_correct = True
                
                # 记录哪些轮次调用了工具
                rounds_with_tool_call = []
                
                for round_num in range(1, num_rounds + 1):
                    # 找到对应轮次的结果
                    round_result = None
                    for rr in round_responses:
                        if rr.get('round') == round_num:
                            round_result = rr
                            break
                    
                    if not round_result:
                        # 如果找不到对应轮次的结果，判定为错误
                        round_judgments.append({
                            'round': round_num,
                            'is_correct': False,
                            'reason': f'缺少第{round_num}轮的回答'
                        })
                        all_correct = False
                        continue
                    
                    generated_response = round_result.get('generated_response', '')
                    tool_call_info = round_result.get('tool_call_info')
                    
                    # 重要：只使用round_responses中的tool_call_info（模型实际输出）
                    # 不从评测集的messages中提取（那是评测集的答案，不是模型的输出）
                    # 如果tool_call_info为null，说明模型没有调用工具，应该判错
                    
                    is_last_round = (round_num == num_rounds)
                    
                    # 记录调用了工具的轮次
                    if tool_call_info:
                        rounds_with_tool_call.append(round_num)
                    
                    # 使用规则判断这一轮是否正确
                    judge_result = self._judge_tool_call(
                        node=node,
                        level=item_level,
                        dialogue_type=dialogue_type,
                        expected_index=expected_index,
                        tool_call_info=tool_call_info,
                        generated_response=generated_response,
                        round_num=round_num,
                        is_last_round=is_last_round
                    )
                    
                    round_is_correct = judge_result.get('is_correct', False)
                    judge_reason = judge_result.get('reason', '')
                    
                    round_judgments.append({
                        'round': round_num,
                        'is_correct': round_is_correct,
                        'reason': judge_reason,
                        'generated_response': generated_response,
                        'tool_call_info': tool_call_info
                    })
                    
                    if not round_is_correct:
                        all_correct = False
                    
                    print(f"  第{round_num}轮: {'✓ 正确' if round_is_correct else '✗ 错误'}")
                    if not round_is_correct:
                        print(f"    理由: {judge_reason[:100]}...")
                
                # 全局检查：有且只有最后一轮调用了工具
                if len(rounds_with_tool_call) == 0:
                    all_correct = False
                    global_reason = "错误：没有任何轮次调用了update_knowledge_vector_tool"
                    print(f"  全局检查: ✗ {global_reason}")
                elif len(rounds_with_tool_call) > 1:
                    all_correct = False
                    global_reason = f"错误：有{len(rounds_with_tool_call)}轮调用了工具（第{', '.join(map(str, rounds_with_tool_call))}轮），应该只有最后一轮调用"
                    print(f"  全局检查: ✗ {global_reason}")
                elif rounds_with_tool_call[0] != num_rounds:
                    all_correct = False
                    global_reason = f"错误：工具调用在第{rounds_with_tool_call[0]}轮，应该在最后一轮（第{num_rounds}轮）"
                    print(f"  全局检查: ✗ {global_reason}")
                else:
                    # 只有最后一轮调用了工具，且前面的检查都通过
                    if all_correct:
                        print(f"  全局检查: ✓ 有且只有最后一轮调用了工具，且参数正确")
                
                # 只有所有轮次都正确且全局检查通过才算正确
                is_correct = all_correct
                
                if is_correct:
                    correct_count += 1
                
                total_count += 1
                
                # 记录评判结果
                judgment_item = result_item.copy()
                judgment_item['is_correct'] = is_correct
                judgment_item['round_judgments'] = round_judgments
                judgment_item['judge_reason'] = f"共{num_rounds}轮，{'全部正确' if is_correct else '存在错误'}"
                judgment_item['judge_time'] = datetime.now().isoformat()
                
                self.judgment_results.append(judgment_item)
                
                print(f"  总体判断: {'✓ 正确' if is_correct else '✗ 错误'}")
                
                time.sleep(REQUEST_DELAY_SECONDS)
                
            except Exception as e:
                print(f"评判样本 {i} 时出错: {str(e)}")
                import traceback
                traceback.print_exc()
                judgment_item = result_item.copy()
                judgment_item['is_correct'] = False
                judgment_item['judge_reason'] = f'错误: {str(e)}'
                judgment_item['error'] = str(e)
                judgment_item['judge_time'] = datetime.now().isoformat()
                self.judgment_results.append(judgment_item)
                total_count += 1
        
        # 计算准确率
        accuracy = correct_count / total_count if total_count > 0 else 0.0
        
        # 更新summary
        judgment_summary = summary.copy() if summary else {}
        judgment_summary.update({
            'total_count': total_count,
            'correct_count': correct_count,
            'accuracy': accuracy,
            'judge_time': datetime.now().isoformat()
        })
        
        # 保存结果
        output_data = {
            'summary': judgment_summary,
            'results': self.judgment_results
        }
        
        self._save_results(output_path, output_data)
        
        print(f"\n{'='*60}")
        print(f"评判完成！")
        print(f"总样本数: {total_count}")
        print(f"正确数: {correct_count}")
        print(f"准确率: {accuracy:.2%}")
        print(f"结果已保存到: {output_path}")
        print(f"{'='*60}")
        
        return output_path, accuracy
    
    def judge_path(self, input_path: str, output: Optional[str] = None, output_dir: Optional[str] = None):
        """
        支持单文件或目录批量评判
        """
        if os.path.isfile(input_path):
            return [self.judge_results_file(input_path, output_path=output, output_dir=output_dir, base_input_dir=None)]
        
        if os.path.isdir(input_path):
            base_input_dir = input_path
            json_files = []
            for root, _, files in os.walk(input_path):
                for fn in files:
                    if not fn.endswith(".json"):
                        continue
                    # 跳过已评判文件
                    if fn.endswith("_judged.json"):
                        continue
                    if fn == "评测结果汇总.json":
                        continue
                    json_files.append(os.path.join(root, fn))
            
            results = []
            for fp in json_files:
                results.append(
                    self.judge_results_file(
                        fp,
                        output_path=None,
                        output_dir=output_dir,
                        base_input_dir=base_input_dir
                    )
                )
            return results
        
        raise FileNotFoundError(f"{input_path} 不是有效的文件或目录")
    
    def _judge_tool_call(
        self,
        node: str,
        level: str,
        dialogue_type: str,
        expected_index: int,
        tool_call_info: Optional[Dict],
        generated_response: str,
        round_num: int = 1,
        is_last_round: bool = True
    ) -> Dict[str, Any]:
        """
        使用规则判断工具调用是否正确（不再使用模型判断）
        
        Args:
            node: 知识点名称
            level: 层级
            dialogue_type: 对话类型
            expected_index: 期望的index值
            tool_call_info: 工具调用信息
            generated_response: 模型生成的回答
            round_num: 当前轮次
            is_last_round: 是否为最后一轮
            
        Returns:
            Dict[str, Any]: 判断结果 {"is_correct": bool, "reason": str}
        """
        reasons = []
        is_correct = True
        
        # 规则1: 调用时机判断
        if is_last_round:
            # 最后一轮：必须调用工具
            if not tool_call_info:
                is_correct = False
                reasons.append("最后一轮必须调用update_knowledge_vector_tool，但未检测到工具调用")
            else:
                # 检查参数正确性
                # 规则2: name参数必须与node一致
                tool_name = tool_call_info.get('name', '')
                if tool_name != node:
                    is_correct = False
                    reasons.append(f"name参数错误：期望'{node}'，实际'{tool_name}'")
                
                # 规则3: index参数必须与expected_index一致
                tool_index = tool_call_info.get('index')
                if tool_index != expected_index:
                    is_correct = False
                    reasons.append(f"index参数错误：期望{expected_index}（{level}层），实际{tool_index}")
                
                # 规则4: value参数必须为1
                tool_value = tool_call_info.get('value')
                if tool_value != 1:
                    is_correct = False
                    reasons.append(f"value参数错误：期望1（已掌握），实际{tool_value}")
                
                # 如果所有参数都正确
                if is_correct:
                    reasons.append(f"工具调用正确：name='{node}'，index={expected_index}，value=1")
        else:
            # 非最后一轮：不应该调用工具
            if tool_call_info:
                is_correct = False
                reasons.append(f"第{round_num}轮不应该调用工具（只有最后一轮才需要调用）")
            else:
                reasons.append(f"第{round_num}轮未调用工具（符合要求，非最后一轮）")
        
        # 生成判断理由
        if reasons:
            reason = "；".join(reasons)
        else:
            reason = "判断完成"
        
        return {
            'is_correct': is_correct,
            'reason': reason
        }
    
    def _save_results(self, output_path: str, output_data: Dict):
        """保存评判结果"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n评判结果已保存到: {output_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='学会知识评判（支持单文件或目录批量）')
    parser.add_argument('--results', type=str, required=True,
                        help='生成回答结果文件路径或目录')
    parser.add_argument('--output', type=str, default=None,
                        help='输出文件路径（仅当 --results 为文件时有效）')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出目录（目录批量时使用，默认替换为"学会知识_judge"目录）')
    parser.add_argument('--api-key', type=str, default=None,
                        help='API密钥（可选）')
    parser.add_argument('--base-url', type=str, default=None,
                        help='OpenAI的base_url（可选）')
    
    args = parser.parse_args()
    
    # 创建评判器
    judge = LearningJudge(
        api_key=args.api_key,
        base_url=args.base_url
    )
    
    # 开始评判（支持文件/目录）
    results = judge.judge_path(args.results, output=args.output, output_dir=args.output_dir)
    
    # 统一输出完成信息
    print(f"\n评判完成！共处理 {len(results)} 个文件")
    if len(results) == 1:
        output_path, accuracy = results[0]
        print(f"结果保存在: {output_path}")
        print(f"准确率: {accuracy:.2%}")
    else:
        for idx, (output_path, accuracy) in enumerate(results, 1):
            print(f"{idx}. {output_path}  准确率: {accuracy:.2%}")


if __name__ == "__main__":
    main()

