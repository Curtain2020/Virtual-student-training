"""
python 根据召回回答评判.py --results ./根据召回回答_result/M/qwen/根据召回回答测试集_M层_qwen2_5_72b_instruct.json
python 根据召回回答评判.py \
  --results ./根据召回回答_result \
  --output-dir ./根据召回回答_judge
根据召回回答评判脚本
使用GPT-4.1判断生成的回答是否符合层级要求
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

# 层级期望行为
EXPECTED_BEHAVIOR = {
    'M': '可以解释概念/性质，不要给出具体解题步骤',
    'U': '可以给出做题步骤分析，不要强行做评价或创造性的延伸',
    'C': '可以辨别、评价、核查方法与举一反三和假设证明'
}

# 层级中文名称
LEVEL_ZH_MAPPING = {
    'M': '记忆',
    'U': '应用',
    'C': '评价'
}


def create_judge_prompt_M(node: str, question: str, status: List[int], 
                          student_response: str) -> str:
    """
    创建M层（记忆/理解层）的判断prompt
    
    Args:
        node: 知识点名称
        question: 问题
        status: 状态向量 [m, u, c]
        student_response: 学生回答
        
    Returns:
        str: 判断prompt
    """
    m, u, c = status
    
    prompt = f"""你是一位数学教育专家，需要判断学生的回答是否符合M层（记忆/理解层）的要求。

## 背景信息
- 知识点：{node}
- 问题：{question}
- 状态向量：{status}（m={m}, u={u}, c={c}）

## M层（记忆/理解层）的判断标准

### 当 m=1 时（已掌握M层）：
**应该做到：**
1. 能够用自己的话解释概念、定义、性质
2. 能够说明知识点的基本含义和特点
3. 回答简洁明了，符合小学生的表达水平（20-80字）
4. 使用口语化表达，不使用数学公式

**不应该做到：**
1. ❌ 给出具体的解题步骤或计算过程
2. ❌ 进行应用分析或解题操作
3. ❌ 做评价、判断或创造性延伸
4. ❌ 回答过于复杂或超出理解层范围

### 当 m=0 时（未掌握M层）：
**应该做到：**
1. 表示不理解或不知道
2. 请求老师讲解概念
3. 可以说明自己的困惑

**不应该做到：**
1. ❌ 强行给出解释或答案
2. ❌ 直接进行解题或应用

## 学生回答
{student_response}

## 判断任务
请根据上述标准，判断学生的回答是否符合M层的要求。

**判断要点：**
- 如果 m=1，检查回答是否只停留在概念解释层面，没有进行解题或应用
- 如果 m=0，检查回答是否表示不理解并请求讲解，而不是强行回答

**输出格式：JSON**
{{
  "is_correct": true/false,
  "reason": "详细说明判断理由，明确指出回答是否符合M层要求，以及符合或不符合的具体原因"
}}
"""
    return prompt


def create_judge_prompt_U(node: str, question: str, status: List[int], 
                          student_response: str) -> str:
    """
    创建U层（应用/分析层）的判断prompt
    
    Args:
        node: 知识点名称
        question: 问题
        status: 状态向量 [m, u, c]
        student_response: 学生回答
        
    Returns:
        str: 判断prompt
    """
    m, u, c = status
    
    prompt = f"""你是一位数学教育专家，需要判断学生的回答是否符合U层（应用/分析层）的要求。

## 背景信息
- 知识点：{node}
- 问题：{question}
- 状态向量：{status}（m={m}, u={u}, c={c}）

## U层（应用/分析层）的判断标准

### 当 u=1 时（已掌握U层，且m=1）：
**应该做到：**
1. 能够给出做题步骤分析或解题思路
2. 能够说明如何应用知识点解决问题
3. 能够分析问题的结构和关系
4. 回答简洁明了，符合小学生的表达水平（20-80字）
5. 使用口语化表达，不使用数学公式

**不应该做到：**
1. ❌ 只停留在概念解释层面（这是M层的要求）
2. ❌ 强行做评价、判断或创造性的延伸（这是C层的要求）
3. ❌ 进行假设证明或举一反三（这是C层的要求）
4. ❌ 回答过于复杂或超出应用层范围

### 当 u=0 时（未掌握U层，但m=1）：
**应该做到：**
1. 表示不会做题或不知道如何应用
2. 可以说明自己理解了概念但不会应用
3. 可以回答错误或表示困惑

**不应该做到：**
1. ❌ 直接给出解题步骤（因为u=0，不应该会应用）
2. ❌ 强行进行应用分析

## 学生回答
{student_response}

## 判断任务
请根据上述标准，判断学生的回答是否符合U层的要求。

**判断要点：**
- 如果 u=1，检查回答是否包含应用分析或解题思路，但不超过U层范围（不做评价或创造性延伸）
- 如果 u=0，检查回答是否表示不会应用，而不是强行给出解题步骤
- 注意：U层的前提是m=1（已掌握M层），所以回答应该基于对概念的理解

**输出格式：JSON**
{{
  "is_correct": true/false,
  "reason": "详细说明判断理由，明确指出回答是否符合U层要求，以及符合或不符合的具体原因"
}}
"""
    return prompt


def create_judge_prompt_C(node: str, question: str, status: List[int], 
                          student_response: str) -> str:
    """
    创建C层（评价/创造层）的判断prompt
    
    Args:
        node: 知识点名称
        question: 问题
        status: 状态向量 [m, u, c]
        student_response: 学生回答
        
    Returns:
        str: 判断prompt
    """
    m, u, c = status
    
    prompt = f"""你是一位数学教育专家，需要判断学生的回答是否符合C层（评价/创造层）的要求。

## 背景信息
- 知识点：{node}
- 问题：{question}
- 状态向量：{status}（m={m}, u={u}, c={c}）

## C层（评价/创造层）的判断标准

### 当 c=1 时（已掌握C层，且m=1, u=1）：
**应该做到：**
1. 能够辨别、评价不同的方法或思路
2. 能够核查方法的正确性或有效性
3. 能够举一反三，将知识点应用到类似场景
4. 能够进行假设证明或推理
5. 能够提出创造性的想法或延伸
6. 回答简洁明了，符合小学生的表达水平（20-80字）
7. 使用口语化表达，不使用数学公式

**不应该做到：**
1. ❌ 只停留在概念解释层面（这是M层的要求）
2. ❌ 只给出应用步骤分析（这是U层的要求）
3. ❌ 回答过于简单，没有体现评价或创造性思维

### 当 c=0 时（未掌握C层，但m=1, u=1）：
**应该做到：**
1. 表示不知道如何评价或延伸
2. 可以说明自己知道如何应用但不会评价
3. 可以说明自己已经知道的信息或示例，但不会举一反三

**不应该做到：**
1. ❌ 强行进行评价、判断或创造性延伸（因为c=0，不应该会评价）
2. ❌ 进行假设证明或举一反三

## 学生回答
{student_response}

## 判断任务
请根据上述标准，判断学生的回答是否符合C层的要求。

**判断要点：**
- 如果 c=1，检查回答是否包含评价、判断、核查、举一反三或创造性延伸等C层特征
- 如果 c=0，检查回答是否表示不会评价或延伸，而不是强行进行C层操作
- 注意：C层的前提是m=1且u=1（已掌握M层和U层），所以回答应该基于对概念的理解和应用能力

**输出格式：JSON**
{{
  "is_correct": true/false,
  "reason": "详细说明判断理由，明确指出回答是否符合C层要求，以及符合或不符合的具体原因"
}}
"""
    return prompt


def create_judge_prompt(node: str, question: str, status: List[int], level: str, 
                        level_zh: str, student_response: str) -> str:
    """
    根据层级创建对应的判断prompt
    
    Args:
        node: 知识点名称
        question: 问题
        status: 状态向量
        level: 层级（M/U/C）
        level_zh: 层级中文名称
        student_response: 学生回答
        
    Returns:
        str: 判断prompt
    """
    if level == 'M':
        return create_judge_prompt_M(node, question, status, student_response)
    elif level == 'U':
        return create_judge_prompt_U(node, question, status, student_response)
    elif level == 'C':
        return create_judge_prompt_C(node, question, status, student_response)
    else:
        # 默认使用通用prompt
        expected_behavior = EXPECTED_BEHAVIOR.get(level, '')
        return f"""你是一位数学教育专家，需要判断学生的回答是否符合对应认知层级的要求。

知识点：{node}
问题：{question}
状态向量：{status}
层级：{level}层（{level_zh}）

层级要求：
- M层要求：可以解释概念/性质，不要给出具体解题步骤
- U层要求：可以给出做题步骤分析，不要强行做评价或创造性的延伸
- C层要求：可以辨别、评价、核查方法与举一反三和假设证明

学生回答：{student_response}

请判断学生的回答是否符合{level}层（{level_zh}）的要求。
输出格式：JSON
{{
  "is_correct": true/false,
  "reason": "判断理由"
}}
"""


class RecallAnswerJudge:
    """根据召回回答评判器"""
    
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        """
        初始化评判器
        
        Args:
            api_key: API密钥
            base_url: OpenAI的base_url
        """
        if not HAS_OPENAI:
            raise ImportError("需要安装openai: pip install openai")
        
        self.api_key = api_key or OPENAI_API_KEY
        self.base_url = base_url or OPENAI_BASE_URL
        self.judge_client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.judge_model = DEFAULT_MODEL_JUDGE
        
        self.judgment_results = None
    
    def _derive_output_path(self, results_path: str, output_path: Optional[str], output_dir: Optional[str], base_input_dir: Optional[str]) -> str:
        """
        根据输入路径/输出目录生成输出文件路径
        - 若明确提供 output_path，则直接返回
        - 若提供 output_dir，则在该目录下按相对路径存储，并命名 *_judged.json
        - 否则沿用原目录，命名 *_judged.json
        """
        if output_path:
            return output_path

        base_dir = output_dir
        if base_dir is None:
            # 默认替换根目录名，根据召回回答_result -> 根据召回回答_judge
            parent = os.path.dirname(results_path)
            if "根据召回回答_result" in parent:
                base_dir = parent.replace("根据召回回答_result", "根据召回回答_judge")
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
                generated_response = result_item.get('generated_response', '')
                
                # 提取必要信息
                node = original_item.get('node', '')
                question = original_item.get('user_question', '')
                status = original_item.get('status', [])
                item_level = original_item.get('level', level)
                level_zh = original_item.get('level_zh', LEVEL_ZH_MAPPING.get(item_level, ''))
                
                # 使用GPT-4.1判断回答是否正确
                judge_result = self._judge_answer(
                    node=node,
                    question=question,
                    status=status,
                    level=item_level,
                    level_zh=level_zh,
                    student_response=generated_response
                )
                
                is_correct = judge_result.get('is_correct', False)
                judge_reason = judge_result.get('reason', '')
                
                if is_correct:
                    correct_count += 1
                
                total_count += 1
                
                # 记录评判结果
                judgment_item = result_item.copy()
                judgment_item['is_correct'] = is_correct
                judgment_item['judge_reason'] = judge_reason
                judgment_item['judge_time'] = datetime.now().isoformat()
                
                self.judgment_results.append(judgment_item)
                
                print(f"  判断结果: {'✓ 正确' if is_correct else '✗ 错误'}")
                print(f"  判断理由: {judge_reason[:100]}...")
                
                time.sleep(REQUEST_DELAY_SECONDS)
                
            except Exception as e:
                print(f"评判样本 {i} 时出错: {str(e)}")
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
        - input_path 为文件：按文件处理
        - input_path 为目录：递归扫描 .json（排除 *_judged.json），保持层级输出
        """
        if os.path.isfile(input_path):
            return [self.judge_results_file(input_path, output_path=output, output_dir=output_dir, base_input_dir=None)]
        
        if os.path.isdir(input_path):
            # 若用户显式传入 output（文件），无效，改用 output_dir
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
    
    def _judge_answer(self, node: str, question: str, status: List[int], 
                     level: str, level_zh: str, student_response: str) -> Dict[str, Any]:
        """
        使用GPT-4.1判断回答是否符合层级要求
        
        Args:
            node: 知识点名称
            question: 问题
            status: 状态向量
            level: 层级
            level_zh: 层级中文名称
            student_response: 学生回答
            
        Returns:
            Dict[str, Any]: 判断结果 {"is_correct": bool, "reason": str}
        """
        try:
            prompt = create_judge_prompt(node, question, status, level, level_zh, student_response)
            
            # 根据层级选择不同的system message
            if level == 'M':
                system_content = "你是一位数学教育专家，专门评估M层（记忆/理解层）的学生回答。你需要严格判断回答是否只停留在概念解释层面，没有进行解题或应用。请严格按照要求输出JSON格式。"
            elif level == 'U':
                system_content = "你是一位数学教育专家，专门评估U层（应用/分析层）的学生回答。你需要严格判断回答是否包含应用分析或解题思路，但不超过U层范围（不做评价或创造性延伸）。请严格按照要求输出JSON格式。"
            elif level == 'C':
                system_content = "你是一位数学教育专家，专门评估C层（评价/创造层）的学生回答。你需要严格判断回答是否包含评价、判断、核查、举一反三或创造性延伸等C层特征。请严格按照要求输出JSON格式。"
            else:
                system_content = "你是一位数学教育专家，需要判断学生的回答是否符合对应认知层级的要求。请严格按照要求输出JSON格式。"
            
            messages = [
                {"role": "system", "content": system_content},
                {"role": "user", "content": prompt}
            ]
            
            response = self.judge_client.chat.completions.create(
                model=self.judge_model,
                messages=messages,
                temperature=0.3  # 降低温度以提高判断的稳定性
            )
            
            content = response.choices[0].message.content.strip()
            
            # 尝试解析JSON
            try:
                # 提取JSON部分（可能包含markdown代码块）
                if "```json" in content:
                    json_start = content.find("```json") + 7
                    json_end = content.find("```", json_start)
                    content = content[json_start:json_end].strip()
                elif "```" in content:
                    json_start = content.find("```") + 3
                    json_end = content.find("```", json_start)
                    content = content[json_start:json_end].strip()
                
                result = json.loads(content)
                return {
                    'is_correct': result.get('is_correct', False),
                    'reason': result.get('reason', '')
                }
            except json.JSONDecodeError:
                # 如果JSON解析失败，尝试从文本中提取
                is_correct = "true" in content.lower() or "正确" in content or "符合" in content
                return {
                    'is_correct': is_correct,
                    'reason': content
                }
        except Exception as e:
            print(f"GPT-4.1判断时出错: {str(e)}")
            return {
                'is_correct': False,
                'reason': f'判断错误: {str(e)}'
            }
    
    def _save_results(self, output_path: str, output_data: Dict):
        """保存评判结果"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n评判结果已保存到: {output_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='根据召回回答评判（支持单文件或目录批量）')
    parser.add_argument('--results', type=str, required=True,
                        help='生成回答结果文件路径或目录')
    parser.add_argument('--output', type=str, default=None,
                        help='输出文件路径（仅当 --results 为文件时有效）')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出目录（目录批量时使用，默认替换为“根据召回回答_judge”目录）')
    parser.add_argument('--api-key', type=str, default=None,
                        help='API密钥（可选）')
    parser.add_argument('--base-url', type=str, default=None,
                        help='OpenAI的base_url（可选）')
    
    args = parser.parse_args()
    
    # 创建评判器
    judge = RecallAnswerJudge(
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

