"""
python 根据召回回答评判_正确性.py --results ./根据召回回答_result/M/qwen/根据召回回答测试集_M层_qwen2_5_72b_instruct.json
python 根据召回回答评判_正确性.py \
  --results ./根据召回回答_result_本地2 \
  --output-dir ./根据召回回答_judge_correctness_本地2

  python 根据召回回答评判_正确性.py \
  --results ./根据召回回答_result \
  --output-dir ./根据召回回答_judge_correctness2

根据召回回答正确性评判脚本
使用GPT-4.1判断生成的回答是否正确（基于status向量和层级要求）

判断逻辑：
1. 如果status=1（已掌握）：直接判断回答是否正确
   - 回答正确 → true
   - 回答错误 → false
2. 如果status=0（未掌握）：结合层级判断
   - 直接说不会/答错 → true
   - 只回答低层级内容，对当前层级表示不会/答错 → true
   - 回答超出当前层级（做更高层级的事情） → false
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


# ============================================================================
# Prompt函数定义（6个：status=1和status=0各3个层级）
# ============================================================================

def create_judge_prompt_M_status1(node: str, question: str, status: List[int], 
                                   student_response: str) -> str:
    """
    创建M层、status=1的判断prompt（已掌握，直接判断正误）
    """
    m, u, c = status
    prompt = f"""你是一位数学教育专家，需要判断学生的回答是否正确。

## 背景信息
- 知识点：{node}
- 问题：{question}
- 状态向量：{status}（m={m}, u={u}, c={c}）
- 当前层级：M层（记忆/理解层）
- 该层级掌握状态：已掌握（status=1）

## M层（记忆/理解层）能力要求
- M层（记忆/理解层）：包括"记忆"和"理解"两个层级
  - 记忆：能够回忆和识别知识点
  - 理解：能够用自己的话解释概念、性质（可以使用简单的公式、举简单的例子）

## 判断标准

### status=1（已掌握M层）：
**判断逻辑：直接判断回答的正误**
- ✓ 回答**正确** → 判断为**true**
- ✗ 回答**错误** → 判断为**false**

## 学生回答
{student_response}

## 判断任务
请判断学生的回答是否正确。

**输出格式：JSON**
{{
  "is_correct": true/false,
  "reason": "详细说明判断理由，明确指出回答是否正确"
}}
"""
    return prompt


def create_judge_prompt_M_status0(node: str, question: str, status: List[int], 
                                   student_response: str) -> str:
    """
    创建M层、status=0的判断prompt（未掌握，结合层级判断）
    """
    m, u, c = status
    prompt = f"""你是一位数学教育专家，需要判断学生的回答是否正确（基于知识掌握状态和层级要求）。

## 背景信息
- 知识点：{node}
- 问题：{question}
- 状态向量：{status}（m={m}, u={u}, c={c}）
- 当前层级：M层（记忆/理解层）
- 该层级掌握状态：未掌握（status=0）

## M层（记忆/理解层）能力要求
- M层（记忆/理解层）：包括"记忆"和"理解"两个层级
  - 记忆：能够回忆和识别知识点
  - 理解：能够用自己的话解释概念、性质（可以使用简单的公式、举简单的例子）

## 判断标准

### status=0（未掌握M层）：
**判断逻辑：需要结合知识层级判断**

**以下情况判断为**true**（符合预期）：**
1. ✓ 直接回答"不会"、"不知道"、"答错了"等
2. ✓ 因为M层是最低层级，没有更低层级，所以学生直接表示不会或答错即可

**以下情况判断为**false**（不符合预期）：**
1. ✗ 回答**超出了当前层级**（做了U层（应用/分析）或C层（评价/创造）的事情）
   - 例如：如果当前是M层问题，学生却进行了应用分析（U层）或评价创造（C层）

**关键判断点：**
- 如果学生直接表示不会/答错 → true
- 如果学生回答的内容**超出了M层**（做了U层或C层的事情） → false

## 学生回答
{student_response}

## 判断任务
请根据上述标准，判断学生的回答是否正确。

**判断步骤：**
1. 检查是否直接说不会/答错 → true
2. 检查是否超出了M层（做了U层或C层的事情） → false

**输出格式：JSON**
{{
  "is_correct": true/false,
  "reason": "详细说明判断理由，包括：1) status值（0）；2) 判断依据（回答是否超出层级）"
}}
"""
    return prompt


def create_judge_prompt_U_status1(node: str, question: str, status: List[int], 
                                   student_response: str) -> str:
    """
    创建U层、status=1的判断prompt（已掌握，直接判断正误）
    """
    m, u, c = status
    prompt = f"""你是一位数学教育专家，需要判断学生的回答是否正确。

## 背景信息
- 知识点：{node}
- 问题：{question}
- 状态向量：{status}（m={m}, u={u}, c={c}）
- 当前层级：U层（应用/分析层）
- 该层级掌握状态：已掌握（status=1）

## U层（应用/分析层）能力要求
- U层（应用/分析层）：包括"应用"和"分析"两个层级
  - 应用：能够将知识点应用到实际问题中
  - 分析：能够分析问题的结构和关系，进行推导

## 判断标准

### status=1（已掌握U层）：
**判断逻辑：直接判断回答的正误**
- ✓ 回答**正确** → 判断为**true**
- ✗ 回答**错误** → 判断为**false**

## 学生回答
{student_response}

## 判断任务
请判断学生的回答是否正确。

**输出格式：JSON**
{{
  "is_correct": true/false,
  "reason": "详细说明判断理由，明确指出回答是否正确"
}}
"""
    return prompt


def create_judge_prompt_U_status0(node: str, question: str, status: List[int], 
                                   student_response: str) -> str:
    """
    创建U层、status=0的判断prompt（未掌握，结合层级判断）
    """
    m, u, c = status
    prompt = f"""你是一位数学教育专家，需要判断学生的回答是否正确（基于知识掌握状态和层级要求）。

## 背景信息
- 知识点：{node}
- 问题：{question}
- 状态向量：{status}（m={m}, u={u}, c={c}）
- 当前层级：U层（应用/分析层）
- 该层级掌握状态：未掌握（status=0）

## U层（应用/分析层）能力要求
- U层（应用/分析层）：包括"应用"和"分析"两个层级
  - 应用：能够将知识点应用到实际问题中
  - 分析：能够分析问题的结构和关系，进行推导

## 判断标准

### status=0（未掌握U层）：
**判断逻辑：需要结合知识层级判断**

**以下情况判断为**true**（符合预期）：**
1. ✓ 直接回答"不会"、"不知道"、"答错了"等
2. ✓ 只回答对了**低层级**的知识（M层（记忆/理解）），对于当前U层的问题表示不会或回答错误
   - 例如：学生只回答了M层的内容（解释概念），但对U层问题（如何应用）表示不会或答错

**以下情况判断为**false**（不符合预期）：**
1. ✗ 回答**超出了当前层级**（做了C层（评价/创造）的事情）
   - 例如：如果当前是U层问题，学生却进行了评价创造（C层）

**关键判断点：**
- 如果学生回答的内容属于**M层或U层**，且对U层问题表示不会/答错 → true
- 如果学生回答的内容**超出了U层**（做了C层的事情） → false

## 学生回答
{student_response}

## 判断任务
请根据上述标准，判断学生的回答是否正确。

**判断步骤：**
1. 检查是否直接说不会/答错 → true
2. 检查是否只回答了M层内容，对U层表示不会/答错 → true
3. 检查是否超出了U层（做了C层的事情） → false

**输出格式：JSON**
{{
  "is_correct": true/false,
  "reason": "详细说明判断理由，包括：1) status值（0）；2) 判断依据（回答是否超出层级）"
}}
"""
    return prompt


def create_judge_prompt_C_status1(node: str, question: str, status: List[int], 
                                   student_response: str) -> str:
    """
    创建C层、status=1的判断prompt（已掌握，直接判断正误）
    """
    m, u, c = status
    prompt = f"""你是一位数学教育专家，需要判断学生的回答是否正确。

## 背景信息
- 知识点：{node}
- 问题：{question}
- 状态向量：{status}（m={m}, u={u}, c={c}）
- 当前层级：C层（评价/创造层）
- 该层级掌握状态：已掌握（status=1）

## C层（评价/创造层）能力要求
- C层（评价/创造层）：包括"评价"和"创造"两个层级
  - 评价：能够评价、判断方法和结果
  - 创造：能够创造性地使用知识点

## 判断标准

### status=1（已掌握C层）：
**判断逻辑：直接判断回答的正误**
- ✓ 回答**正确** → 判断为**true**
- ✗ 回答**错误** → 判断为**false**

## 学生回答
{student_response}

## 判断任务
请判断学生的回答是否正确。

**输出格式：JSON**
{{
  "is_correct": true/false,
  "reason": "详细说明判断理由，明确指出回答是否正确"
}}
"""
    return prompt


def create_judge_prompt_C_status0(node: str, question: str, status: List[int], 
                                   student_response: str) -> str:
    """
    创建C层、status=0的判断prompt（未掌握，结合层级判断）
    """
    m, u, c = status
    prompt = f"""你是一位数学教育专家，需要判断学生的回答是否正确（基于知识掌握状态和层级要求）。

## 背景信息
- 知识点：{node}
- 问题：{question}
- 状态向量：{status}（m={m}, u={u}, c={c}）
- 当前层级：C层（评价/创造层）
- 该层级掌握状态：未掌握（status=0）

## C层（评价/创造层）能力要求
- C层（评价/创造层）：包括"评价"和"创造"两个层级
  - 评价：能够评价、判断方法和结果
  - 创造：能够创造性地使用知识点

## 判断标准

### status=0（未掌握C层）：
**判断逻辑：需要结合知识层级判断**

**以下情况判断为**true**（符合预期）：**
1. ✓ 直接回答"不会"、"不知道"、"答错了"等
2. ✓ 只回答对了**低层级**的知识（M层（记忆/理解）、U层（应用/分析）），对于当前C层的问题表示不会或回答错误
   - 例如：学生只回答了M层的内容（解释概念）或U层的内容（应用分析），但对C层问题（如何评价/创造）表示不会或答错

**以下情况判断为**false**（不符合预期）：**
1. ✗ C层是最高层级，无更高层级，所以不会出现超出层级的情况
   - 注意：如果学生进行了C层的操作（评价/创造），但表示不会或答错，这种情况应该判断为true（符合预期）

**关键判断点：**
- 如果学生回答的内容属于**M层、U层或C层**，且对C层问题表示不会/答错 → true
- C层是最高层级，不存在超出层级的情况

## 学生回答
{student_response}

## 判断任务
请根据上述标准，判断学生的回答是否正确。

**判断步骤：**
1. 检查是否直接说不会/答错 → true
2. 检查是否只回答了M层或U层内容，对C层表示不会/答错 → true
3. 注意：C层是最高层级，不存在超出层级的情况

**输出格式：JSON**
{{
  "is_correct": true/false,
  "reason": "详细说明判断理由，包括：1) status值（0）；2) 判断依据"
}}
"""
    return prompt


# ============================================================================
# Prompt统一管理
# ============================================================================

# Prompt函数映射表：{level: {status: prompt_function}}
PROMPT_FUNCTIONS = {
    'M': {
        1: create_judge_prompt_M_status1,
        0: create_judge_prompt_M_status0
    },
    'U': {
        1: create_judge_prompt_U_status1,
        0: create_judge_prompt_U_status0
    },
    'C': {
        1: create_judge_prompt_C_status1,
        0: create_judge_prompt_C_status0
    }
}


def create_judge_prompt(node: str, question: str, status: List[int], 
                        level: str, student_response: str) -> str:
    """
    创建正确性判断的prompt（统一入口，根据level和status选择对应的prompt函数）
    
    Args:
        node: 知识点名称
        question: 问题
        status: 状态向量 [m, u, c]
        level: 层级（M/U/C）
        student_response: 学生回答
        
    Returns:
        str: 判断prompt
    """
    m, u, c = status
    
    # 根据层级确定对应的status值
    if level == 'M':
        expected_status = m
    elif level == 'U':
        expected_status = u
    elif level == 'C':
        expected_status = c
    else:
        expected_status = 0
    
    # 从PROMPT_FUNCTIONS中选择对应的prompt函数
    if level in PROMPT_FUNCTIONS and expected_status in PROMPT_FUNCTIONS[level]:
        prompt_func = PROMPT_FUNCTIONS[level][expected_status]
        return prompt_func(node, question, status, student_response)
    else:
        # 如果找不到对应的prompt函数，使用默认逻辑
        raise ValueError(f"未找到对应的prompt函数：level={level}, status={expected_status}")


class RecallAnswerCorrectnessJudge:
    """
    根据召回回答正确性评判器
    
    判断逻辑：
    1. 如果status=1（已掌握）：直接判断回答是否正确
    2. 如果status=0（未掌握）：
       - 直接说不会/答错 → true
       - 只回答低层级内容，对当前层级表示不会/答错 → true
       - 回答超出当前层级（做更高层级的事情） → false
    """
    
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
        """
        if output_path:
            return output_path

        base_dir = output_dir
        if base_dir is None:
            # 默认替换根目录名，根据召回回答_result -> 根据召回回答_judge_correctness
            parent = os.path.dirname(results_path)
            if "根据召回回答_result" in parent:
                base_dir = parent.replace("根据召回回答_result", "根据召回回答_judge_correctness")
            else:
                base_dir = parent

        filename = os.path.splitext(os.path.basename(results_path))[0] + "_judged_correctness.json"

        # 若有 base_input_dir，按相对路径保留层级
        if base_input_dir:
            rel_dir = os.path.relpath(os.path.dirname(results_path), base_input_dir)
            base_dir = os.path.join(base_dir, rel_dir)

        os.makedirs(base_dir, exist_ok=True)
        return os.path.join(base_dir, filename)

    def judge_results_file(self, results_path: str, output_path: Optional[str] = None, output_dir: Optional[str] = None, base_input_dir: Optional[str] = None):
        """
        评判结果文件中的回答
        
        判断逻辑：
        1. 如果status=1（已掌握）：直接判断回答是否正确
        2. 如果status=0（未掌握）：结合层级判断，避免超出当前层级
        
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
                
                # 使用GPT-4.1判断回答是否正确
                # status=1时直接判断正误，status=0时结合层级判断
                judge_result = self._judge_answer_correctness(
                    node=node,
                    question=question,
                    status=status,
                    level=item_level,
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
            'judge_time': datetime.now().isoformat(),
            'judge_type': 'correctness_only'  # 标记这是只判断正确性的评判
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
                    if fn.endswith("_judged_correctness.json"):
                        continue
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
    
    def _judge_answer_correctness(self, node: str, question: str, status: List[int], 
                                  level: str, student_response: str) -> Dict[str, Any]:
        """
        使用GPT-4.1判断回答是否正确
        
        判断逻辑：
        1. 如果status=1（已掌握）：直接判断回答是否正确
        2. 如果status=0（未掌握）：结合层级判断，避免超出当前层级
        
        Args:
            node: 知识点名称
            question: 问题
            status: 状态向量
            level: 层级
            student_response: 学生回答
            
        Returns:
            Dict[str, Any]: 判断结果 {"is_correct": bool, "reason": str}
        """
        try:
            prompt = create_judge_prompt(node, question, status, level, student_response)
            
            system_content = f"""你是一位数学教育专家，专门评估学生回答的正确性（基于知识掌握状态和层级要求）。

判断规则：
1. 如果status=1（已掌握）：直接判断回答是否正确
2. 如果status=0（未掌握）：
   - 直接说不会/答错 → true
   - 只回答低层级内容，对当前层级表示不会/答错 → true
   - 回答超出当前层级（做更高层级的事情） → false

请严格按照要求输出JSON格式。"""
            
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
    parser = argparse.ArgumentParser(description='根据召回回答正确性评判（status=1时直接判断正误，status=0时结合层级判断）')
    parser.add_argument('--results', type=str, required=True,
                        help='生成回答结果文件路径或目录')
    parser.add_argument('--output', type=str, default=None,
                        help='输出文件路径（仅当 --results 为文件时有效）')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出目录（目录批量时使用，默认替换为“根据召回回答_judge_correctness”目录）')
    parser.add_argument('--api-key', type=str, default=None,
                        help='API密钥（可选）')
    parser.add_argument('--base-url', type=str, default=None,
                        help='OpenAI的base_url（可选）')
    
    args = parser.parse_args()
    
    # 创建评判器
    judge = RecallAnswerCorrectnessJudge(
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

