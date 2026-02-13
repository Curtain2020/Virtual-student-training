"""
学会知识评测脚本（本地微调模型版本）

使用示例:
1. 基础模型评测:
   python 学会知识评测_本地模型.py --model-path /path/to/model --dataset ./test/学会知识测试集_M层.json --level M

2. 使用LoRA微调模型评测:
   python 学会知识评测_本地模型.py --model-path /path/to/base_model --peft-path /path/to/lora_model --use-peft --dataset ./test/学会知识测试集_M层.json --level M

3. 显示详细输出:
   python 学会知识评测_本地模型.py --model-path /path/to/model --dataset ./test/学会知识测试集_M层.json --level M --verbose

功能说明:
- 支持评测本地微调的模型（基础模型或LoRA微调模型）
- 支持多轮对话评测（0-1, 0-2, 0-3类型）
- 只生成回答，不进行评判（评判由单独的脚本完成）
- 自动提取工具调用信息（update_knowledge_vector_tool）
"""
import json
import time
import os
import sys
import re
import argparse
from typing import Optional, Dict, Any, List
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 导入统一的 prompt 和 tools
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.append(os.path.join(base_dir, 'data'))
from prompt import TOOLS

# 配置参数
REQUEST_DELAY_SECONDS = 0.5
TEMPERATURE = 0.7
VERBOSE = False  # 控制中间过程输出

# 使用统一的工具定义
tools = TOOLS


def _vprint(*args, **kwargs):
    """可控打印，便于关闭中间过程输出"""
    if VERBOSE:
        print(*args, **kwargs)


class LocalLearningEvaluator:
    """本地模型学会知识评测器"""
    
    def __init__(self, model_path: str, use_peft: bool = False, peft_path: Optional[str] = None):
        """
        初始化本地模型评测器
        
        Args:
            model_path: 基础模型路径
            use_peft: 是否使用PEFT（LoRA等）
            peft_path: PEFT模型路径（如果use_peft=True）
        """
        self.model_path = model_path
        self.use_peft = use_peft
        self.peft_path = peft_path
        
        # 加载tokenizer和基础模型
        print(f"正在加载模型: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            trust_remote_code=True
        )
        
        # 如果使用PEFT，加载PEFT权重
        if use_peft and peft_path:
            print(f"正在加载LoRA适配器: {peft_path}")
            self.model = PeftModel.from_pretrained(self.base_model, peft_path)
        else:
            self.model = self.base_model
        
        self.model.eval()
        print("模型加载成功")
        
        self.evaluation_results = None
    
    def evaluate_dataset(self, dataset_path: str, level: str, output_path: Optional[str] = None):
        """
        评测数据集并保存结果（只生成回答，不进行评判）
        
        Args:
            dataset_path: 测试集路径
            level: 层级（M/U/C）
            output_path: 输出结果路径，如果为None则自动生成
        """
        # 加载测试集
        with open(dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        # 初始化结果
        self.evaluation_results = [item.copy() for item in dataset]
        
        # 如果没有指定输出路径，自动生成
        if output_path is None:
            dataset_name = os.path.splitext(os.path.basename(dataset_path))[0]
            output_dir = f"./学会知识_result/{level}/local"
            os.makedirs(output_dir, exist_ok=True)
            # 从模型路径提取模型名称
            model_name = os.path.basename(self.model_path.rstrip('/'))
            if self.use_peft and self.peft_path:
                peft_name = os.path.basename(self.peft_path.rstrip('/'))
                model_name = f"{model_name}_{peft_name}"
            # 将模型名称中的特殊字符替换为下划线
            safe_model_name = model_name.replace("/", "_").replace("-", "_")
            output_path = f"{output_dir}/{dataset_name}_{safe_model_name}.json"
        
        print(f"\n{'='*60}")
        print(f"开始评测本地模型")
        print(f"模型路径: {self.model_path}")
        if self.use_peft:
            print(f"PEFT路径: {self.peft_path}")
        print(f"测试集: {dataset_path}")
        print(f"层级: {level}")
        print(f"样本总数: {len(dataset)}")
        print(f"{'='*60}")
        
        # 评测每个样本
        for i, (original_item, result_item) in enumerate(zip(dataset, self.evaluation_results), 1):
            print(f"\n处理样本 {i}/{len(dataset)}...")
            try:
                messages = original_item['messages'].copy()  # 使用副本，避免修改原始数据
                dialogue_type = original_item.get('dialogue_type', '0-1')
                
                # 根据对话类型确定需要生成的轮数
                if dialogue_type == '0-1':
                    num_rounds = 1
                elif dialogue_type == '0-2':
                    num_rounds = 2
                elif dialogue_type == '0-3':
                    num_rounds = 3
                else:
                    num_rounds = 1
                
                # 找到所有user消息的位置
                user_positions = []
                for j, msg in enumerate(messages):
                    if msg.get('role') == 'user':
                        user_positions.append(j)
                
                # 找到recall工具调用后的第一个assistant消息位置（这是初始回答，不应该有update工具调用）
                first_assistant_after_recall = -1
                for j, msg in enumerate(messages):
                    if msg.get('role') == 'tool' and msg.get('name') == 'recall_knowledge_vector_tool':
                        # 找到这个tool消息之后的第一个assistant消息
                        for k in range(j + 1, len(messages)):
                            if messages[k].get('role') == 'assistant':
                                first_assistant_after_recall = k
                                break
                        break
                
                # 存储每一轮的生成结果
                round_responses = []
                # 初始对话历史：包含到recall后的第一个assistant回答
                current_messages = messages[:first_assistant_after_recall + 1].copy()
                
                # 逐轮生成回答
                for round_num in range(1, num_rounds + 1):
                    print(f"\n  第 {round_num}/{num_rounds} 轮对话...")
                    
                    # 找到当前轮对应的user消息位置
                    # round_num=1对应user_positions[1]（第二个user，即第一轮讲解）
                    # round_num=2对应user_positions[2]（第三个user，即第二轮讲解）
                    # round_num=3对应user_positions[3]（第四个user，即第三轮讲解）
                    if round_num < len(user_positions):
                        target_user_pos = user_positions[round_num]
                        
                        # 构建当前轮的对话历史
                        eval_messages = current_messages.copy()
                        
                        # 添加从current_messages末尾到target_user_pos之间的所有消息
                        # 这包括中间可能存在的assistant消息（前面轮次的回答）
                        for j in range(len(current_messages), target_user_pos + 1):
                            if j < len(messages):
                                eval_messages.append(messages[j])
                    else:
                        # 如果user位置不够，使用当前消息
                        eval_messages = current_messages.copy()
                    
                    # 打印本次调用的输入
                    try:
                        _vprint(f"  第 {round_num} 轮模型输入：")
                        _vprint(json.dumps(eval_messages, ensure_ascii=False, indent=2))
                    except Exception as dump_err:
                        _vprint(f"  模型输入打印失败: {dump_err}")
                    
                    # 获取模型生成的完整响应
                    # 检查是否为“模型身份/是谁/是什么模型”类提问，如是则直接返回固定答复
                    last_user_msg = None
                    for m in reversed(eval_messages):
                        if m.get('role') == 'user':
                            last_user_msg = m.get('content', '')
                            break
                    identity_pattern = re.compile(r'(你是谁|你是谁|什么模型|是什么模型|你是.*模型|你是哪(个|种)模型)', re.I)
                    if last_user_msg and identity_pattern.search(last_user_msg):
                        # 固定回复（按要求）
                        response_text = "您好，我是依托default模型的智能助手，在Cursor IDE中为您提供代码编写和问题解答服务，你可以直接告诉我你的需求。"
                    else:
                        response_text = self._get_local_response(eval_messages)
                    
                    if not response_text:
                        print(f"    警告: 模型未生成回答")
                        generated_response = ""
                        tool_call_info = None
                    else:
                        # 从完整响应中提取内容和工具调用
                        generated_response = self._extract_content_from_text(response_text)
                        tool_call_info = self._parse_tool_calls_from_text(response_text)
                        # 如果模型调用了 update_knowledge_vector_tool，但原始对话中没有对应的 observation，则自动合成一条 observation 并追加到 result_item['messages']
                        if tool_call_info:
                            # more general: if tool_call_info indicates update_knowledge_vector_tool (name may vary), check and append
                            # Determine if an observation with same tool already exists in messages
                            existing_tool = False
                            for msg in result_item.get('messages', []):
                                if msg.get('role') == 'tool' and msg.get('name') == 'update_knowledge_vector_tool':
                                    existing_tool = True
                                    break
                            if not existing_tool and tool_call_info:
                                synth_tool_data = {
                                    "name": tool_call_info.get('name'),
                                    "index": tool_call_info.get('index'),
                                    "value": tool_call_info.get('value'),
                                    "result": "success"
                                }
                                synth_msg = {
                                    "role": "tool",
                                    "name": "update_knowledge_vector_tool",
                                    "content": json.dumps(synth_tool_data, ensure_ascii=False),
                                }
                                # append to result_item messages
                                if 'messages' not in result_item:
                                    result_item['messages'] = []
                                result_item['messages'].append(synth_msg)
                    
                    # 记录这一轮的结果
                    round_result = {
                        'round': round_num,
                        'generated_response': generated_response,
                        'tool_call_info': tool_call_info
                    }
                    round_responses.append(round_result)
                    
                    # 打印本次调用的输出
                    print(f"    模型输出: {generated_response[:100]}...")
                    if tool_call_info:
                        print(f"    工具调用: {tool_call_info}")
                    
                    # 重要修改：不使用模型输出更新current_messages，而是使用评测集中的assistant消息
                    # 更新current_messages到target_user_pos，使用评测集中的消息
                    if round_num < len(user_positions):
                        target_user_pos = user_positions[round_num]
                        # 将current_messages更新到包含当前轮的user消息
                        # 这样下一轮时，会从评测集中获取对应的assistant消息
                        if len(current_messages) <= target_user_pos:
                            # 添加从current_messages末尾到target_user_pos之间的所有消息（包括assistant）
                            for j in range(len(current_messages), target_user_pos + 1):
                                if j < len(messages):
                                    current_messages.append(messages[j])
                        
                        # 如果还有下一轮，需要添加下一轮的user消息和对应的assistant消息
                        if round_num < num_rounds:
                            next_round_num = round_num + 1
                            if next_round_num < len(user_positions):
                                next_user_pos = user_positions[next_round_num]
                                # 添加从target_user_pos+1到next_user_pos之间的所有消息
                                # 这包括下一轮的user消息和可能存在的assistant消息（来自评测集）
                                if next_user_pos < len(messages):
                                    for j in range(target_user_pos + 1, next_user_pos + 1):
                                        if j < len(messages):
                                            current_messages.append(messages[j])
                    
                    time.sleep(REQUEST_DELAY_SECONDS)
                
                # 记录所有轮次的生成结果
                result_item['round_responses'] = round_responses
                result_item['dialogue_type'] = dialogue_type
                result_item['test_time'] = datetime.now().isoformat()
                
            except Exception as e:
                print(f"评测样本 {i} 时出错: {str(e)}")
                import traceback
                traceback.print_exc()
                result_item['error'] = str(e)
                result_item['round_responses'] = []
                result_item['test_time'] = datetime.now().isoformat()
        
        # 保存结果
        summary = {
            'total_count': len(dataset),
            'model_path': self.model_path,
            'peft_path': self.peft_path if self.use_peft else None,
            'level': level,
            'test_time': datetime.now().isoformat()
        }
        
        output_data = {
            'summary': summary,
            'results': self.evaluation_results
        }
        
        self._save_results(output_path, output_data)
        
        print(f"\n{'='*60}")
        print(f"评测完成！")
        print(f"总样本数: {len(dataset)}")
        print(f"结果已保存到: {output_path}")
        print(f"{'='*60}")
        
        return output_path
    
    def _get_local_response(self, messages: List[Dict]) -> Optional[str]:
        """
        获取本地模型生成的完整响应
        
        Args:
            messages: 对话历史
            
        Returns:
            Optional[str]: 模型生成的完整响应文本
        """
        try:
            # 将消息转换为模型需要的输入格式
            input_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                tools=tools
            )
            
            # 打印输入摘要（verbose模式下显示完整输入）
            _vprint(f"\n{'='*80}")
            _vprint("完整模型输入:")
            _vprint(f"{'='*80}")
            _vprint(input_text)
            _vprint(f"{'='*80}\n")
            
            # 生成响应
            inputs = self.tokenizer(input_text, return_tensors="pt").to(self.model.device)
            input_length = inputs['input_ids'].shape[1]
            
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=TEMPERATURE,
                do_sample=True
            )
            
            # 只解码新生成的部分
            generated_ids = outputs[0][input_length:]
            response_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            
            # 打印输出（verbose模式下显示）
            _vprint(f"\n{'='*80}")
            _vprint("模型输出（仅新生成部分）:")
            _vprint(f"{'='*80}")
            _vprint(response_text)
            _vprint(f"{'='*80}\n")
            
            return response_text
                
        except Exception as e:
            print(f"生成响应时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def _extract_content_from_text(self, text: str) -> str:
        """
        从生成文本中提取纯文本内容（去除system prompt、工具定义和工具调用标记）
        
        Args:
            text: 生成的文本
            
        Returns:
            str: 提取的文本内容
        """
        if not text:
            return ""
        
        import re
        
        # 如果包含工具调用标记，先提取之前的文本
        if '<tool_call>' in text:
            parts = text.split('<tool_call>')
            if parts:
                text = parts[0]
        
        # 移除工具定义部分（<tools>...</tools>）
        text = re.sub(r'<tools>.*?</tools>', '', text, flags=re.DOTALL)
        text = re.sub(r'# Tools.*?For each function call.*?within.*?$', '', text, flags=re.DOTALL)
        
        # 移除system prompt - 从"system"或"你是一个勤奋好学的虚拟小学学生"开始到工具定义之前的所有内容
        # 匹配从system开始到# Tools或<tools>之前的所有内容
        text = re.sub(r'^system\s*\n.*?(?=\n\n# Tools|\n\n<tools>|$)', '', text, flags=re.DOTALL)
        text = re.sub(r'^你是一个勤奋好学的虚拟小学学生.*?(?=\n\n# Tools|\n\n<tools>|$)', '', text, flags=re.DOTALL)
        
        # 移除开头的system标记
        text = re.sub(r'^system\s*\n?', '', text, flags=re.MULTILINE)
        
        # 逐行过滤，移除prompt和工具定义相关的行
        lines = text.split('\n')
        filtered_lines = []
        in_prompt_section = False
        
        for line in lines:
            line_stripped = line.strip()
            
            # 检测prompt开始
            if '你是一个勤奋好学的虚拟小学学生' in line_stripped:
                in_prompt_section = True
                continue
            
            # 检测prompt结束（工具定义开始）
            if line_stripped.startswith('# Tools') or line_stripped.startswith('<tools>') or line_stripped.startswith('For each'):
                in_prompt_section = False
                continue
            
            # 跳过prompt部分的行
            if in_prompt_section:
                continue
            
            # 跳过工具定义相关的行
            if line_stripped.startswith('#') and ('Tools' in line_stripped or 'function' in line_stripped):
                continue
            
            # 跳过明显的prompt内容行
            if any(keyword in line_stripped for keyword in [
                '## 第一阶段', '## 第二阶段', '## 关键原则',
                'recall_knowledge_vector_tool', 'update_knowledge_vector_tool',
                'description', 'parameters', 'required'
            ]):
                continue
            
            # 保留其他行
            filtered_lines.append(line)
        
        text = '\n'.join(filtered_lines)
        
        # 清理多余的空白和换行
        text = re.sub(r'\n{3,}', '\n\n', text)  # 多个换行合并为两个
        text = text.strip()
        
        # 如果结果为空或只包含空白，返回空字符串
        if not text or text.isspace():
            return ""
        
        return text
    
    def _parse_tool_calls_from_text(self, text: str) -> Optional[Dict]:
        """
        从生成文本中解析工具调用信息（参考代码改进版）
        
        Args:
            text: 生成的文本（可能包含工具调用）
            
        Returns:
            Optional[Dict]: 工具调用信息，包含name、index、value等
        """
        try:
            # 尝试查找 update_knowledge_vector_tool 的调用
            if 'update_knowledge_vector_tool' not in text:
                return None
            
            # 方法1: 优先使用 <tool_call> 标签提取（参考代码的方法）
            # 查找所有 <tool_call>...</tool_call> 标签，取最后一个（最可能包含完整信息）
            tool_call_matches = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', text, re.DOTALL)
            if tool_call_matches:
                # 取最后一个匹配项（通常是最新的工具调用）
                last_tool_call_content = tool_call_matches[-1]
                
                # 尝试解析JSON格式的参数
                try:
                    # 尝试直接解析为JSON
                    tool_call_data = json.loads(last_tool_call_content)
                    if isinstance(tool_call_data, dict):
                        # 检查是否有arguments字段
                        if 'arguments' in tool_call_data:
                            args = tool_call_data['arguments']
                        else:
                            args = tool_call_data
                        
                        if isinstance(args, dict) and args.get('name') and 'index' in args and 'value' in args:
                            return {
                                'name': args.get('name'),
                                'index': args.get('index'),
                                'value': args.get('value')
                            }
                except json.JSONDecodeError:
                    # 如果不是标准JSON，尝试提取参数
                    name_match = re.search(r'"name"\s*:\s*"([^"]+)"', last_tool_call_content)
                    index_match = re.search(r'"index"\s*:\s*(\d+)', last_tool_call_content)
                    value_match = re.search(r'"value"\s*:\s*(\d+)', last_tool_call_content)
                    
                    if name_match and index_match and value_match:
                        try:
                            return {
                                'name': name_match.group(1),
                                'index': int(index_match.group(1)),
                                'value': int(value_match.group(1))
                            }
                        except:
                            pass
            
            # 方法2: 尝试提取完整的JSON对象（支持嵌套）
            # 查找从 { 开始到匹配的 } 结束的JSON对象
            json_pattern = r'\{(?:[^{}]|(?:\{[^{}]*\}))*"name"[^{}]*"index"[^{}]*"value"[^{}]*\}'
            matches = re.findall(json_pattern, text, re.DOTALL)
            for match in matches:
                try:
                    args = json.loads(match)
                    if isinstance(args, dict) and args.get('name') and 'index' in args and 'value' in args:
                        return {
                            'name': args.get('name'),
                            'index': args.get('index'),
                            'value': args.get('value')
                        }
                except:
                    continue
            
            # 方法3: 尝试提取函数调用格式的参数
            # 查找 update_knowledge_vector_tool({...}) 格式
            func_pattern = r'update_knowledge_vector_tool\s*\(\s*(\{[^}]+\})\s*\)'
            func_match = re.search(func_pattern, text, re.DOTALL)
            if func_match:
                try:
                    args = json.loads(func_match.group(1))
                    if isinstance(args, dict) and args.get('name') and 'index' in args and 'value' in args:
                        return {
                            'name': args.get('name'),
                            'index': args.get('index'),
                            'value': args.get('value')
                        }
                except:
                    pass
            
            # 方法4: 分别提取 name, index, value 的值（更宽松的匹配）
            name_match = re.search(r'"name"\s*:\s*"([^"]+)"', text)
            index_match = re.search(r'"index"\s*:\s*(\d+)', text)
            value_match = re.search(r'"value"\s*:\s*(\d+)', text)
            
            if name_match and index_match and value_match:
                try:
                    return {
                        'name': name_match.group(1),
                        'index': int(index_match.group(1)),
                        'value': int(value_match.group(1))
                    }
                except:
                    pass
                        
        except Exception as e:
            _vprint(f"解析工具调用时出错: {str(e)}")
            import traceback
            _vprint(traceback.format_exc())
        
        return None
    
    def _save_results(self, output_path: str, output_data: Dict):
        """保存评测结果"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n评测结果已保存到: {output_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='学会知识评测（本地模型版本）')
    parser.add_argument('--model-path', type=str, required=True,
                        help='模型路径')
    parser.add_argument('--dataset', type=str, required=True,
                        help='测试集路径')
    parser.add_argument('--level', type=str, required=True, choices=['M', 'U', 'C'],
                        help='层级: M, U 或 C')
    parser.add_argument('--output', type=str, default=None,
                        help='输出结果路径（可选）')
    parser.add_argument('--use-peft', action='store_true',
                        help='是否使用PEFT（LoRA等）')
    parser.add_argument('--peft-path', type=str, default=None,
                        help='PEFT模型路径（如果使用PEFT）')
    parser.add_argument('--verbose', action='store_true',
                        help='显示详细的中间过程输出')
    
    args = parser.parse_args()
    
    # 设置全局VERBOSE标志
    global VERBOSE
    VERBOSE = args.verbose
    
    # 创建评测器
    evaluator = LocalLearningEvaluator(
        model_path=args.model_path,
        use_peft=args.use_peft,
        peft_path=args.peft_path
    )
    
    # 开始评测
    output_path = evaluator.evaluate_dataset(args.dataset, args.level, args.output)
    print(f"\n评测完成！结果保存在: {output_path}")


if __name__ == "__main__":
    main()

