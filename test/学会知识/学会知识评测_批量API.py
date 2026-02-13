"""
python 学会知识评测_批量API.py --dataset ./test/学会知识测试集_M层.json --level M
python 学会知识评测_批量API.py --dataset ./test/学会知识测试集_U层.json --level U
python 学会知识评测_批量API.py --dataset ./test/学会知识测试集_C层.json --level C
学会知识评测脚本（批量API版本）
支持评测多个API模型
只生成回答，不进行评判（评判由单独的脚本完成）
"""
import json
import time
import os
import sys
import argparse
from typing import Optional, Dict, Any, List
from datetime import datetime

# 导入统一的 prompt 和 tools
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.append(os.path.join(base_dir, 'data'))
from prompt import TOOLS

# 尝试导入dashscope和openai
try:
    import dashscope
    HAS_DASHSCOPE = True
except ImportError:
    HAS_DASHSCOPE = False

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

# 配置参数
DASHSCOPE_API_KEY = "sk-79f274c7616c499c96ccf1367a7971bb"
OPENAI_API_KEY = "sk-Rg8ebCFC8Hs7rw7V8a2e93B4002c44328336C8144667378c"
OPENAI_BASE_URL = "https://xiaoai.plus/v1"

REQUEST_DELAY_SECONDS = 0.5
TEMPERATURE = 0.7
VERBOSE = False  # 控制中间过程输出

# 使用统一的工具定义
tools = TOOLS


def _vprint(*args, **kwargs):
    """可控打印，便于关闭中间过程输出"""
    if VERBOSE:
        print(*args, **kwargs)

# 要评测的模型列表
MODELS_TO_EVALUATE = [
    # {"provider": "openai", "model": "gpt-4.1"},
    # {"provider": "openai", "model": "gemini-2.5-pro"},
    # {"provider": "openai", "model": "deepseek-v3"},
    # {"provider": "qwen", "model": "qwen2.5-72b-instruct"},
    # {"provider": "qwen", "model": "qwen3-32b"},
    # {"provider": "qwen", "model": "qwen3-8b"},
    # {"provider": "qwen", "model": "qwen3-1.7b"},
    # {"provider": "qwen", "model": "qwen3-14b"},
    # {"provider": "qwen", "model": "qwen3-4b"},
    {"provider": "qwen", "model": "qwen3-max"},
    {"provider": "qwen", "model": "qwen-max"},
]


class LearningEvaluator:
    """学会知识评测器（API版本）"""
    
    def __init__(self, provider: str, model: str, api_key: Optional[str] = None, base_url: Optional[str] = None):
        """
        初始化评测器
        
        Args:
            provider: "qwen" 或 "openai"
            model: 模型名称
            api_key: API密钥
            base_url: OpenAI的base_url（仅OpenAI需要）
        """
        self.provider = provider.lower()
        self.model = model
        
        if self.provider == "qwen":
            if not HAS_DASHSCOPE:
                raise ImportError("需要安装dashscope: pip install dashscope")
            self.api_key = api_key or DASHSCOPE_API_KEY
            dashscope.api_key = self.api_key
        elif self.provider == "openai":
            if not HAS_OPENAI:
                raise ImportError("需要安装openai: pip install openai")
            self.api_key = api_key or OPENAI_API_KEY
            self.base_url = base_url or OPENAI_BASE_URL
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        else:
            raise ValueError(f"不支持的provider: {provider}，请使用 'qwen' 或 'openai'")
        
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
            output_dir = f"./学会知识_result/{level}/{self.provider}"
            os.makedirs(output_dir, exist_ok=True)
            # 将模型名称中的特殊字符替换为下划线
            safe_model_name = self.model.replace("/", "_").replace("-", "_")
            output_path = f"{output_dir}/{dataset_name}_{safe_model_name}.json"
        
        print(f"\n{'='*60}")
        print(f"开始评测模型: {self.model} ({self.provider})")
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
                    
                    # 获取模型生成的回答和工具调用
                    response_data = self._get_model_response(eval_messages)
                    
                    if not response_data:
                        print(f"    警告: 模型未生成回答")
                        generated_response = ""
                        tool_call_info = None
                    else:
                        generated_response = response_data.get('content', '')
                        tool_call_info = response_data.get('tool_call_info')
                    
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
            'model': self.model,
            'provider': self.provider,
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
    
    def _get_model_response(self, messages: List[Dict]) -> Optional[Dict]:
        """
        获取模型生成的回答和工具调用
        
        Args:
            messages: 对话历史
            
        Returns:
            Optional[Dict]: 包含content和tool_call_info的字典
        """
        response = None  # 预先声明，便于异常时打印

        def _extract_content(message: Any) -> Optional[str]:
            """优先返回content文本，兼容对象/字典/嵌套结构"""
            content = getattr(message, "content", None)
            if content:
                return content
            if isinstance(message, dict):
                content = message.get("content")
                if content:
                    return content
                inner = message.get("message")
                if isinstance(inner, dict):
                    inner_content = inner.get("content")
                    if inner_content:
                        return inner_content
            return None

        def _extract_tool_calls(message: Any) -> Optional[List]:
            """兼容对象/字典的tool_calls提取，安全处理不存在的情况"""
            try:
                tool_calls = getattr(message, 'tool_calls', None)
                if tool_calls is None and isinstance(message, dict):
                    tool_calls = message.get('tool_calls')
                # 如果 tool_calls 不存在或为空，返回 None
                if not tool_calls:
                    return None
                return tool_calls
            except (AttributeError, KeyError, TypeError):
                return None

        try:
            if self.provider == "qwen":
                response = dashscope.Generation.call(
                    api_key=self.api_key,
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    result_format='message',
                    enable_thinking=False
                )
                
                output = getattr(response, "output", None)
                if output is None and isinstance(response, dict):
                    output = response.get("output")

                choices = getattr(output, "choices", None) if output is not None else None
                if choices is None and isinstance(output, dict):
                    choices = output.get("choices")

                if choices:
                    first_choice = choices[0]
                    message = getattr(first_choice, "message", None)
                    if message is None and isinstance(first_choice, dict):
                        message = first_choice.get("message")

                    # 优先返回content（参考根据召回回答评测的实现）
                    content = _extract_content(message)
                    if content:
                        # 如果有content，再尝试提取tool_calls（可选）
                        tool_calls = _extract_tool_calls(message)
                        tool_call_info = None
                        if tool_calls:
                            tool_call_info = self._parse_tool_calls(tool_calls)
                        return {
                            'content': content,
                            'tool_call_info': tool_call_info
                        }
                    
                    # 仅在没有content时再尝试tool_calls（兼容旧逻辑）
                    tool_calls = _extract_tool_calls(message)
                    if tool_calls:
                        tool_call_info = self._parse_tool_calls(tool_calls)
                        # 尝试从tool_calls中提取arguments作为content
                        if tool_call_info:
                            return {
                                'content': '',
                                'tool_call_info': tool_call_info
                            }
                    
                    # 如果既没有content也没有tool_calls，返回空
                    return {
                        'content': '',
                        'tool_call_info': None
                    }
            else:  # openai
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=TEMPERATURE,
                    tools=tools
                )
                
                if response and response.choices:
                    message = response.choices[0].message

                    # 优先返回content（参考根据召回回答评测的实现）
                    content = _extract_content(message)
                    if content:
                        # 如果有content，再尝试提取tool_calls（可选）
                        tool_calls = _extract_tool_calls(message)
                        tool_call_info = None
                        if tool_calls:
                            # 转换为字典格式
                            tool_calls_dict = []
                            for tc in tool_calls:
                                if hasattr(tc, 'model_dump'):
                                    tool_calls_dict.append(tc.model_dump())
                                elif hasattr(tc, 'dict'):
                                    tool_calls_dict.append(tc.dict())
                                else:
                                    tool_calls_dict.append(tc)
                            tool_call_info = self._parse_tool_calls(tool_calls_dict)
                        return {
                            'content': content,
                            'tool_call_info': tool_call_info
                        }
                    
                    # 仅在没有content时再尝试tool_calls（兼容旧逻辑）
                    tool_calls = _extract_tool_calls(message)
                    if tool_calls:
                        # 转换为字典格式
                        tool_calls_dict = []
                        for tc in tool_calls:
                            if hasattr(tc, 'model_dump'):
                                tool_calls_dict.append(tc.model_dump())
                            elif hasattr(tc, 'dict'):
                                tool_calls_dict.append(tc.dict())
                            else:
                                tool_calls_dict.append(tc)
                        tool_call_info = self._parse_tool_calls(tool_calls_dict)
                        return {
                            'content': '',
                            'tool_call_info': tool_call_info
                        }
                    
                    # 如果既没有content也没有tool_calls，返回空
                    return {
                        'content': '',
                        'tool_call_info': None
                    }
        except Exception as e:
            print(f"获取模型回答时出错: {str(e)}")
            try:
                print("  原始响应：")
                print(response)
            except Exception:
                print("  原始响应打印失败")
            print(f"  异常类型: {type(e).__name__}")
        
        return None
    
    def _parse_tool_calls(self, tool_calls: List) -> Optional[Dict]:
        """
        从工具调用列表中提取update_knowledge_vector_tool的信息
        
        Args:
            tool_calls: 工具调用列表（可能为None或空列表）
            
        Returns:
            Optional[Dict]: 工具调用信息，包含name、index、value等
        """
        if not tool_calls:
            return None
        
        for tool_call in tool_calls:
            # 安全处理tool_call可能是对象或字典的情况
            if isinstance(tool_call, dict):
                func_info = tool_call.get('function', {})
            else:
                func_info = getattr(tool_call, 'function', {})
                if not func_info:
                    continue
                # 如果function是对象，尝试转换为字典
                if hasattr(func_info, 'model_dump'):
                    func_info = func_info.model_dump()
                elif hasattr(func_info, 'dict'):
                    func_info = func_info.dict()
                elif not isinstance(func_info, dict):
                    continue
            
            if func_info.get('name') == 'update_knowledge_vector_tool':
                arguments_str = func_info.get('arguments', '')
                try:
                    if isinstance(arguments_str, str):
                        arguments = json.loads(arguments_str)
                    else:
                        arguments = arguments_str
                    return {
                        'name': arguments.get('name'),
                        'index': arguments.get('index'),
                        'value': arguments.get('value')
                    }
                except:
                    pass
        return None
    
    
    def _save_results(self, output_path: str, output_data: Dict):
        """保存评测结果"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n评测结果已保存到: {output_path}")


def save_summary(results_summary: List[Dict], output_dir: str):
    """
    保存汇总结果到文件
    
    Args:
        results_summary: 结果汇总列表
        output_dir: 输出目录
    """
    summary_path = os.path.join(output_dir, "评测结果汇总.json")
    os.makedirs(output_dir, exist_ok=True)
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(results_summary, f, ensure_ascii=False, indent=2)
    return summary_path


def evaluate_all_models(
    dataset_path: str,
    level: str,
    models: List[Dict[str, str]] = None,
    output_dir: str = "./学会知识_result"
):
    """
    批量评测所有模型
    
    Args:
        dataset_path: 测试集路径
        level: 层级（M/U/C）
        models: 要评测的模型列表，如果为None则使用默认列表
        output_dir: 输出目录
    """
    if models is None:
        models = MODELS_TO_EVALUATE
    
    results_summary = []
    summary_path = os.path.join(output_dir, level, "评测结果汇总.json")
    
    print(f"\n{'='*60}")
    print(f"批量评测开始")
    print(f"测试集: {dataset_path}")
    print(f"层级: {level}")
    print(f"模型数量: {len(models)}")
    print(f"结果保存目录: {output_dir}")
    print(f"汇总文件: {summary_path}")
    print(f"{'='*60}\n")
    
    for i, model_config in enumerate(models, 1):
        provider = model_config["provider"]
        model = model_config["model"]
        
        print(f"\n{'#'*60}")
        print(f"评测进度: {i}/{len(models)}")
        print(f"模型: {model} ({provider})")
        print(f"{'#'*60}")
        
        try:
            evaluator = LearningEvaluator(
                provider=provider,
                model=model,
                api_key=None,  # 使用默认配置
                base_url=None
            )
            
            # 评测数据集（内部会自动保存结果）
            output_path = evaluator.evaluate_dataset(dataset_path, level)
            
            # 添加到汇总列表
            result_item = {
                "provider": provider,
                "model": model,
                "level": level,
                "output_path": output_path,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            results_summary.append(result_item)
            
            # 立即保存汇总结果（确保每个模型测试完成后都保存）
            save_summary(results_summary, os.path.join(output_dir, level))
            print(f"\n✓ 模型 {model} 评测完成，结果已保存")
            print(f"  - 详细结果: {output_path}")
            print(f"  - 汇总文件已更新: {summary_path}")
            
        except Exception as e:
            print(f"\n✗ 错误: 评测模型 {model} 时出错: {str(e)}")
            result_item = {
                "provider": provider,
                "model": model,
                "level": level,
                "error": str(e),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            results_summary.append(result_item)
            
            # 即使出错也保存汇总结果
            save_summary(results_summary, os.path.join(output_dir, level))
            print(f"  - 汇总文件已更新（包含错误信息）: {summary_path}")
        
        # 在模型之间添加延迟
        if i < len(models):
            print(f"\n等待 {REQUEST_DELAY_SECONDS * 2} 秒后继续下一个模型...")
            time.sleep(REQUEST_DELAY_SECONDS * 2)
    
    # 最终保存汇总结果（确保所有模型都完成后保存）
    final_summary_path = save_summary(results_summary, os.path.join(output_dir, level))
    
    # 打印汇总
    print(f"\n{'='*60}")
    print("评测汇总")
    print(f"{'='*60}")
    print(f"{'模型':<30} {'状态'}")
    print(f"{'-'*60}")
    for result in results_summary:
        model_name = result['model']
        if result.get('error'):
            status = f"✗ ({result.get('error', 'Unknown')})"
        else:
            status = "✓"
        print(f"{model_name:<30} {status}")
    
    print(f"\n最终汇总结果已保存到: {final_summary_path}")
    return results_summary


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='学会知识评测（批量API版本）')
    parser.add_argument('--dataset', type=str, required=True,
                        help='测试集路径')
    parser.add_argument('--level', type=str, required=True, choices=['M', 'U', 'C'],
                        help='层级: M, U 或 C')
    parser.add_argument('--models', type=str, nargs='+', default=None,
                        help='要评测的模型列表（格式: provider:model），如果不指定则使用默认列表')
    parser.add_argument('--output-dir', type=str, default='./学会知识_result',
                        help='输出目录')
    
    args = parser.parse_args()
    
    # 解析模型列表（如果提供）
    models = None
    if args.models:
        models = []
        for model_str in args.models:
            if ':' in model_str:
                provider, model = model_str.split(':', 1)
                models.append({"provider": provider, "model": model})
            else:
                # 默认使用qwen
                models.append({"provider": "qwen", "model": model_str})
    
    # 开始批量评测
    results = evaluate_all_models(
        dataset_path=args.dataset,
        level=args.level,
        models=models,
        output_dir=args.output_dir
    )
    
    print(f"\n所有评测完成！共评测 {len(results)} 个模型")


if __name__ == "__main__":
    main()

