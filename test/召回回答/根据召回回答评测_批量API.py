"""
python 根据召回回答评测_批量API.py --dataset ./test/根据召回回答测试集_M层.json --level M
python 根据召回回答评测_批量API.py --dataset ./test/根据召回回答测试集_U层.json --level U
python 根据召回回答评测_批量API.py --dataset ./test/根据召回回答测试集_C层.json --level C
根据召回回答准确率评测脚本（批量API版本）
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
    {"provider": "openai", "model": "gpt-4.1"},
    {"provider": "openai", "model": "gemini-2.5-pro"},
    {"provider": "openai", "model": "deepseek-v3"},
    {"provider": "qwen", "model": "qwen2.5-72b-instruct"},
    {"provider": "qwen", "model": "qwen3-32b"},
    {"provider": "qwen", "model": "qwen3-8b"},
    {"provider": "qwen", "model": "qwen3-1.7b"},
    {"provider": "qwen", "model": "qwen3-14b"},
    {"provider": "qwen", "model": "qwen3-4b"},
    {"provider": "qwen", "model": "qwen3-max"},
    {"provider": "qwen", "model": "qwen-max"},
]


class RecallAnswerEvaluator:
    """根据召回回答准确率评测器（API版本）"""
    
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
            output_dir = f"./根据召回回答_result/{level}/{self.provider}"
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
                # 提取对话历史（到tool消息为止）
                messages = original_item['messages']
                eval_messages = []
                for msg in messages:
                    role = msg.get('role')
                    if role in ['system', 'user', 'assistant', 'tool']:
                        # 如果是tool消息，添加后停止
                        eval_messages.append(msg)
                        if role == 'tool':
                            break
                
                # 打印本次调用的输入
                try:
                    _vprint("  模型输入：")
                    _vprint(json.dumps(eval_messages, ensure_ascii=False, indent=2))
                except Exception as dump_err:
                    _vprint(f"  模型输入打印失败: {dump_err}")
                
                # 获取模型生成的回答
                generated_response = self._get_model_response(eval_messages)
                
                if not generated_response:
                    print(f"  警告: 模型未生成回答")
                    generated_response = ""
                
                # 记录生成的回答（不进行评判）
                result_item['generated_response'] = generated_response
                result_item['test_time'] = datetime.now().isoformat()
                
                # 打印本次调用的输出
                print("  模型输出：")
                print(generated_response)
                
                time.sleep(REQUEST_DELAY_SECONDS)
                
            except Exception as e:
                print(f"评测样本 {i} 时出错: {str(e)}")
                result_item['error'] = str(e)
                result_item['generated_response'] = ''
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
    
    def _get_model_response(self, messages: List[Dict]) -> Optional[str]:
        """
        获取模型生成的回答
        
        Args:
            messages: 对话历史（到tool消息为止）
            
        Returns:
            Optional[str]: 模型生成的回答内容
        """
        response = None  # 预先声明，便于异常时打印

        def _extract_content(message: Any) -> Optional[str]:
            """优先返回content文本，兼容对象/字典/嵌套结构"""
            # 先尝试常规对象属性
            content = getattr(message, "content", None)
            if content:
                return content
            # 再尝试字典结构
            if isinstance(message, dict):
                content = message.get("content")
                if content:
                    return content
                # 兼容 {"message": {"content": ...}}
                inner = message.get("message")
                if isinstance(inner, dict):
                    inner_content = inner.get("content")
                    if inner_content:
                        return inner_content
            return None

        def _extract_tool_calls(message: Any) -> Optional[List]:
            """兼容对象/字典的tool_calls提取"""
            tool_calls = getattr(message, 'tool_calls', None)
            if tool_calls is None and isinstance(message, dict):
                tool_calls = message.get('tool_calls')
            return tool_calls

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
                    # 兼容对象/字典，获取首个message
                    first_choice = choices[0]
                    message = getattr(first_choice, "message", None)
                    if message is None and isinstance(first_choice, dict):
                        message = first_choice.get("message")

                    # 先返回content（本需求：不要toolcall的arguments）
                    content = _extract_content(message)
                    if content:
                        return content

                    # 仅在没有content时再尝试tool_calls（兼容旧逻辑）
                    tool_calls = _extract_tool_calls(message)
                    if tool_calls:
                        first_call = tool_calls[0]
                        func = first_call.get("function") if isinstance(first_call, dict) else getattr(first_call, "function", None)
                        if isinstance(func, dict):
                            return func.get("arguments")
                        if func is not None:
                            return getattr(func, "arguments", None)
            else:  # openai
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=TEMPERATURE,
                    tools=tools,
                    tool_choice="none"  # 禁止调用工具，直接生成回答
                )
                
                if response and response.choices:
                    message = response.choices[0].message

                    # 先返回content
                    content = _extract_content(message)
                    if content:
                        return content

                    # 再检查tool_calls（仅作为兜底）
                    tool_calls = _extract_tool_calls(message)
                    if tool_calls:
                        first_call = tool_calls[0]
                        func = getattr(first_call, "function", None)
                        arguments = getattr(func, "arguments", None) if func else None
                        return arguments
        except Exception as e:
            print(f"获取模型回答时出错: {str(e)}")
            # 尝试打印原始响应，便于排查
            try:
                print("  原始响应：")
                print(response)
            except Exception:
                print("  原始响应打印失败")
            # 进一步打印完整异常类型，便于定位问题
            print(f"  异常类型: {type(e).__name__}")
        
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
    output_dir: str = "./根据召回回答_result"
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
            evaluator = RecallAnswerEvaluator(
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
    parser = argparse.ArgumentParser(description='根据召回回答准确率评测（批量API版本）')
    parser.add_argument('--dataset', type=str, required=True,
                        help='测试集路径')
    parser.add_argument('--level', type=str, required=True, choices=['M', 'U', 'C'],
                        help='层级: M, U 或 C')
    parser.add_argument('--models', type=str, nargs='+', default=None,
                        help='要评测的模型列表（格式: provider:model），如果不指定则使用默认列表')
    parser.add_argument('--output-dir', type=str, default='./根据召回回答_result',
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

