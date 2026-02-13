"""
知识召回评测脚本（批量API版本）
支持评测多个API模型
"""
import json
import time
import os
import sys
import argparse
from typing import Optional, Dict, Any, List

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

# 使用统一的工具定义
tools = TOOLS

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


class KnowledgeRecallEvaluator:
    """知识召回评测器（API版本）"""
    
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
    
    def evaluate_dataset(self, dataset_path: str, output_path: Optional[str] = None):
        """
        评测数据集并保存结果
        
        Args:
            dataset_path: 测试集路径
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
            output_dir = f"./知识召回_result/{self.provider}"
            os.makedirs(output_dir, exist_ok=True)
            # 将模型名称中的特殊字符替换为下划线
            safe_model_name = self.model.replace("/", "_").replace("-", "_")
            output_path = f"{output_dir}/{dataset_name}_{safe_model_name}.json"
        
        print(f"\n{'='*60}")
        print(f"开始评测模型: {self.model} ({self.provider})")
        print(f"测试集: {dataset_path}")
        print(f"样本总数: {len(dataset)}")
        print(f"{'='*60}")
        
        # 评测每个样本
        correct_count = 0
        for i, (original_item, result_item) in enumerate(zip(dataset, self.evaluation_results), 1):
            print(f"\n处理样本 {i}/{len(dataset)}...")
            try:
                # 只保留到user消息，让模型自己调用工具
                messages = original_item['messages']
                # 只保留system和user消息，移除assistant和tool消息
                eval_messages = []
                for msg in messages:
                    if msg.get('role') in ['system', 'user']:
                        eval_messages.append(msg)
                
                # 获取API响应
                response = self._get_api_response(eval_messages)
                
                # 提取召回的知识点名称
                recall_node = self._extract_recall_node(response)
                result_item['recall_node'] = recall_node
                
                # 判断是否匹配
                target_node = result_item.get('node', 'N/A')
                is_match = recall_node == target_node if recall_node else False
                if is_match:
                    correct_count += 1
                result_item['is_match'] = is_match
                
                print(f"召回节点: {recall_node}")
                print(f"目标节点: {target_node}")
                print(f"匹配: {'✓' if is_match else '✗'}")
                
                time.sleep(REQUEST_DELAY_SECONDS)
                
            except Exception as e:
                print(f"评测样本 {i} 时出错: {str(e)}")
                result_item['error'] = str(e)
                result_item['recall_node'] = None
                result_item['is_match'] = False
        
        # 计算准确率
        accuracy = correct_count / len(dataset) if len(dataset) > 0 else 0
        print(f"\n{'='*60}")
        print(f"评测完成！")
        print(f"正确数: {correct_count}/{len(dataset)}")
        print(f"准确率: {accuracy:.2%}")
        print(f"{'='*60}")
        
        # 保存结果
        self._save_results(output_path)
        return output_path, accuracy
    
    def _get_api_response(self, messages):
        """获取API响应"""
        if self.provider == "qwen":
            response = dashscope.Generation.call(
                api_key=self.api_key,
                model=self.model,
                messages=messages,
                tools=tools,
                result_format='message',
                enable_thinking=False
            )
            return response
        else:  # openai
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=TEMPERATURE,
                tools=tools,
                tool_choice="auto"
            )
            return response
    
    def _extract_recall_node(self, response) -> Optional[str]:
        """从API响应中提取召回的知识点名称"""
        try:
            if self.provider == "qwen":
                if response and hasattr(response, 'output') and response.output and response.output.choices:
                    message = response.output.choices[0].message
                    # 兼容对象/字典两种结构，避免缺失字段报错
                    tool_calls = getattr(message, 'tool_calls', None)
                    if tool_calls is None and isinstance(message, dict):
                        tool_calls = message.get('tool_calls')
                    if tool_calls and len(tool_calls) > 0:
                        # 兼容dict和object取arguments
                        func = tool_calls[0].get("function") if isinstance(tool_calls[0], dict) else tool_calls[0].function
                        arguments = func.get("arguments") if isinstance(func, dict) else func.arguments
                        args = json.loads(arguments)
                        return args.get("name")
            else:  # openai
                if response and response.choices and response.choices[0].message:
                    tool_calls = response.choices[0].message.tool_calls
                    if tool_calls:
                        func = tool_calls[0].function
                        args = json.loads(func.arguments)
                        return args.get("name")
        except Exception as e:
            print(f"提取召回节点时出错: {str(e)}")
        
        return None
    
    def _save_results(self, output_path: str):
        """保存评测结果"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.evaluation_results, f, ensure_ascii=False, indent=2)
        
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
    models: List[Dict[str, str]] = None,
    output_dir: str = "./知识召回_result"
):
    """
    批量评测所有模型
    
    Args:
        dataset_path: 测试集路径
        models: 要评测的模型列表，如果为None则使用默认列表
        output_dir: 输出目录
    """
    if models is None:
        models = MODELS_TO_EVALUATE
    
    results_summary = []
    summary_path = os.path.join(output_dir, "评测结果汇总.json")
    
    print(f"\n{'='*60}")
    print(f"批量评测开始")
    print(f"测试集: {dataset_path}")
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
            evaluator = KnowledgeRecallEvaluator(
                provider=provider,
                model=model,
                api_key=None,  # 使用默认配置
                base_url=None
            )
            
            # 评测数据集（内部会自动保存结果）
            output_path, accuracy = evaluator.evaluate_dataset(dataset_path)
            
            # 添加到汇总列表
            result_item = {
                "provider": provider,
                "model": model,
                "accuracy": accuracy,
                "output_path": output_path,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            results_summary.append(result_item)
            
            # 立即保存汇总结果（确保每个模型测试完成后都保存）
            save_summary(results_summary, output_dir)
            print(f"\n✓ 模型 {model} 评测完成，结果已保存")
            print(f"  - 详细结果: {output_path}")
            print(f"  - 汇总文件已更新: {summary_path}")
            
        except Exception as e:
            print(f"\n✗ 错误: 评测模型 {model} 时出错: {str(e)}")
            result_item = {
                "provider": provider,
                "model": model,
                "accuracy": None,
                "error": str(e),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            results_summary.append(result_item)
            
            # 即使出错也保存汇总结果
            save_summary(results_summary, output_dir)
            print(f"  - 汇总文件已更新（包含错误信息）: {summary_path}")
        
        # 在模型之间添加延迟
        if i < len(models):
            print(f"\n等待 {REQUEST_DELAY_SECONDS * 2} 秒后继续下一个模型...")
            time.sleep(REQUEST_DELAY_SECONDS * 2)
    
    # 最终保存汇总结果（确保所有模型都完成后保存）
    final_summary_path = save_summary(results_summary, output_dir)
    
    # 打印汇总
    print(f"\n{'='*60}")
    print("评测汇总")
    print(f"{'='*60}")
    print(f"{'模型':<30} {'准确率':<15} {'状态'}")
    print(f"{'-'*60}")
    for result in results_summary:
        model_name = result['model']
        if result.get('accuracy') is not None:
            accuracy_str = f"{result['accuracy']:.2%}"
            status = "✓"
        else:
            accuracy_str = "N/A"
            status = f"✗ ({result.get('error', 'Unknown')})"
        print(f"{model_name:<30} {accuracy_str:<15} {status}")
    
    print(f"\n最终汇总结果已保存到: {final_summary_path}")
    return results_summary


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='知识召回评测（批量API版本）')
    parser.add_argument('--dataset', type=str, default='./test/知识召回测试集_C层.json',
                        help='测试集路径')
    parser.add_argument('--models', type=str, nargs='+', default=None,
                        help='要评测的模型列表（格式: provider:model），如果不指定则使用默认列表')
    parser.add_argument('--output-dir', type=str, default='./知识召回_result',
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
        models=models,
        output_dir=args.output_dir
    )
    
    print(f"\n所有评测完成！共评测 {len(results)} 个模型")


if __name__ == "__main__":
    main()

