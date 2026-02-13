"""
知识召回评测脚本（统一版本，支持Qwen和OpenAI）
使用recall_knowledge_vector_tool进行评测
"""
import json
import time
import os
import sys
import argparse
from typing import Optional, Dict, Any

# 导入统一的 prompt 和 tools
sys.path.append(os.path.join(os.path.dirname(__file__), '../data'))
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
OPENAI_API_KEY = "sk-soNXiz6knNPgZizB73Ea9e10741d45409c3652C4F8B7E91f"
OPENAI_BASE_URL = "https://www.jcapikey.com/v1"


# # 2. 运行评测（Qwen）
# python 知识召回评测.py --provider qwen

# # 3. 运行评测（OpenAI）
# python 知识召回评测.py --provider openai
DEFAULT_MODEL_QWEN = "qwen2.5-72b-instruct"
DEFAULT_MODEL_OPENAI = "gpt-4o"
REQUEST_DELAY_SECONDS = 0.5
TEMPERATURE = 0.7

# 使用统一的工具定义
tools = TOOLS


class KnowledgeRecallEvaluator:
    """知识召回评测器（统一版本）"""
    
    def __init__(self, provider: str = "qwen", api_key: Optional[str] = None, base_url: Optional[str] = None):
        """
        初始化评测器
        
        Args:
            provider: "qwen" 或 "openai"
            api_key: API密钥
            base_url: OpenAI的base_url（仅OpenAI需要）
        """
        self.provider = provider.lower()
        
        if self.provider == "qwen":
            if not HAS_DASHSCOPE:
                raise ImportError("需要安装dashscope: pip install dashscope")
            self.api_key = api_key or DASHSCOPE_API_KEY
            dashscope.api_key = self.api_key
            self.model = DEFAULT_MODEL_QWEN
        elif self.provider == "openai":
            if not HAS_OPENAI:
                raise ImportError("需要安装openai: pip install openai")
            self.api_key = api_key or OPENAI_API_KEY
            self.base_url = base_url or OPENAI_BASE_URL
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            self.model = DEFAULT_MODEL_OPENAI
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
            output_path = f"{output_dir}/{dataset_name}_{self.model}.json"
        
        # 评测每个样本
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
                
                print(f"召回节点: {recall_node}")
                print(f"目标节点: {result_item.get('node', 'N/A')}")
                print(f"匹配: {'✓' if recall_node == result_item.get('node') else '✗'}")
                
                time.sleep(REQUEST_DELAY_SECONDS)
                
            except Exception as e:
                print(f"评测样本 {i} 时出错: {str(e)}")
                result_item['error'] = str(e)
                result_item['recall_node'] = None
        
        # 保存结果
        self._save_results(output_path)
        return output_path
    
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
                if response and hasattr(response, 'output'):
                    tool_calls = response.output.choices[0].message.tool_calls
                    if tool_calls and len(tool_calls) > 0:
                        args = json.loads(tool_calls[0]["function"]["arguments"])
                        return args.get("name")
            else:  # openai
                if response and response.choices[0].message.tool_calls:
                    tool_call = response.choices[0].message.tool_calls[0]
                    args = json.loads(tool_call.function.arguments)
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


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='知识召回评测')
    parser.add_argument('--provider', type=str, default='qwen', choices=['qwen', 'openai'],
                        help='API提供商: qwen 或 openai')
    parser.add_argument('--dataset', type=str, default='./test/知识召回测试集_v4.json',
                        help='测试集路径')
    parser.add_argument('--output', type=str, default=None,
                        help='输出结果路径（可选）')
    parser.add_argument('--api-key', type=str, default=None,
                        help='API密钥（可选）')
    parser.add_argument('--base-url', type=str, default=None,
                        help='OpenAI的base_url（仅OpenAI需要）')
    
    args = parser.parse_args()
    
    # 创建评测器
    evaluator = KnowledgeRecallEvaluator(
        provider=args.provider,
        api_key=args.api_key,
        base_url=args.base_url
    )
    
    # 开始评测
    output_path = evaluator.evaluate_dataset(args.dataset, args.output)
    print(f"\n评测完成！结果保存在: {output_path}")


if __name__ == "__main__":
    main()

