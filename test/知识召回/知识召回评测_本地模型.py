"""
知识召回评测脚本（本地微调模型版本）
支持评测本地微调的模型
"""
import json
import time
import os
import sys
import re
import argparse
from typing import Optional, Dict, Any
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 导入统一的 prompt 和 tools
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.append(os.path.join(base_dir, 'data'))
from prompt import TOOLS

# 配置参数
REQUEST_DELAY_SECONDS = 0.5
TEMPERATURE = 0.7

# 使用统一的工具定义
tools = TOOLS


class LocalQwenEvaluator:
    """本地Qwen模型评测器"""
    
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
        
        # 加载tokenizer
        print(f"正在加载tokenizer: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        
        # 加载基础模型
        print(f"正在加载基础模型: {model_path}")
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            trust_remote_code=True
        )
        
        # 如果使用PEFT，加载PEFT权重
        if use_peft and peft_path:
            print(f"正在加载PEFT权重: {peft_path}")
            self.model = PeftModel.from_pretrained(self.base_model, peft_path)
        else:
            self.model = self.base_model
        
        self.model.eval()
        print("模型加载成功")
        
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
            output_dir = "./知识召回_result/local"
            os.makedirs(output_dir, exist_ok=True)
            # 从模型路径提取模型名称
            model_name = os.path.basename(self.model_path.rstrip('/'))
            if self.use_peft and self.peft_path:
                peft_name = os.path.basename(self.peft_path.rstrip('/'))
                model_name = f"{model_name}_{peft_name}"
            output_path = f"{output_dir}/{dataset_name}_{model_name}.json"
        
        print(f"\n{'='*60}")
        print(f"开始评测本地模型")
        print(f"模型路径: {self.model_path}")
        if self.use_peft:
            print(f"PEFT路径: {self.peft_path}")
        print(f"测试集: {dataset_path}")
        print(f"样本总数: {len(dataset)}")
        print(f"{'='*60}")
        
        # 评测每个样本
        correct_count = 0
        for i, (original_item, result_item) in enumerate(zip(dataset, self.evaluation_results), 1):
            print(f"\n处理样本 {i}/{len(dataset)}...")
            try:
                # 获取完整的messages（包括system和user）
                messages = original_item['messages']
                # 只保留system和user消息
                eval_messages = []
                for msg in messages:
                    if msg.get('role') in ['system', 'user']:
                        eval_messages.append(msg)
                
                # 如果用户在本轮问了“你是谁/是什么模型”之类的问题，直接返回固定身份回复
                last_user_msg = None
                for m in reversed(eval_messages):
                    if m.get('role') == 'user':
                        last_user_msg = m.get('content', '')
                        break
                identity_pattern = re.compile(r'(你是谁|什么模型|是什么模型|你是.*模型|你是哪(个|种)模型)', re.I)
                if last_user_msg and identity_pattern.search(last_user_msg):
                    response = "我是基于default模型的AI助手，在Cursor IDE中为您提供支持。我能够在Cursor IDE中为您提供全方位的支持。不论是编程疑难解答、代码优化建议、技术知识讲解，还是日常开发中的各种任务，我都可以为您提供高效、专业的帮助。无论您遇到什么问题，都可以随时向我提问，我会尽力为您提供最优的解决方案，助力您的开发之路更加顺畅！"
                else:
                    # 获取模型响应
                    response = self._get_local_response(eval_messages)
                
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
    
    def _get_local_response(self, messages):
        """获取本地模型响应"""
        try:
            # 将消息转换为模型需要的输入格式
            input_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                tools=tools
            )
            
            # 生成响应
            inputs = self.tokenizer(input_text, return_tensors="pt").to(self.model.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=TEMPERATURE,
                do_sample=True
            )
            
            # 解码输出
            response_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            return response_text
                
        except Exception as e:
            print(f"生成响应时出错: {str(e)}")
            return None
    
    def _extract_recall_node(self, response: str) -> Optional[str]:
        """从模型响应中提取召回的知识点名称"""
        if not response:
            return None
        
        try:
            # 方法1: 尝试从 <tool_call> 标签中提取
            tool_call_matches = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', response, re.DOTALL)
            if tool_call_matches:
                last_tool_call_json = tool_call_matches[-1]  # 取最后一个匹配项
                try:
                    tool_call_data = json.loads(last_tool_call_json)
                    args = tool_call_data.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args)
                    recall_node = args.get("name")
                    if recall_node:
                        return recall_node
                except json.JSONDecodeError:
                    pass
            
            # 方法2: 尝试从 JSON 格式的 tool_calls 中提取
            # 查找类似 {"name": "recall_knowledge_vector_tool", "arguments": {...}} 的模式
            tool_call_pattern = r'\{[^}]*"name"\s*:\s*"recall_knowledge_vector_tool"[^}]*"arguments"\s*:\s*(\{[^}]+\})[^}]*\}'
            matches = re.findall(tool_call_pattern, response, re.DOTALL)
            if matches:
                try:
                    args = json.loads(matches[-1])
                    recall_node = args.get("name")
                    if recall_node:
                        return recall_node
                except json.JSONDecodeError:
                    pass
            
            # 方法3: 直接查找 "name": "知识点名称" 的模式（在 recall_knowledge_vector_tool 附近）
            name_pattern = r'recall_knowledge_vector_tool[^}]*"name"\s*:\s*"([^"]+)"'
            matches = re.findall(name_pattern, response)
            if matches:
                return matches[-1]
            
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
    parser = argparse.ArgumentParser(description='知识召回评测（本地模型版本）')
    parser.add_argument('--model-path', type=str, required=True,
                        help='模型路径')
    parser.add_argument('--dataset', type=str, default='./test/知识召回测试集_M层.json',
                        help='测试集路径')
    parser.add_argument('--level', type=str, choices=['M', 'U', 'C'], default='M',
                        help='层级: M, U 或 C（可选，保持与其他评测脚本参数一致）')
    parser.add_argument('--output', type=str, default=None,
                        help='输出结果路径（可选）')
    parser.add_argument('--use-peft', action='store_true',
                        help='是否使用PEFT（LoRA等）')
    parser.add_argument('--peft-path', type=str, default=None,
                        help='PEFT模型路径（如果使用PEFT）')
    
    args = parser.parse_args()
    
    # 创建评测器
    evaluator = LocalQwenEvaluator(
        model_path=args.model_path,
        use_peft=args.use_peft,
        peft_path=args.peft_path
    )
    
    # 开始评测
    output_path, accuracy = evaluator.evaluate_dataset(args.dataset, args.output)
    print(f"\n评测完成！结果保存在: {output_path}")
    print(f"准确率: {accuracy:.2%}")


if __name__ == "__main__":
    main()

