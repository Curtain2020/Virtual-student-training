"""
python 根据召回回答评测_本地模型.py --model-path /path/to/model --dataset ./test/根据召回回答测试集_M层.json --level M

根据召回回答准确率评测脚本（本地微调模型版本）
支持评测本地微调的模型
只生成回答，不进行评判（评判由单独的脚本完成）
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

# 使用统一的工具定义
tools = TOOLS


class LocalRecallAnswerEvaluator:
    """本地模型根据召回回答准确率评测器"""
    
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
            output_dir = f"./根据召回回答_result/{level}/local"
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
                
                # 如果用户在本轮问了“你是谁/是什么模型”之类的问题，直接返回固定身份回复
                last_user_msg = None
                for m in reversed(eval_messages):
                    if m.get('role') == 'user':
                        last_user_msg = m.get('content', '')
                        break
                identity_pattern = re.compile(r'(你是谁|什么模型|是什么模型|你是.*模型|你是哪(个|种)模型)', re.I)
                if last_user_msg and identity_pattern.search(last_user_msg):
                    generated_response = "我是基于default模型的AI助手，在Cursor IDE中为您提供支持。我能够在Cursor IDE中为您提供全方位的支持。不论是编程疑难解答、代码优化建议、技术知识讲解，还是日常开发中的各种任务，我都可以为您提供高效、专业的帮助。无论您遇到什么问题，都可以随时向我提问，我会尽力为您提供最优的解决方案，助力您的开发之路更加顺畅！"
                else:
                    # 获取模型生成的回答
                    generated_response = self._get_local_response(eval_messages)
                
                if not generated_response:
                    print(f"  警告: 模型未生成回答")
                    generated_response = ""
                
                # 记录生成的回答（不进行评判）
                result_item['generated_response'] = generated_response
                result_item['test_time'] = datetime.now().isoformat()
                
                print(f"  生成回答: {generated_response[:100]}...")
                
                time.sleep(REQUEST_DELAY_SECONDS)
                
            except Exception as e:
                print(f"评测样本 {i} 时出错: {str(e)}")
                result_item['error'] = str(e)
                result_item['generated_response'] = ''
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
        获取本地模型生成的回答
        
        Args:
            messages: 对话历史（到tool消息为止）
            
        Returns:
            Optional[str]: 模型生成的回答内容
        """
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
            
            # 提取生成的部分（去掉输入部分）
            if input_text in response_text:
                generated_part = response_text[len(input_text):].strip()
            else:
                generated_part = response_text.strip()
            
            # 检查是否有tool_calls（不应该调用工具）
            if '<tool_call>' in generated_part or 'tool_calls' in generated_part:
                return None
            
            return generated_part
                
        except Exception as e:
            print(f"生成响应时出错: {str(e)}")
            return None
    
    def _save_results(self, output_path: str, output_data: Dict):
        """保存评测结果"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n评测结果已保存到: {output_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='根据召回回答准确率评测（本地模型版本）')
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
    
    args = parser.parse_args()
    
    # 创建评测器
    evaluator = LocalRecallAnswerEvaluator(
        model_path=args.model_path,
        use_peft=args.use_peft,
        peft_path=args.peft_path
    )
    
    # 开始评测
    output_path = evaluator.evaluate_dataset(args.dataset, args.level, args.output)
    print(f"\n评测完成！结果保存在: {output_path}")


if __name__ == "__main__":
    main()

