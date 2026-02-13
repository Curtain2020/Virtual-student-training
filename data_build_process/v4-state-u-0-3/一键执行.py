#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v4-state-u-0-3 一键执行脚本
执行流程：
1. 1-知识召回阶段-u层: 生成知识召回数据
2. 1-老师第一轮讲解-u层: 生成老师第一轮讲解数据
3. 2-学生第一轮回应-u层: 生成学生第一轮回应数据
4. 3-老师第二轮讲解-u层: 生成老师第二轮讲解数据
5. 4-学生第二轮回应-u层: 生成学生第二轮回应数据
6. 5-老师第三轮讲解-u层: 生成老师第三轮讲解数据
7. 6-学生学会-u层: 生成学生学会数据
"""
import os
import sys
import subprocess
import time

def print_step(step_num, step_name):
    """打印步骤信息"""
    print("\n" + "="*60)
    print(f"步骤 {step_num}: {step_name}")
    print("="*60)

def run_script(script_path, description):
    """执行Python脚本"""
    print(f"\n正在执行: {description}")
    print(f"脚本路径: {script_path}")
    
    try:
        # 切换到脚本所在目录
        script_dir = os.path.dirname(os.path.abspath(script_path))
        script_name = os.path.basename(script_path)
        original_dir = os.getcwd()
        
        os.chdir(script_dir)
        
        # 执行脚本
        result = subprocess.run(
            [sys.executable, script_name],
            capture_output=False,
            text=True
        )
        
        os.chdir(original_dir)
        
        if result.returncode == 0:
            print(f"✓ {description} 执行成功")
            return True
        else:
            print(f"✗ {description} 执行失败，返回码: {result.returncode}")
            return False
            
    except Exception as e:
        print(f"✗ 执行 {description} 时发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def check_file_exists(file_path):
    """检查文件是否存在"""
    if os.path.exists(file_path):
        print(f"✓ 文件存在: {file_path}")
        return True
    else:
        print(f"✗ 文件不存在: {file_path}")
        return False

def main():
    """主函数"""
    print("\n" + "="*60)
    print(f"v4-state-c-0-1 一键执行脚本")
    print("="*60)
    
    # 获取当前脚本所在目录
    base_dir = os.path.dirname(os.path.abspath(__file__))
    result_data_dir = os.path.join(base_dir, "..", "result_data")
    
    # 步骤1: 1-知识召回阶段-u层
    print_step(1, "1-知识召回阶段-u层")
    script1 = os.path.join(base_dir, "1-知识召回阶段-u层", "generate_recall_u_status1_apply.py")
    if not run_script(script1, "生成知识召回数据"):
        print("\n执行失败，停止后续步骤")
        return False
    
    time.sleep(1)
    
    # 步骤2: 1-老师第一轮讲解-u层
    print_step(2, "1-老师第一轮讲解-u层")
    script2 = os.path.join(base_dir, "1-老师第一轮讲解-u层", "老师第一轮讲解.py")
    if not run_script(script2, "生成老师第一轮讲解数据"):
        print("\n执行失败，停止后续步骤")
        return False
    
    time.sleep(1)
    
    # 步骤3: 2-学生第一轮回应-u层
    print_step(3, "2-学生第一轮回应-u层")
    script3 = os.path.join(base_dir, "2-学生第一轮回应-u层", "学生第一轮回应.py")
    if not run_script(script3, "生成学生第一轮回应数据"):
        print("\n执行失败，停止后续步骤")
        return False
    
    time.sleep(1)
    
    # 步骤4: 3-老师第二轮讲解-u层
    print_step(4, "3-老师第二轮讲解-u层")
    script4 = os.path.join(base_dir, "3-老师第二轮讲解-u层", "老师第二轮讲解.py")
    if not run_script(script4, "生成老师第二轮讲解数据"):
        print("\n执行失败，停止后续步骤")
        return False
    
    time.sleep(1)
    
    # 步骤5: 4-学生第二轮回应-u层
    print_step(5, "4-学生第二轮回应-u层")
    script5 = os.path.join(base_dir, "4-学生第二轮回应-u层", "学生第二轮回应.py")
    if not run_script(script5, "生成学生第二轮回应数据"):
        print("\n执行失败，停止后续步骤")
        return False
    
    time.sleep(1)
    
    # 步骤6: 5-老师第三轮讲解-u层
    print_step(6, "5-老师第三轮讲解-u层")
    script6 = os.path.join(base_dir, "5-老师第三轮讲解-u层", "老师第三轮讲解.py")
    if not run_script(script6, "生成老师第三轮讲解数据"):
        print("\n执行失败，停止后续步骤")
        return False
    
    time.sleep(1)
    
    # 步骤7: 6-学生学会-u层
    print_step(7, "6-学生学会-u层")
    script7 = os.path.join(base_dir, "6-学生学会-u层", "学生学会.py")
    if not run_script(script7, "生成学生学会数据"):
        print("\n执行失败，停止后续步骤")
        return False
    
    time.sleep(1)
    
    # 检查最终输出文件
    output_final = os.path.join(result_data_dir, "v4-state-u-0-3.json")
    if not check_file_exists(output_final):
        print("\n最终输出文件不存在")
        return False
    
    # 完成
    print("\n" + "="*60)
    print("✓ 所有步骤执行完成！")
    print("="*60)
    print(f"\n最终输出文件:")
    print(f"  - {output_final}")
    print()
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
