#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
总控脚本：一键执行所有v4文件夹中的一键执行.py
按顺序执行所有v4数据构造流程
"""
import os
import sys
import subprocess
import time
from datetime import datetime


def find_all_v4_execute_scripts(base_dir):
    """
    查找所有v4文件夹中的一键执行.py脚本
    
    Returns:
        list: [(folder_name, script_path), ...] 按文件夹名称排序
    """
    v4_scripts = []
    
    # 查找所有v4-state-*文件夹
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path) and item.startswith('v4-state-'):
            script_path = os.path.join(item_path, '一键执行.py')
            if os.path.exists(script_path):
                v4_scripts.append((item, script_path))
    
    # 按文件夹名称排序，确保执行顺序一致
    v4_scripts.sort(key=lambda x: x[0])
    
    return v4_scripts


def execute_script(script_path, folder_name):
    """
    执行单个一键执行.py脚本
    
    Args:
        script_path: 脚本路径
        folder_name: 文件夹名称（用于显示）
    
    Returns:
        tuple: (success: bool, output: str, error: str)
    """
    print(f"\n{'='*80}")
    print(f"执行: {folder_name}")
    print(f"脚本路径: {script_path}")
    print(f"{'='*80}")
    
    try:
        # 切换到脚本所在目录
        script_dir = os.path.dirname(os.path.abspath(script_path))
        script_name = os.path.basename(script_path)
        original_dir = os.getcwd()
        
        os.chdir(script_dir)
        
        # 执行脚本
        result = subprocess.run(
            [sys.executable, script_name],
            capture_output=True,
            text=True,
            encoding='utf-8'
        )
        
        os.chdir(original_dir)
        
        # 返回结果
        success = result.returncode == 0
        output = result.stdout
        error = result.stderr
        
        return success, output, error
        
    except Exception as e:
        return False, "", str(e)


def main():
    """主函数"""
    # 获取当前脚本所在目录
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("\n" + "="*80)
    print("总控执行所有v4数据构造流程")
    print("="*80)
    print(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"工作目录: {base_dir}")
    print("="*80)
    
    # 查找所有v4脚本
    v4_scripts = find_all_v4_execute_scripts(base_dir)
    
    if not v4_scripts:
        print("\n✗ 未找到任何v4文件夹中的一键执行.py脚本")
        return False
    
    print(f"\n找到 {len(v4_scripts)} 个v4流程脚本：")
    for i, (folder_name, script_path) in enumerate(v4_scripts, 1):
        print(f"  {i}. {folder_name}")
    
    # 执行统计
    total_count = len(v4_scripts)
    success_count = 0
    failed_count = 0
    failed_folders = []
    
    # 执行结果记录
    results = []
    
    # 开始执行
    print(f"\n{'='*80}")
    print("开始执行所有v4流程...")
    print(f"{'='*80}")
    
    start_time = time.time()
    
    for i, (folder_name, script_path) in enumerate(v4_scripts, 1):
        print(f"\n[{i}/{total_count}] 正在执行: {folder_name}")
        
        # 执行脚本
        success, output, error = execute_script(script_path, folder_name)
        
        # 记录结果
        result_info = {
            'folder': folder_name,
            'script': script_path,
            'success': success,
            'output': output,
            'error': error
        }
        results.append(result_info)
        
        # 显示执行结果
        if success:
            print(f"✓ [{i}/{total_count}] {folder_name} 执行成功")
            success_count += 1
        else:
            print(f"✗ [{i}/{total_count}] {folder_name} 执行失败")
            failed_count += 1
            failed_folders.append(folder_name)
            # 显示错误信息
            if error:
                print(f"错误信息: {error[:200]}...")
            if output:
                print(f"输出信息: {output[-200:]}...")
        
        # 每个脚本执行后稍作停顿
        if i < total_count:
            time.sleep(1)
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # 输出总结
    print(f"\n{'='*80}")
    print("执行总结")
    print(f"{'='*80}")
    print(f"总流程数: {total_count}")
    print(f"成功: {success_count}")
    print(f"失败: {failed_count}")
    print(f"总耗时: {elapsed_time:.2f} 秒")
    
    if failed_folders:
        print(f"\n失败的流程:")
        for folder in failed_folders:
            print(f"  - {folder}")
    
    # 保存执行日志
    log_dir = os.path.join(base_dir, '执行日志')
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f'总控执行日志_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
    
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(f"总控执行所有v4数据构造流程\n")
        f.write(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{'='*80}\n\n")
        f.write(f"总流程数: {total_count}\n")
        f.write(f"成功: {success_count}\n")
        f.write(f"失败: {failed_count}\n")
        f.write(f"总耗时: {elapsed_time:.2f} 秒\n\n")
        
        for result in results:
            f.write(f"{'='*80}\n")
            f.write(f"流程: {result['folder']}\n")
            f.write(f"脚本: {result['script']}\n")
            f.write(f"结果: {'成功' if result['success'] else '失败'}\n")
            f.write(f"{'='*80}\n")
            if result['output']:
                f.write(f"输出:\n{result['output']}\n\n")
            if result['error']:
                f.write(f"错误:\n{result['error']}\n\n")
    
    print(f"\n执行日志已保存到: {log_file}")
    
    # 返回执行结果
    return failed_count == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

