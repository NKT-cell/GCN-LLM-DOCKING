#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Windows批量分子对接脚本
功能：
1. 批量将pdb文件转换为pdbqt文件
2. 批量运行Vina分子对接

重要提示：
- 此脚本需要使用Python 3运行（推荐Python 3.6+）
- 脚本会自动使用MGLTools自带的Python 2解释器来调用prepare_ligand4.py
- 如果自动检测失败，请手动设置PYTHON_PATH变量
"""

import os
import glob
import subprocess
import sys
import shutil
import re
from pathlib import Path

# 检查Python版本（此脚本需要Python 3）
if sys.version_info < (3, 6):
    print("=" * 60)
    print("错误: 此脚本需要Python 3.6或更高版本")
    print("当前Python版本: {}".format(sys.version))
    print("=" * 60)
    print("\n请使用Python 3运行此脚本:")
    print("  python3 batch_docking_windows.py")
    print("或者:")
    print("  py -3 batch_docking_windows.py")
    print("\n注意: 脚本会自动使用MGLTools自带的Python 2来调用prepare_ligand4.py")
    sys.exit(1)

# ========== 配置区域 - 请根据实际安装路径修改 ==========
# MGLTools的prepare_ligand4.py路径
PREPARE_LIGAND_PATH = r"C:\Program Files (x86)\MGLTools-1.5.7\Lib\site-packages\AutoDockTools\Utilities24\prepare_ligand4.py"

# Vina可执行文件路径
VINA_PATH = r"D:\MDD\MMD\vina\vina_1.2.7_win.exe"

# 配置文件路径
CONFIG_FILE = "config.txt"

# Python解释器路径（用于运行prepare_ligand4.py，需要Python 2）
# 如果为空字符串，将自动检测MGLTools自带的Python 2解释器
# 注意：此脚本本身需要用Python 3运行，但调用prepare_ligand4.py时会使用这里指定的Python 2
PYTHON_PATH = ""
# =====================================================


def find_mgltools_python():
    """
    自动查找MGLTools自带的Python解释器（Python 2）
    通常在MGLTools安装目录的根目录
    """
    # 从PREPARE_LIGAND_PATH推断MGLTools安装目录
    if os.path.exists(PREPARE_LIGAND_PATH):
        # PREPARE_LIGAND_PATH示例: C:\Program Files (x86)\MGLTools-1.5.7\Lib\site-packages\AutoDockTools\Utilities24\prepare_ligand4.py
        # 需要向上4级目录到达MGLTools根目录
        mgltools_dir = PREPARE_LIGAND_PATH
        for _ in range(4):
            mgltools_dir = os.path.dirname(mgltools_dir)
        
        # 尝试常见的Python解释器位置
        possible_paths = [
            os.path.join(mgltools_dir, "python.exe"),
            os.path.join(mgltools_dir, "bin", "python.exe"),
            os.path.join(mgltools_dir, "Python27", "python.exe"),
        ]
        
        for py_path in possible_paths:
            if os.path.exists(py_path):
                return py_path
    
    # 如果从PREPARE_LIGAND_PATH推断失败，尝试常见安装位置
    common_mgltools_paths = [
        r"C:\Program Files (x86)\MGLTools-1.5.7",
        r"C:\Program Files\MGLTools-1.5.7",
        r"C:\MGLTools-1.5.7",
        r"D:\MGLTools-1.5.7",
    ]
    
    for mgltools_dir in common_mgltools_paths:
        if os.path.exists(mgltools_dir):
            possible_paths = [
                os.path.join(mgltools_dir, "python.exe"),
                os.path.join(mgltools_dir, "bin", "python.exe"),
                os.path.join(mgltools_dir, "Python27", "python.exe"),
            ]
            for py_path in possible_paths:
                if os.path.exists(py_path):
                    return py_path
    
    return None


def get_python_path():
    """
    获取用于运行prepare_ligand4.py的Python解释器路径
    优先使用MGLTools自带的Python 2解释器
    """
    if PYTHON_PATH:
        # 如果用户已指定，使用用户指定的路径
        return PYTHON_PATH
    
    # 尝试自动检测MGLTools的Python解释器
    mgltools_python = find_mgltools_python()
    if mgltools_python:
        return mgltools_python
    
    # 如果找不到，返回None，后续会提示用户
    return None


def convert_pdb_to_pdbqt(pdb_file, output_dir=None):
    """
    将pdb文件转换为pdbqt文件（使用MGLTools的prepare_ligand4.py）
    
    Args:
        pdb_file: pdb文件路径
        output_dir: 输出目录（如果为None，则输出到同目录）
    
    Returns:
        成功返回pdbqt文件路径，失败返回None
    """
    if not os.path.exists(pdb_file):
        print(f"错误: 文件不存在 {pdb_file}")
        return None
    
    if not os.path.exists(PREPARE_LIGAND_PATH):
        print(f"错误: prepare_ligand4.py不存在，请检查路径: {PREPARE_LIGAND_PATH}")
        return None
    
    base_name = os.path.splitext(os.path.basename(pdb_file))[0]
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        pdbqt_file = os.path.join(output_dir, f"{base_name}.pdbqt")
    else:
        pdbqt_file = os.path.splitext(pdb_file)[0] + ".pdbqt"
    
    # 获取用于运行prepare_ligand4.py的Python解释器（必须是Python 2）
    python_cmd = get_python_path()
    if not python_cmd:
        print(f"错误: 无法找到MGLTools的Python解释器")
        print(f"请手动设置PYTHON_PATH变量为MGLTools的python.exe路径")
        print(f"例如: C:\\Program Files (x86)\\MGLTools-1.5.7\\python.exe")
        return None
    
    # 获取文件所在目录和文件名
    pdb_dir = os.path.dirname(os.path.abspath(pdb_file))
    pdb_filename = os.path.basename(pdb_file)
    pdbqt_filename = os.path.basename(pdbqt_file)
    
    try:
        # 在文件所在目录运行prepare_ligand4.py（使用cwd参数）
        cmd = [
            python_cmd,
            PREPARE_LIGAND_PATH,
            "-l", pdb_filename,  # 使用文件名而不是完整路径
            "-o", pdbqt_filename  # 使用文件名而不是完整路径
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            encoding='utf-8',
            errors='ignore',
            cwd=pdb_dir  # 在文件所在目录运行
        )
        
        # 检查输出文件是否生成（使用完整路径）
        output_pdbqt = os.path.join(pdb_dir, pdbqt_filename)
        if os.path.exists(output_pdbqt):
            print(f"✓ 成功转换: {pdb_file} -> {output_pdbqt}")
            return output_pdbqt
        else:
            print(f"✗ 转换失败: {pdb_file}")
            return None
            
    except subprocess.CalledProcessError as e:
        # 检查是否是文件格式问题
        error_msg = ""
        if e.stderr:
            error_msg = e.stderr
        if e.stdout:
            error_msg += e.stdout if not error_msg else "\n" + e.stdout
        
        # 判断错误类型
        if "doesn't contain" in error_msg or "doesn't have" in error_msg or "can't read" in error_msg.lower():
            print(f"⚠ 跳过无效文件: {os.path.basename(pdb_file)} (文件格式无效或为空)")
            return "invalid_format"
        else:
            print(f"✗ 转换错误: {pdb_file}")
            if error_msg:
                # 只显示错误的关键部分
                error_lines = error_msg.split('\n')
                key_errors = [line for line in error_lines if 'Error' in line or 'Traceback' in line or 'doesn\'t' in line]
                if key_errors:
                    print(f"  错误: {key_errors[0][:100]}")
            return None


def batch_convert_pdb(pdb_dir=".", output_dir=None):
    """
    批量转换pdb文件为pdbqt文件
    
    Args:
        pdb_dir: pdb文件所在目录
        output_dir: 输出目录（如果为None，则输出到同目录）
    """
    # 确保目录路径是绝对路径
    pdb_dir = os.path.abspath(pdb_dir)
    
    if not os.path.exists(pdb_dir):
        print(f"错误: 目录不存在 {pdb_dir}")
        return
    
    # 搜索当前目录和子目录中的pdb文件（支持大小写）
    # 使用os.walk()更可靠，适用于所有Python版本
    pdb_files = []
    for root, dirs, files in os.walk(pdb_dir):
        for file in files:
            file_lower = file.lower()
            if file_lower.endswith('.pdb'):
                pdb_files.append(os.path.join(root, file))
    # 排序
    pdb_files.sort()
    
    if not pdb_files:
        print(f"未找到pdb文件在目录: {pdb_dir}")
        # 添加诊断信息：显示目录中实际有哪些文件
        try:
            all_files = []
            for root, dirs, files in os.walk(pdb_dir):
                for file in files:
                    rel_path = os.path.relpath(os.path.join(root, file), pdb_dir)
                    all_files.append(rel_path)
            
            if all_files:
                print(f"\n目录中实际包含的文件（前20个）:")
                for i, file in enumerate(all_files[:20], 1):
                    print(f"  {i}. {file}")
                if len(all_files) > 20:
                    print(f"  ... 还有 {len(all_files) - 20} 个文件")
                
                # 统计文件扩展名
                extensions = {}
                for file in all_files:
                    ext = os.path.splitext(file)[1].lower()
                    extensions[ext] = extensions.get(ext, 0) + 1
                
                if extensions:
                    print(f"\n文件扩展名统计:")
                    for ext, count in sorted(extensions.items(), key=lambda x: x[1], reverse=True):
                        print(f"  {ext or '(无扩展名)'}: {count} 个文件")
        except Exception as e:
            print(f"  无法列出目录内容: {str(e)}")
        return
    
    # 获取并显示使用的Python解释器
    python_cmd = get_python_path()
    if not python_cmd:
        print(f"错误: 无法找到MGLTools的Python解释器")
        print(f"请手动设置PYTHON_PATH变量为MGLTools的python.exe路径")
        return
    
    print(f"工作目录: {pdb_dir}")
    print(f"使用的Python解释器: {python_cmd}")
    print(f"找到 {len(pdb_files)} 个pdb文件，开始转换...")
    print("-" * 60)
    
    success_count = 0
    invalid_count = 0
    error_count = 0
    
    for pdb_file in pdb_files:
        result = convert_pdb_to_pdbqt(pdb_file, output_dir)
        if result:
            if result == "invalid_format":
                invalid_count += 1
            else:
                success_count += 1
        else:
            error_count += 1
    
    print("-" * 60)
    print(f"转换完成:")
    print(f"  ✓ 成功: {success_count} 个文件")
    if invalid_count > 0:
        print(f"  ⚠ 跳过无效文件: {invalid_count} 个 (格式无效或为空)")
    if error_count > 0:
        print(f"  ✗ 转换失败: {error_count} 个文件")
    print(f"  总计: {len(pdb_files)} 个文件")


def validate_and_fix_config_file(config_file, work_dir):
    """
    验证并修复配置文件中的参数
    
    Args:
        config_file: 配置文件路径
        work_dir: 工作目录
    
    Returns:
        修复后的配置文件路径（如果需要修复，会创建临时文件）
    """
    if not os.path.exists(config_file):
        return config_file
    
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except Exception as e:
        print(f"警告: 无法读取配置文件 {config_file}: {e}")
        return config_file
    
    # 需要修复的参数
    needs_fix = False
    fixed_lines = []
    
    # 参数验证规则（只修复基本参数）
    param_rules = {
        'exhaustiveness': {
            'type': int,
            'min': 1,
            'max': 100,
            'default': 8
        },
        'num_modes': {
            'type': int,
            'min': 1,
            'max': 20,
            'default': 9
        },
        'energy_range': {
            'type': float,
            'min': 0,
            'max': 100,
            'default': 3.0
        }
    }
    
    for i, line in enumerate(lines):
        line_stripped = line.strip()
        original_line = line
        
        # 跳过空行和注释行
        if not line_stripped or line_stripped.startswith('#'):
            fixed_lines.append(original_line)
            continue
        
        # 检查每个需要验证的参数
        for param_name, rules in param_rules.items():
            if line_stripped.lower().startswith(param_name.lower()):
                # 提取参数值
                if '=' in line_stripped:
                    param_value_str = line_stripped.split('=', 1)[1].strip()
                    param_value_str = param_value_str.strip('"').strip("'")
                    
                    # 检查是否为空值
                    if not param_value_str:
                        print(f"警告: 配置文件中的 {param_name} 参数值为空")
                        print(f"  已自动修复为默认值: {param_name} = {rules['default']}")
                        fixed_lines.append(f"{param_name} = {rules['default']}\n")
                        needs_fix = True
                        break
                    
                    try:
                        # 尝试转换类型
                        if rules['type'] == int:
                            param_value = int(float(param_value_str))  # 先转float再转int，处理"8.0"这种情况
                        else:
                            param_value = float(param_value_str)
                        
                        # 验证范围
                        if param_value < rules['min'] or param_value > rules['max']:
                            print(f"警告: 配置文件中的 {param_name} = {param_value} 超出有效范围 [{rules['min']}, {rules['max']}]")
                            print(f"  已自动修复为默认值: {param_name} = {rules['default']}")
                            fixed_lines.append(f"{param_name} = {rules['default']}\n")
                            needs_fix = True
                        else:
                            fixed_lines.append(original_line)
                    except (ValueError, TypeError):
                        # 无法解析，使用默认值
                        print(f"警告: 配置文件中的 {param_name} 参数值无效: '{param_value_str}'")
                        print(f"  已自动修复为默认值: {param_name} = {rules['default']}")
                        fixed_lines.append(f"{param_name} = {rules['default']}\n")
                        needs_fix = True
                    break
                else:
                    fixed_lines.append(original_line)
                break
        else:
            # 不是需要验证的参数，保持原样
            fixed_lines.append(original_line)
    
    # 如果需要修复，创建临时配置文件
    if needs_fix:
        temp_config = os.path.join(work_dir, "temp_config_fixed.txt")
        with open(temp_config, 'w', encoding='utf-8') as f:
            f.writelines(fixed_lines)
        print(f"已创建修复后的配置文件: {temp_config}")
        return temp_config
    
    return config_file


def prepare_config_file(config_file, work_dir):
    """
    准备配置文件，确保受体文件路径正确，并验证参数
    
    Args:
        config_file: 原始配置文件路径
        work_dir: 工作目录（pdbqt文件所在目录）
    
    Returns:
        处理后的配置文件路径（如果需要在工作目录创建临时配置文件）
    """
    if not os.path.exists(config_file):
        return config_file
    
    # 首先验证和修复参数
    config_file = validate_and_fix_config_file(config_file, work_dir)
    
    config_dir = os.path.dirname(config_file)
    
    # 读取配置文件内容
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except Exception as e:
        print(f"警告: 无法读取配置文件 {config_file}: {e}")
        return config_file
    
    # 解析配置文件，查找受体文件路径
    receptor_path = None
    receptor_line_index = -1
    
    for i, line in enumerate(lines):
        line_stripped = line.strip()
        # 跳过空行和注释行
        if not line_stripped or line_stripped.startswith('#'):
            continue
        # 查找 receptor = 行（支持多种格式：receptor =, receptor=, receptor 等）
        if line_stripped.lower().startswith('receptor'):
            # 提取受体文件路径
            if '=' in line_stripped:
                receptor_path = line_stripped.split('=', 1)[1].strip()
                # 移除可能的引号
                receptor_path = receptor_path.strip('"').strip("'")
                receptor_line_index = i
                break
    
    if not receptor_path:
        # 如果找不到receptor参数，返回原配置文件
        return config_file
    
    # 如果受体路径是绝对路径，检查文件是否存在
    if os.path.isabs(receptor_path):
        if os.path.exists(receptor_path):
            return config_file
        else:
            print(f"警告: 受体文件不存在: {receptor_path}")
            return config_file
    
    # 如果受体路径是相对路径，尝试多个位置
    # 1. 相对于配置文件所在目录
    receptor_abs_path = os.path.join(config_dir, receptor_path)
    if os.path.exists(receptor_abs_path):
        # 受体文件在配置文件目录，需要复制到工作目录或创建临时配置文件
        receptor_in_work_dir = os.path.join(work_dir, os.path.basename(receptor_path))
        if not os.path.exists(receptor_in_work_dir):
            try:
                shutil.copy2(receptor_abs_path, receptor_in_work_dir)
                print(f"已复制受体文件到工作目录: {os.path.basename(receptor_path)}")
            except Exception as e:
                print(f"警告: 无法复制受体文件: {e}")
        
        # 在工作目录创建临时配置文件，使用相对路径（因为已经在工作目录）
        # 如果已经有修复后的配置文件，使用修复后的配置文件名
        if "temp_config_fixed.txt" in config_file:
            temp_config = os.path.join(work_dir, "temp_config_fixed.txt")
        else:
            temp_config = os.path.join(work_dir, "temp_config.txt")
        
        with open(temp_config, 'w', encoding='utf-8') as f:
            for i, line in enumerate(lines):
                if i == receptor_line_index:
                    # 使用相对于工作目录的路径
                    f.write(f"receptor = {os.path.basename(receptor_path)}\n")
                else:
                    f.write(line)
        return temp_config
    
    # 2. 相对于工作目录
    receptor_in_work_dir = os.path.join(work_dir, receptor_path)
    if os.path.exists(receptor_in_work_dir):
        return config_file
    
    # 3. 如果都找不到，尝试直接在工作目录查找
    receptor_name = os.path.basename(receptor_path)
    receptor_in_work_dir = os.path.join(work_dir, receptor_name)
    if os.path.exists(receptor_in_work_dir):
        # 在工作目录创建临时配置文件
        # 如果已经有修复后的配置文件，使用修复后的配置文件名
        if "temp_config_fixed.txt" in config_file:
            temp_config = os.path.join(work_dir, "temp_config_fixed.txt")
        else:
            temp_config = os.path.join(work_dir, "temp_config.txt")
        
        with open(temp_config, 'w', encoding='utf-8') as f:
            for i, line in enumerate(lines):
                if i == receptor_line_index:
                    f.write(f"receptor = {receptor_name}\n")
                else:
                    f.write(line)
        return temp_config
    
    # 如果都找不到，返回原配置文件（让Vina自己报错）
    print(f"警告: 无法找到受体文件: {receptor_path}")
    print(f"  已尝试: {receptor_abs_path}")
    print(f"  已尝试: {receptor_in_work_dir}")
    return config_file


def split_poses_to_individual_files(pdbqt_file, output_dir):
    """
    将包含多个构象的pdbqt文件分离成独立的文件，并生成亲和力表格
    
    Args:
        pdbqt_file: 包含多个构象的pdbqt文件路径
        output_dir: 输出目录
    
    Returns:
        (分离的文件列表, 亲和力列表) - 每个文件对应一个构象
    """
    if not os.path.exists(pdbqt_file):
        return [], []
    
    base_name = os.path.splitext(os.path.basename(pdbqt_file))[0]
    separated_files = []
    affinities = []
    
    try:
        with open(pdbqt_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 首先提取所有亲和力信息（通常在REMARK行中，可能在MODEL之前）
        # Vina输出格式可能在不同位置，尝试多种格式
        affinity_pattern = r'REMARK\s+VINA\s+RESULT:\s+(-?\d+\.\d+)'
        all_affinity_matches = re.findall(affinity_pattern, content)
        
        # 使用正则表达式分割MODEL
        # 匹配 MODEL ... ENDMDL 块（包括前面的REMARK行）
        # 更宽松的模式：匹配从REMARK VINA RESULT开始到下一个MODEL或文件结束
        model_pattern = r'(MODEL\s+\d+.*?ENDMDL)'
        models = re.findall(model_pattern, content, re.DOTALL)
        
        # 如果正则匹配失败，尝试逐行解析
        if not models:
            # 如果没有找到MODEL块，尝试按行分割
            lines = content.split('\n')
            current_model = []
            model_num = 0
            
            for line in lines:
                if line.strip().startswith('MODEL'):
                    if current_model:
                        # 保存前一个模型
                        model_num += 1
                        model_file = os.path.join(output_dir, f"{base_name}_pose{model_num}.pdbqt")
                        with open(model_file, 'w', encoding='utf-8') as mf:
                            mf.write('\n'.join(current_model))
                            if not current_model[-1].strip().endswith('ENDMDL'):
                                mf.write('\nENDMDL\n')
                        separated_files.append(model_file)
                        current_model = []
                    current_model.append(line)
                    model_num = int(re.search(r'\d+', line).group()) if re.search(r'\d+', line) else model_num + 1
                elif line.strip().startswith('ENDMDL'):
                    current_model.append(line)
                    # 保存模型
                    model_file = os.path.join(output_dir, f"{base_name}_pose{model_num}.pdbqt")
                    with open(model_file, 'w', encoding='utf-8') as mf:
                        mf.write('\n'.join(current_model))
                    separated_files.append(model_file)
                    current_model = []
                elif current_model:
                    current_model.append(line)
            
            # 处理最后一个模型（如果没有ENDMDL）
            if current_model:
                model_file = os.path.join(output_dir, f"{base_name}_pose{model_num}.pdbqt")
                with open(model_file, 'w', encoding='utf-8') as mf:
                    mf.write('\n'.join(current_model))
                    if not current_model[-1].strip().endswith('ENDMDL'):
                        mf.write('\nENDMDL\n')
                separated_files.append(model_file)
        else:
            # 找到MODEL块，逐个保存
            # 先找到所有MODEL的位置和编号
            model_positions = []
            for match in re.finditer(r'MODEL\s+(\d+)', content):
                model_num = int(match.group(1))
                model_positions.append((model_num, match.start()))
            
            # 按位置排序
            model_positions.sort(key=lambda x: x[1])
            
            # 提取每个MODEL块及其亲和力
            for idx, (model_num, start_pos) in enumerate(model_positions):
                # 找到下一个MODEL的位置或文件结尾
                if idx + 1 < len(model_positions):
                    end_pos = model_positions[idx + 1][1]
                    model_content = content[start_pos:end_pos]
                else:
                    model_content = content[start_pos:]
                
                # 确保包含ENDMDL
                if 'ENDMDL' not in model_content:
                    # 查找最近的ENDMDL
                    endmdl_pos = content.find('ENDMDL', start_pos)
                    if endmdl_pos != -1:
                        model_content = content[start_pos:endmdl_pos + 6]
                
                # 保存模型文件
                model_file = os.path.join(output_dir, f"{base_name}_pose{model_num}.pdbqt")
                with open(model_file, 'w', encoding='utf-8') as mf:
                    mf.write(model_content)
                    if not model_content.rstrip().endswith('ENDMDL'):
                        mf.write('\nENDMDL\n')
                separated_files.append(model_file)
                
                # 提取该模型的亲和力（在MODEL之前查找REMARK VINA RESULT）
                # 在MODEL之前查找最近的REMARK VINA RESULT
                search_start = max(0, start_pos - 500)  # 向前搜索500字符
                affinity_match = re.search(r'REMARK\s+VINA\s+RESULT:\s+(-?\d+\.\d+)', 
                                         content[search_start:start_pos + 100])
                if affinity_match:
                    affinities.append(float(affinity_match.group(1)))
                else:
                    # 如果找不到，尝试从全局列表中获取（如果数量匹配）
                    if all_affinity_matches and idx < len(all_affinity_matches):
                        affinities.append(float(all_affinity_matches[idx]))
                    else:
                        affinities.append(None)
        
        # 如果affinities为空或数量不匹配，尝试从原始文件中按顺序提取
        if not affinities or len(affinities) != len(separated_files):
            if all_affinity_matches:
                affinities = [float(a) for a in all_affinity_matches[:len(separated_files)]]
                # 如果数量仍然不匹配，补充None
                while len(affinities) < len(separated_files):
                    affinities.append(None)
        
        # 生成亲和力表格（CSV格式）
        if separated_files:
            # 从文件名中提取pose编号
            def get_pose_num(filename):
                match = re.search(r'pose(\d+)', filename)
                return int(match.group(1)) if match else 0
            
            csv_file = os.path.join(output_dir, f"{base_name}_affinity_table.csv")
            with open(csv_file, 'w', encoding='utf-8-sig') as cf:  # utf-8-sig用于Excel兼容
                cf.write("构象编号,文件名,结合亲和力(kcal/mol),排名\n")
                # 创建数据列表，包含索引、亲和力和文件名
                data_list = [(i, affinities[i] if i < len(affinities) else None, separated_files[i]) 
                            for i in range(len(separated_files))]
                # 按亲和力排序（None值排在最后）
                sorted_data = sorted(data_list, key=lambda x: x[1] if x[1] is not None else float('inf'))
                for rank, (idx, affinity, file_path) in enumerate(sorted_data, 1):
                    pose_num = get_pose_num(file_path)
                    file_name = os.path.basename(file_path)
                    affinity_str = f"{affinity:.2f}" if affinity is not None else "N/A"
                    cf.write(f"{pose_num},{file_name},{affinity_str},{rank}\n")
            
            # 同时生成文本格式的表格（更易读）
            txt_file = os.path.join(output_dir, f"{base_name}_affinity_table.txt")
            with open(txt_file, 'w', encoding='utf-8') as tf:
                tf.write(f"{base_name} - 结合亲和力表格\n")
                tf.write("=" * 80 + "\n")
                tf.write(f"{'构象编号':<10} {'文件名':<35} {'结合亲和力(kcal/mol)':<20} {'排名':<10}\n")
                tf.write("-" * 80 + "\n")
                data_list = [(i, affinities[i] if i < len(affinities) else None, separated_files[i]) 
                            for i in range(len(separated_files))]
                sorted_data = sorted(data_list, key=lambda x: x[1] if x[1] is not None else float('inf'))
                for rank, (idx, affinity, file_path) in enumerate(sorted_data, 1):
                    pose_num = get_pose_num(file_path)
                    file_name = os.path.basename(file_path)
                    affinity_str = f"{affinity:.2f}" if affinity is not None else "N/A"
                    tf.write(f"{pose_num:<10} {file_name:<35} {affinity_str:<20} {rank:<10}\n")
                tf.write("=" * 80 + "\n")
                if affinities and any(a is not None for a in affinities):
                    best_affinity = min(a for a in affinities if a is not None)
                    best_idx = affinities.index(best_affinity)
                    best_pose = get_pose_num(separated_files[best_idx])
                    tf.write(f"\n最佳结合构象: 构象 {best_pose}, 亲和力: {best_affinity:.2f} kcal/mol\n")
                    tf.write(f"最佳构象文件名: {os.path.basename(separated_files[best_idx])}\n")
        
        return separated_files, affinities
        
    except Exception as e:
        print(f"警告: 分离构象时出错: {e}")
        return [], []


def run_vina_docking(pdbqt_file, config_file, output_dir=None):
    """
    运行Vina分子对接
    
    Args:
        pdbqt_file: pdbqt文件路径
        config_file: 配置文件路径
        output_dir: 输出目录（如果为None，则在同目录下创建以文件名命名的文件夹）
    
    Returns:
        (成功标志, poses数量, 结合亲和力列表) - 成功返回(True, num_poses, affinities)，失败返回(False, 0, [])
    """
    if not os.path.exists(pdbqt_file):
        print(f"错误: 文件不存在 {pdbqt_file}")
        return False, 0, []
    
    if not os.path.exists(config_file):
        print(f"错误: 配置文件不存在 {config_file}")
        return False, 0, []
    
    if not os.path.exists(VINA_PATH):
        print(f"错误: Vina可执行文件不存在，请检查路径: {VINA_PATH}")
        return False, 0, []
    
    base_name = os.path.splitext(os.path.basename(pdbqt_file))[0]
    
    if output_dir is None:
        output_dir = base_name
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("log_file", exist_ok=True)
    
    # 使用配体文件名作为输出文件名，而不是统一的out.pdbqt
    out_file = os.path.join(output_dir, f"{base_name}_out.pdbqt")
    log_file = os.path.join("log_file", f"{base_name}_log.txt")
    
    try:
        cmd = [
            VINA_PATH,
            "--config", config_file,
            "--ligand", pdbqt_file,
            "--out", out_file
        ]
        
        # Vina不支持--log参数，所以通过标准输出和标准错误重定向来保存日志
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        
        # 将输出保存到日志文件
        with open(log_file, 'w', encoding='utf-8') as f:
            if result.stdout:
                f.write("=== 标准输出 ===\n")
                f.write(result.stdout)
            if result.stderr:
                f.write("\n=== 标准错误 ===\n")
                f.write(result.stderr)
        
        if os.path.exists(out_file):
            # 检查输出文件大小，确保有内容
            file_size = os.path.getsize(out_file)
            if file_size > 0:
                # 读取文件内容，检查是否包含有效的对接结果并统计poses数量
                has_valid_content = False
                num_poses = 0
                binding_affinities = []  # 存储结合亲和力
                try:
                    with open(out_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                        # 检查是否包含模型信息（Vina输出通常包含REMARK和MODEL）
                        if 'MODEL' in content or 'REMARK' in content:
                            has_valid_content = True
                            # 统计MODEL数量 - 查找所有以"MODEL"开头且后面跟数字的行
                            # 匹配 "MODEL" 后跟空格和数字的模式（如 "MODEL        1"）
                            model_pattern = r'^MODEL\s+\d+'
                            matches = re.findall(model_pattern, content, re.MULTILINE)
                            num_poses = len(matches)
                            
                            # 提取结合亲和力信息（从REMARK行中）
                            # Vina输出格式: REMARK VINA RESULT:    -7.1      0.000      0.000
                            affinity_pattern = r'REMARK\s+VINA\s+RESULT:\s+(-?\d+\.\d+)'
                            affinity_matches = re.findall(affinity_pattern, content)
                            if affinity_matches:
                                binding_affinities = [float(a) for a in affinity_matches]
                            
                            # 如果正则匹配失败，使用简单计数（但可能不够准确）
                            if num_poses == 0:
                                # 简单统计：计算"MODEL"出现的次数（减去可能的注释）
                                num_poses = max(1, content.count('\nMODEL') + (1 if content.startswith('MODEL') else 0))
                except Exception as e:
                    has_valid_content = True  # 如果读取失败，假设文件有效
                    # 可以在这里添加调试信息
                
                if has_valid_content:
                    if num_poses > 0:
                        # 显示结合亲和力信息
                        affinity_info = ""
                        if binding_affinities:
                            best_affinity = min(binding_affinities)  # 更负的值表示更好的结合
                            affinity_info = f", 最佳结合亲和力: {best_affinity:.2f} kcal/mol"
                            if len(binding_affinities) < num_poses:
                                affinity_info += f" (仅找到 {len(binding_affinities)} 个亲和力值)"
                        
                        # 自动分离构象到独立文件并生成亲和力表格
                        if num_poses > 1:
                            separated_files, separated_affinities = split_poses_to_individual_files(out_file, output_dir)
                            if separated_files:
                                print(f"  已分离为 {len(separated_files)} 个独立文件，并生成亲和力表格")
                                # 如果分离后的亲和力更完整，使用分离后的数据
                                if len(separated_affinities) >= len(binding_affinities):
                                    binding_affinities = separated_affinities
                        
                        # 如果只有1个pose，添加警告
                        if num_poses == 1:
                            print(f"⚠ 对接完成但仅1个构象: {os.path.basename(pdbqt_file)} -> {out_file} ({file_size} 字节, {num_poses} 个结合构象{affinity_info})")
                            print(f"   提示: 通常应该有多个构象，请检查配置文件中的num_modes参数或搜索空间设置")
                        else:
                            print(f"✓ 成功对接: {os.path.basename(pdbqt_file)} -> {out_file} ({file_size} 字节, {num_poses} 个结合构象{affinity_info})")
                    else:
                        print(f"✓ 成功对接: {os.path.basename(pdbqt_file)} -> {out_file} ({file_size} 字节)")
                    return True, num_poses, binding_affinities  # 返回poses数量和亲和力
                else:
                    print(f"⚠ 警告: {os.path.basename(pdbqt_file)} 输出文件存在但可能为空或格式异常 ({file_size} 字节)")
                    return True, 0, []
            else:
                print(f"✗ 对接失败: {os.path.basename(pdbqt_file)} (输出文件为空)")
                return False, 0, []
        else:
            print(f"✗ 对接失败: {os.path.basename(pdbqt_file)} (输出文件未生成)")
            return False, 0, []
            
    except subprocess.CalledProcessError as e:
        print(f"✗ 对接错误: {os.path.basename(pdbqt_file)}")
        # 保存错误信息到日志文件
        try:
            with open(log_file, 'w', encoding='utf-8') as f:
                f.write("=== 标准输出 ===\n")
                if e.stdout:
                    f.write(e.stdout)
                f.write("\n=== 标准错误 ===\n")
                if e.stderr:
                    f.write(e.stderr)
                f.write(f"\n=== 返回码 ===\n{e.returncode}")
        except:
            pass
        
        # 显示错误的关键部分并提供诊断信息
        error_msg = ""
        all_error_text = ""
        
        # 收集所有错误信息
        if e.stderr:
            all_error_text += e.stderr
        if e.stdout:
            all_error_text += "\n" + e.stdout
        
        # 如果错误信息太简单，尝试从日志文件读取
        if all_error_text.strip() in ["An error occurred:", "An error occurred"] or len(all_error_text.strip()) < 20:
            try:
                if os.path.exists(log_file):
                    with open(log_file, 'r', encoding='utf-8') as lf:
                        log_content = lf.read()
                        # 从日志中提取错误信息
                        if "标准错误" in log_content:
                            stderr_section = log_content.split("标准错误")[-1]
                            if stderr_section.strip():
                                all_error_text = stderr_section.split("===")[0].strip()
                        elif log_content.strip():
                            all_error_text = log_content.strip()
            except:
                pass
        
        # 提取关键错误信息
        if all_error_text:
            error_lines = all_error_text.strip().split('\n')
            # 查找包含"error"、"Error"、"failed"、"Failed"的行
            key_error_lines = []
            for line in error_lines:
                line_lower = line.lower()
                if any(keyword in line_lower for keyword in ['error', 'failed', 'cannot', 'unable', 'invalid', 'parse', 'exception']):
                    key_error_lines.append(line.strip())
            
            if key_error_lines:
                error_msg = key_error_lines[0]
            elif error_lines:
                error_msg = error_lines[0]
            
            # 显示错误信息（限制长度）
            if error_msg:
                print(f"  错误信息: {error_msg[:200]}")
                # 如果有多个关键错误行，显示更多
                if len(key_error_lines) > 1:
                    print(f"  其他错误:")
                    for err_line in key_error_lines[1:3]:  # 最多显示3个错误
                        print(f"    - {err_line[:150]}")
            else:
                print(f"  错误信息: {all_error_text[:200]}")
        else:
            print(f"  错误信息: 未知错误（返回码: {e.returncode}）")
            print(f"  提示: 请查看日志文件获取详细信息: {log_file}")
        
        # 针对Grid box dimensions错误的简单提示
        if "grid box dimensions" in all_error_text.lower():
            print(f"\n  ⚠ 原因: 配置文件中缺少或无效的搜索空间参数")
            print(f"  解决方案: 在配置文件中添加以下参数（必须都大于0）:")
            print(f"    size_x = 20    # 搜索空间X方向尺寸（单位：Angstrom）")
            print(f"    size_y = 20    # 搜索空间Y方向尺寸（单位：Angstrom）")
            print(f"    size_z = 20    # 搜索空间Z方向尺寸（单位：Angstrom）")
            print(f"    center_x = 0  # 搜索空间中心X坐标")
            print(f"    center_y = 0  # 搜索空间中心Y坐标")
            print(f"    center_z = 0  # 搜索空间中心Z坐标")
        
        return False, 0, []


def batch_docking(pdbqt_dir=".", config_file=None):
    """
    批量运行Vina分子对接
    
    Args:
        pdbqt_dir: pdbqt文件所在目录
        config_file: 配置文件路径
    """
    # 确保目录路径是绝对路径
    pdbqt_dir = os.path.abspath(pdbqt_dir)
    
    if not os.path.exists(pdbqt_dir):
        print(f"错误: 目录不存在 {pdbqt_dir}")
        return
    
    if config_file is None:
        # 如果未指定配置文件，先在工作目录查找，再在当前脚本目录查找
        config_file = os.path.join(pdbqt_dir, CONFIG_FILE)
        if not os.path.exists(config_file):
            config_file = os.path.join(os.path.dirname(__file__), CONFIG_FILE)
    
    # 确保配置文件是绝对路径
    if not os.path.isabs(config_file):
        config_file = os.path.abspath(config_file)
    
    if not os.path.exists(config_file):
        print(f"错误: 配置文件不存在 {config_file}")
        return
    
    # 准备配置文件，确保受体文件路径正确
    config_file = prepare_config_file(config_file, pdbqt_dir)
    
    # 搜索当前目录和子目录中的pdbqt文件（支持大小写）
    # 使用os.walk()更可靠，适用于所有Python版本
    pdbqt_files = []
    for root, dirs, files in os.walk(pdbqt_dir):
        for file in files:
            file_lower = file.lower()
            if file_lower.endswith('.pdbqt'):
                pdbqt_files.append(os.path.join(root, file))
    # 排序
    pdbqt_files.sort()
    
    if not pdbqt_files:
        print(f"未找到pdbqt文件在目录: {pdbqt_dir}")
        # 添加诊断信息：显示目录中实际有哪些文件
        try:
            all_files = []
            for root, dirs, files in os.walk(pdbqt_dir):
                for file in files:
                    rel_path = os.path.relpath(os.path.join(root, file), pdbqt_dir)
                    all_files.append(rel_path)
            
            if all_files:
                print(f"\n目录中实际包含的文件（前20个）:")
                for i, file in enumerate(all_files[:20], 1):
                    print(f"  {i}. {file}")
                if len(all_files) > 20:
                    print(f"  ... 还有 {len(all_files) - 20} 个文件")
                
                # 统计文件扩展名
                extensions = {}
                for file in all_files:
                    ext = os.path.splitext(file)[1].lower()
                    extensions[ext] = extensions.get(ext, 0) + 1
                
                if extensions:
                    print(f"\n文件扩展名统计:")
                    for ext, count in sorted(extensions.items(), key=lambda x: x[1], reverse=True):
                        print(f"  {ext or '(无扩展名)'}: {count} 个文件")
        except Exception as e:
            print(f"  无法列出目录内容: {str(e)}")
        return
    
    print(f"工作目录: {pdbqt_dir}")
    print(f"配置文件: {config_file}")
    
    # 检查配置文件中的关键参数
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config_content = f.read()
            # 查找num_modes参数
            num_modes_match = re.search(r'num_modes\s*=\s*(\d+)', config_content, re.IGNORECASE)
            if num_modes_match:
                num_modes = int(num_modes_match.group(1))
                print(f"配置参数: num_modes = {num_modes}")
            else:
                print(f"配置参数: num_modes = 9 (默认值，未在配置文件中指定)")
    except:
        pass
    
    print(f"找到 {len(pdbqt_files)} 个pdbqt文件，开始对接...")
    print("-" * 60)
    
    # 切换到工作目录执行对接（日志文件会保存在工作目录）
    original_dir = os.getcwd()
    try:
        os.chdir(pdbqt_dir)
        # 如果配置文件在工作目录中，使用相对路径
        if os.path.dirname(config_file) == pdbqt_dir:
            config_file_rel = os.path.basename(config_file)
        else:
            config_file_rel = os.path.relpath(config_file, pdbqt_dir)
        
        success_count = 0
        success_files = []  # 记录成功对接的文件和poses数量
        total_poses = 0  # 总poses数量
        all_docking_results = []  # 存储所有对接结果的详细信息
        
        for pdbqt_file in pdbqt_files:
            # 使用相对于pdbqt_dir的路径（因为已经切换到工作目录）
            # 如果文件在子目录中，需要保留相对路径
            pdbqt_file_rel = os.path.relpath(pdbqt_file, pdbqt_dir)
            base_name = os.path.splitext(os.path.basename(pdbqt_file))[0]
            success, num_poses, affinities = run_vina_docking(pdbqt_file_rel, config_file_rel)
            if success:
                success_count += 1
                total_poses += num_poses
                # 记录输出文件路径、poses数量和最佳亲和力（相对于工作目录）
                output_file = os.path.join(base_name, f"{base_name}_out.pdbqt")
                best_affinity = min(affinities) if affinities else None
                success_files.append((output_file, num_poses, best_affinity))
                
                # 收集详细信息用于生成表格
                all_docking_results.append({
                    'molecule_name': base_name,
                    'input_file': os.path.basename(pdbqt_file),
                    'output_file': output_file,
                    'num_poses': num_poses,
                    'affinities': affinities,
                    'best_affinity': best_affinity,
                    'avg_affinity': sum(affinities) / len(affinities) if affinities else None
                })
    finally:
        os.chdir(original_dir)
    
    print("-" * 60)
    print(f"对接完成: {success_count}/{len(pdbqt_files)} 个文件成功对接")
    if total_poses > 0:
        print(f"总共生成了 {total_poses} 个结合构象 (poses)")
    
    # 显示所有成功对接的输出文件
    if success_files:
        print(f"\n成功对接的输出文件（共 {len(success_files)} 个）:")
        for i, (output_file, num_poses, best_affinity) in enumerate(success_files, 1):
            full_path = os.path.join(pdbqt_dir, output_file)
            if os.path.exists(full_path):
                file_size = os.path.getsize(full_path)
                affinity_str = f", 最佳亲和力: {best_affinity:.2f} kcal/mol" if best_affinity is not None else ""
                if num_poses > 0:
                    if num_poses == 1:
                        print(f"  {i}. {output_file} ({file_size} 字节, {num_poses} 个结合构象{affinity_str}) ⚠仅1个")
                    else:
                        print(f"  {i}. {output_file} ({file_size} 字节, {num_poses} 个结合构象{affinity_str})")
                else:
                    print(f"  {i}. {output_file} ({file_size} 字节)")
            else:
                print(f"  {i}. {output_file} (文件不存在)")
    
    # 生成详细的对接结果表格
    if all_docking_results:
        print(f"\n正在生成对接结果表格...")
        generate_docking_tables(all_docking_results, pdbqt_dir)
        print(f"\n文件保存位置:")
        print(f"  - 对接结果文件: 各分子目录下的 *_out.pdbqt 文件")
        print(f"  - 日志文件: log_file/ 目录下的 *_log.txt 文件")
        print(f"  - 构象分离文件: 各分子目录下的 *_pose*.pdbqt 文件（如果有多构象）")
        print(f"  - 亲和力表格: 各分子目录下的 *_affinity_table.csv/txt 文件")
        print(f"  - 详细结果表格: docking_tables/ 目录")


def generate_docking_tables(all_docking_results, output_dir):
    """
    生成对接结果表格
    1. 为每个分子生成详细表格（包含所有构象）
    2. 生成所有分子的汇总表格
    
    Args:
        all_docking_results: 所有对接结果的列表
        output_dir: 输出目录
    """
    if not all_docking_results:
        return
    
    # 创建表格输出目录
    tables_dir = os.path.join(output_dir, "docking_tables")
    os.makedirs(tables_dir, exist_ok=True)
    
    # 1. 为每个分子生成详细表格
    print(f"  正在生成各分子的详细表格...")
    for result in all_docking_results:
        molecule_name = result['molecule_name']
        affinities = result['affinities']
        num_poses = result['num_poses']
        
        if not affinities or num_poses == 0:
            continue
        
        # CSV格式的详细表格
        csv_file = os.path.join(tables_dir, f"{molecule_name}_detailed_table.csv")
        with open(csv_file, 'w', encoding='utf-8-sig') as cf:
            cf.write("分子名称,构象编号,结合亲和力(kcal/mol),排名\n")
            # 创建数据列表并按亲和力排序
            data_list = [(i+1, affinities[i] if i < len(affinities) else None) 
                        for i in range(num_poses)]
            sorted_data = sorted(data_list, key=lambda x: x[1] if x[1] is not None else float('inf'))
            for rank, (pose_num, affinity) in enumerate(sorted_data, 1):
                affinity_str = f"{affinity:.2f}" if affinity is not None else "N/A"
                cf.write(f"{molecule_name},{pose_num},{affinity_str},{rank}\n")
        
        # 文本格式的详细表格
        txt_file = os.path.join(tables_dir, f"{molecule_name}_detailed_table.txt")
        with open(txt_file, 'w', encoding='utf-8') as tf:
            tf.write(f"{molecule_name} - 详细对接结果表格\n")
            tf.write("=" * 80 + "\n")
            tf.write(f"输入文件: {result['input_file']}\n")
            tf.write(f"输出文件: {result['output_file']}\n")
            tf.write(f"构象总数: {num_poses}\n")
            if result['best_affinity'] is not None:
                tf.write(f"最佳亲和力: {result['best_affinity']:.2f} kcal/mol\n")
            if result['avg_affinity'] is not None:
                tf.write(f"平均亲和力: {result['avg_affinity']:.2f} kcal/mol\n")
            tf.write("=" * 80 + "\n")
            tf.write(f"{'构象编号':<12} {'结合亲和力(kcal/mol)':<20} {'排名':<10}\n")
            tf.write("-" * 80 + "\n")
            data_list = [(i+1, affinities[i] if i < len(affinities) else None) 
                        for i in range(num_poses)]
            sorted_data = sorted(data_list, key=lambda x: x[1] if x[1] is not None else float('inf'))
            for rank, (pose_num, affinity) in enumerate(sorted_data, 1):
                affinity_str = f"{affinity:.2f}" if affinity is not None else "N/A"
                tf.write(f"{pose_num:<12} {affinity_str:<20} {rank:<10}\n")
            tf.write("=" * 80 + "\n")
    
    # 2. 生成所有分子的汇总表格
    print(f"  正在生成汇总表格...")
    
    # CSV格式的汇总表格
    summary_csv = os.path.join(tables_dir, "all_molecules_summary.csv")
    with open(summary_csv, 'w', encoding='utf-8-sig') as scf:
        scf.write("分子名称,输入文件,输出文件,构象总数,最佳亲和力(kcal/mol),平均亲和力(kcal/mol),排名\n")
        # 按最佳亲和力排序
        sorted_results = sorted(all_docking_results, 
                              key=lambda x: x['best_affinity'] if x['best_affinity'] is not None else float('inf'))
        for rank, result in enumerate(sorted_results, 1):
            best_aff = f"{result['best_affinity']:.2f}" if result['best_affinity'] is not None else "N/A"
            avg_aff = f"{result['avg_affinity']:.2f}" if result['avg_affinity'] is not None else "N/A"
            scf.write(f"{result['molecule_name']},{result['input_file']},{result['output_file']},")
            scf.write(f"{result['num_poses']},{best_aff},{avg_aff},{rank}\n")
    
    # 文本格式的汇总表格
    summary_txt = os.path.join(tables_dir, "all_molecules_summary.txt")
    with open(summary_txt, 'w', encoding='utf-8') as stf:
        stf.write("所有分子对接结果汇总表\n")
        stf.write("=" * 120 + "\n")
        stf.write(f"{'分子名称':<25} {'输入文件':<30} {'构象数':<10} {'最佳亲和力':<15} {'平均亲和力':<15} {'排名':<10}\n")
        stf.write("-" * 120 + "\n")
        sorted_results = sorted(all_docking_results, 
                              key=lambda x: x['best_affinity'] if x['best_affinity'] is not None else float('inf'))
        for rank, result in enumerate(sorted_results, 1):
            best_aff = f"{result['best_affinity']:.2f}" if result['best_affinity'] is not None else "N/A"
            avg_aff = f"{result['avg_affinity']:.2f}" if result['avg_affinity'] is not None else "N/A"
            stf.write(f"{result['molecule_name']:<25} {result['input_file']:<30} {result['num_poses']:<10} ")
            stf.write(f"{best_aff:<15} {avg_aff:<15} {rank:<10}\n")
        stf.write("=" * 120 + "\n")
        stf.write(f"\n总计: {len(all_docking_results)} 个分子成功对接\n")
        if sorted_results and sorted_results[0]['best_affinity'] is not None:
            best_molecule = sorted_results[0]
            stf.write(f"最佳结合分子: {best_molecule['molecule_name']}, ")
            stf.write(f"亲和力: {best_molecule['best_affinity']:.2f} kcal/mol\n")
    
    print(f"  ✓ 表格已生成到目录: {tables_dir}")
    print(f"    - 各分子详细表格: {len(all_docking_results)} 个CSV文件和TXT文件")
    print(f"    - 汇总表格: all_molecules_summary.csv 和 all_molecules_summary.txt")


def get_input_path(prompt, default_path=".", path_type="directory"):
    """
    获取用户输入的路径，支持拖拽文件/文件夹
    
    Args:
        prompt: 提示信息
        default_path: 默认路径（如果用户直接回车）
        path_type: "directory" 或 "file"
    
    Returns:
        规范化后的路径
    """
    print(prompt)
    if default_path and default_path != ".":
        print(f"默认路径: {default_path}")
        user_input = input(f"请输入路径 (直接回车使用默认，或拖拽文件/文件夹到此处): ").strip().strip('"')
    else:
        user_input = input(f"请输入路径 (直接回车使用当前目录，或拖拽文件/文件夹到此处): ").strip().strip('"')
    
    if not user_input:
        if default_path == ".":
            return os.getcwd()
        return os.path.abspath(default_path)
    
    # 处理拖拽的路径（可能包含引号）
    path = user_input.strip().strip('"').strip("'")
    path = os.path.abspath(path)
    
    if path_type == "directory":
        if not os.path.isdir(path):
            print(f"警告: {path} 不是有效的目录，将使用当前目录")
            return os.getcwd()
        return path
    else:  # file
        if not os.path.isfile(path):
            print(f"警告: {path} 不是有效的文件")
            return None
        return path


def main():
    """
    主函数 - 提供交互式菜单
    """
    print("=" * 60)
    print("批量分子对接工具 (Windows版)")
    print("=" * 60)
    print()
    print("提示: 可以直接拖拽文件或文件夹到终端窗口输入路径")
    print()
    print("请选择操作:")
    print("1. 批量转换pdb文件为pdbqt文件")
    print("2. 批量运行Vina分子对接")
    print("3. 完整流程 (转换 + 对接)")
    print("4. 退出")
    print()
    
    choice = input("请输入选项 (1-4): ").strip()
    
    if choice == "1":
        print("\n" + "=" * 60)
        print("批量转换pdb文件为pdbqt文件")
        print("=" * 60)
        work_dir = get_input_path("\n请输入包含pdb文件的目录路径:", ".", "directory")
        print(f"\n使用工作目录: {work_dir}")
        print("\n开始批量转换pdb文件...")
        batch_convert_pdb(work_dir)
        
    elif choice == "2":
        print("\n" + "=" * 60)
        print("批量运行Vina分子对接")
        print("=" * 60)
        work_dir = get_input_path("\n请输入包含pdbqt文件的目录路径:", ".", "directory")
        config_file = get_input_path("\n请输入config.txt配置文件路径:", os.path.join(work_dir, CONFIG_FILE), "file")
        
        if config_file:
            print(f"\n使用工作目录: {work_dir}")
            print(f"使用配置文件: {config_file}")
            print("\n开始批量对接...")
            batch_docking(pdbqt_dir=work_dir, config_file=config_file)
        
    elif choice == "3":
        print("\n" + "=" * 60)
        print("完整流程 (转换 + 对接)")
        print("=" * 60)
        work_dir = get_input_path("\n请输入包含pdb文件的目录路径:", ".", "directory")
        
        print(f"\n使用工作目录: {work_dir}")
        print("\n步骤1: 转换pdb文件...")
        batch_convert_pdb(work_dir)
        
        print("\n步骤2: 运行对接...")
        config_file = get_input_path("\n请输入config.txt配置文件路径:", os.path.join(work_dir, CONFIG_FILE), "file")
        
        if config_file:
            print(f"\n使用配置文件: {config_file}")
            batch_docking(pdbqt_dir=work_dir, config_file=config_file)
        
    elif choice == "4":
        print("退出程序")
        sys.exit(0)
        
    else:
        print("无效的选项!")
        return
    
    print("\n" + "=" * 60)
    print("操作完成!")
    print("=" * 60)
    input("\n按回车键退出...")
if __name__ == "__main__":
    main()

