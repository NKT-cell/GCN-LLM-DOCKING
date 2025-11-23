import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import glob
from rdkit import Chem
from rdkit.Chem import AllChem
import threading

class SDFToPDBConverter:
    def __init__(self, root):
        self.root = root
        self.root.title("SDF转PDB批量转换工具（增强版）")
        self.root.geometry("700x450")
        
        # 创建主框架
        main_frame = ttk.Frame(root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 输入文件夹选择
        ttk.Label(main_frame, text="根文件夹:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.input_var = tk.StringVar()
        self.input_entry = ttk.Entry(main_frame, textvariable=self.input_var, width=50)
        self.input_entry.grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(main_frame, text="浏览", command=self.browse_input_folder).grid(row=0, column=2, padx=5)
        
        # 转换模式选择
        ttk.Label(main_frame, text="转换模式:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.mode_var = tk.StringVar(value="recursive")
        mode_frame = ttk.Frame(main_frame)
        mode_frame.grid(row=1, column=1, columnspan=2, sticky=tk.W)
        ttk.Radiobutton(mode_frame, text="递归转换所有子文件夹", variable=self.mode_var, value="recursive").pack(side=tk.LEFT)
        ttk.Radiobutton(mode_frame, text="仅转换根文件夹", variable=self.mode_var, value="root_only").pack(side=tk.LEFT)
        
        # 输出选项
        ttk.Label(main_frame, text="输出位置:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.output_var = tk.StringVar(value="same_folder")
        output_frame = ttk.Frame(main_frame)
        output_frame.grid(row=2, column=1, columnspan=2, sticky=tk.W)
        ttk.Radiobutton(output_frame, text="原文件夹内创建pdb_output", variable=self.output_var, value="same_folder").pack(side=tk.LEFT)
        ttk.Radiobutton(output_frame, text="指定输出文件夹", variable=self.output_var, value="custom_folder").pack(side=tk.LEFT)
        
        # 自定义输出文件夹
        self.custom_output_frame = ttk.Frame(main_frame)
        self.custom_output_frame.grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        ttk.Label(self.custom_output_frame, text="输出文件夹:").grid(row=0, column=0, sticky=tk.W)
        self.custom_output_var = tk.StringVar()
        self.custom_output_entry = ttk.Entry(self.custom_output_frame, textvariable=self.custom_output_var, width=50)
        self.custom_output_entry.grid(row=0, column=1, padx=5)
        ttk.Button(self.custom_output_frame, text="浏览", command=self.browse_custom_output_folder).grid(row=0, column=2, padx=5)
        self.custom_output_frame.grid_remove()
        
        # 进度条
        ttk.Label(main_frame, text="转换进度:").grid(row=4, column=0, sticky=tk.W, pady=10)
        self.progress = ttk.Progressbar(main_frame, orient=tk.HORIZONTAL, length=500, mode='determinate')
        self.progress.grid(row=4, column=1, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        
        # 状态标签
        self.status_var = tk.StringVar(value="准备就绪")
        self.status_label = ttk.Label(main_frame, textvariable=self.status_var)
        self.status_label.grid(row=5, column=0, columnspan=3, pady=5)
        
        # 日志文本框
        ttk.Label(main_frame, text="转换日志:").grid(row=6, column=0, sticky=tk.W, pady=5)
        self.log_text = tk.Text(main_frame, height=12, width=80)
        self.log_text.grid(row=7, column=0, columnspan=3, pady=5, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 滚动条
        scrollbar = ttk.Scrollbar(main_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        scrollbar.grid(row=7, column=3, sticky=(tk.N, tk.S))
        self.log_text.configure(yscrollcommand=scrollbar.set)
        
        # 按钮框架
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=8, column=0, columnspan=3, pady=10)
        
        ttk.Button(button_frame, text="开始转换", command=self.start_conversion).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="清空日志", command=self.clear_log).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="退出", command=root.quit).pack(side=tk.LEFT, padx=5)
        
        # 配置网格权重
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(7, weight=1)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        
        # 绑定事件
        self.output_var.trace('w', self.on_output_option_changed)
        
        self.log("SDF转PDB转换器（增强版）已启动")
    
    def on_output_option_changed(self, *args):
        """处理输出选项变化"""
        if self.output_var.get() == "custom_folder":
            self.custom_output_frame.grid()
        else:
            self.custom_output_frame.grid_remove()
    
    def browse_input_folder(self):
        """选择输入文件夹"""
        folder = filedialog.askdirectory(title="选择根文件夹")
        if folder:
            self.input_var.set(folder)
            self.log(f"已选择根文件夹: {folder}")
    
    def browse_custom_output_folder(self):
        """选择自定义输出文件夹"""
        folder = filedialog.askdirectory(title="选择PDB文件输出文件夹")
        if folder:
            self.custom_output_var.set(folder)
            self.log(f"已选择自定义输出文件夹: {folder}")
    
    def log(self, message):
        """添加日志信息"""
        self.log_text.insert(tk.END, f"{message}\n")
        self.log_text.see(tk.END)
        self.root.update()
    
    def clear_log(self):
        """清空日志"""
        self.log_text.delete(1.0, tk.END)
    
    def start_conversion(self):
        """开始转换"""
        input_folder = self.input_var.get()
        
        if not input_folder:
            messagebox.showerror("错误", "请选择根文件夹")
            return
        
        # 在新线程中运行转换
        thread = threading.Thread(target=self.convert_files_recursive, args=(input_folder,))
        thread.daemon = True
        thread.start()
    
    def find_all_sdf_files(self, root_folder):
        """查找所有SDF文件"""
        sdf_files = []
        
        if self.mode_var.get() == "root_only":
            # 仅搜索根文件夹
            pattern = os.path.join(root_folder, "*.sdf")
            files = glob.glob(pattern)
            for file in files:
                sdf_files.append((file, root_folder))
        else:
            # 递归搜索所有子文件夹
            for root, dirs, files in os.walk(root_folder):
                for file in files:
                    if file.lower().endswith('.sdf'):
                        full_path = os.path.join(root, file)
                        sdf_files.append((full_path, root))
        
        return sdf_files
    
    def convert_files_recursive(self, root_folder):
        """递归转换所有文件"""
        try:
            # 查找所有SDF文件
            sdf_files = self.find_all_sdf_files(root_folder)
            
            if not sdf_files:
                self.log("错误: 在指定文件夹中没有找到SDF文件")
                messagebox.showerror("错误", "在指定文件夹中没有找到SDF文件")
                return
            
            self.log(f"找到 {len(sdf_files)} 个SDF文件")
            self.log(f"转换模式: {'递归所有子文件夹' if self.mode_var.get() == 'recursive' else '仅根文件夹'}")
            
            # 设置进度条
            self.progress['maximum'] = len(sdf_files)
            self.progress['value'] = 0
            
            successful_conversions = 0
            failed_conversions = 0
            processed_folders = set()
            
            for i, (sdf_file, folder_path) in enumerate(sdf_files):
                try:
                    # 更新状态
                    self.status_var.set(f"正在转换: {os.path.basename(sdf_file)}")
                    
                    # 确定输出文件夹
                    if self.output_var.get() == "same_folder":
                        output_folder = os.path.join(folder_path, "pdb_output")
                    else:
                        output_folder = self.custom_output_var.get()
                        if not output_folder:
                            self.log("错误: 请选择自定义输出文件夹")
                            messagebox.showerror("错误", "请选择自定义输出文件夹")
                            return
                    
                    # 创建输出文件夹
                    os.makedirs(output_folder, exist_ok=True)
                    
                    # 记录处理的文件夹
                    if folder_path not in processed_folders:
                        self.log(f"处理文件夹: {folder_path}")
                        processed_folders.add(folder_path)
                    
                    self.log(f"正在转换: {sdf_file}")
                    
                    # 读取SDF文件
                    suppl = Chem.SDMolSupplier(sdf_file)
                    
                    # 获取文件名（不含扩展名）
                    base_name = os.path.splitext(os.path.basename(sdf_file))[0]
                    
                    # 处理SDF文件中的每个分子
                    molecules_converted = 0
                    for j, mol in enumerate(suppl):
                        if mol is not None:
                            try:
                                # 生成3D坐标
                                mol = Chem.AddHs(mol)
                                AllChem.EmbedMolecule(mol, AllChem.ETKDG())
                                AllChem.UFFOptimizeMolecule(mol)
                                
                                # 如果有多个分子，在文件名中添加序号
                                if len(list(suppl)) > 1:
                                    pdb_file = os.path.join(output_folder, f"{base_name}_{j+1}.pdb")
                                else:
                                    pdb_file = os.path.join(output_folder, f"{base_name}.pdb")
                                
                                # 写入PDB文件
                                Chem.MolToPDBFile(mol, pdb_file)
                                molecules_converted += 1
                                self.log(f"✓ 成功转换: {os.path.basename(pdb_file)}")
                            except Exception as e:
                                self.log(f"✗ 分子转换失败: {str(e)}")
                                failed_conversions += 1
                        else:
                            self.log(f"✗ 无法读取分子: {sdf_file}")
                            failed_conversions += 1
                    
                    if molecules_converted > 0:
                        successful_conversions += 1
                    
                except Exception as e:
                    self.log(f"✗ 文件转换失败 {sdf_file}: {str(e)}")
                    failed_conversions += 1
                
                # 更新进度条
                self.progress['value'] = i + 1
                self.root.update()
            
            # 完成转换
            self.status_var.set("转换完成")
            self.log(f"\n转换完成!")
            self.log(f"成功转换文件: {successful_conversions}")
            self.log(f"失败文件: {failed_conversions}")
            self.log(f"处理的文件夹数量: {len(processed_folders)}")
            
            messagebox.showinfo("完成", f"转换完成!\n成功: {successful_conversions}\n失败: {failed_conversions}\n处理的文件夹: {len(processed_folders)}")
            
        except Exception as e:
            self.log(f"转换过程发生错误: {str(e)}")
            messagebox.showerror("错误", f"转换过程发生错误: {str(e)}")

def main():
    root = tk.Tk()
    app = SDFToPDBConverter(root)
    root.mainloop()

if __name__ == "__main__":
    main()