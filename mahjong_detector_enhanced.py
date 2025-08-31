import cv2
import numpy as np
import torch
import time
import threading
from ultralytics import YOLO
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, colorchooser
from PIL import Image, ImageTk, ImageGrab, ImageDraw, ImageFont
import json
import os
import yaml
from datetime import datetime
import queue
import logging


class EnhancedMahjongDetector:
    def __init__(self):
        # 设置日志
        self.setup_logging()
        
        # 加载配置
        self.config = self.load_config()
        
        # 创建主窗口
        self.root = tk.Tk()
        self.setup_main_window()
        
        # 初始化变量
        self.initialize_variables()
        
        # 创建界面
        self.create_enhanced_widgets()
        
        # 初始化模型
        self.load_model()
        
        # 创建输出目录
        os.makedirs(self.config['output']['output_dir'], exist_ok=True)
        
    def setup_logging(self):
        """设置日志系统"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('mahjong_detector.log', encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def load_config(self):
        """加载配置文件"""
        config_path = "config.yaml"
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    config = yaml.safe_load(f)
                self.logger.info("配置文件加载成功")
                return config
            except Exception as e:
                self.logger.error(f"配置文件加载失败: {e}")
                return self.get_default_config()
        else:
            self.logger.warning("配置文件不存在，使用默认配置")
            return self.get_default_config()
            
    def get_default_config(self):
        """获取默认配置"""
        return {
            'model': {
                'default_path': 'runs/detect/train5/weights/best.pt',
                'confidence_threshold': 0.5,
                'iou_threshold': 0.45,
                'device': 'auto',
                'optimization': {
                    'enable_fp16': True,
                    'enable_warmup': True,
                    'warmup_iterations': 10,
                    'enable_tensorrt': False,
                    'enable_onnx': False,
                    'batch_size': 1,
                    'input_size': [640, 640]
                }
            },
            'detection': {
                'fps_target': 10,
                'capture_interval': 0.1,
                'max_history': 1000
            },
            'classes': {
                'names': [
                    '1wan', '2wan', '3wan', '4wan', '5wan', '6wan', '7wan', '8wan', '9wan',
                    '1tong', '2tong', '3tong', '4tong', '5tong', '6tong', '7tong', '8tong', '9tong',
                    '1tiao', '2tiao', '3tiao', '4tiao', '5tiao', '6tiao', '7tiao', '8tiao', '9tiao',
                    'dongfeng', 'nanfeng', 'xifeng', 'beifeng', 'hongzhong', 'facai', 'baiban'
                ]
            },
            'output': {
                'output_dir': './output'
            }
        }
        
    def setup_main_window(self):
        """设置主窗口"""
        self.root.title(self.config.get('app', {}).get('title', '麻将手牌识别Demo - YOLOv8'))
        self.root.geometry(f"{self.config.get('app', {}).get('window', {}).get('width', 1200)}x{self.config.get('app', {}).get('window', {}).get('height', 800)}")
        self.root.configure(bg=self.config.get('ui', {}).get('colors', {}).get('background', '#2b2b2b'))
        
        # 设置窗口图标（如果有的话）
        try:
            self.root.iconbitmap('icon.ico')
        except:
            pass
            
    def initialize_variables(self):
        """初始化变量"""
        # 模型和检测相关
        self.model = None
        self.model_path = self.config['model']['default_path']
        self.is_detecting = False
        self.detection_thread = None
        
        # 屏幕捕获相关
        self.capture_region = None
        self.capture_scale = 1.0
        

        
        # 检测结果
        self.latest_results = []
        self.detection_history = []
        self.detection_queue = queue.Queue(maxsize=100)
        
        # 统计信息
        self.stats = {
            'total_detections': 0,
            'total_time': 0,
            'fps_history': [],
            'accuracy_history': []
        }
        
        # 类别名称
        self.class_names = self.config['classes']['names']
        
    def create_enhanced_widgets(self):
        """创建增强的用户界面"""
        # 创建菜单栏
        self.create_menu()
        
        # 主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左侧控制面板
        self.create_control_panel(main_frame)
        
        # 右侧显示区域
        self.create_display_panel(main_frame)
        
        # 底部结果显示
        self.create_result_panel(main_frame)
        
        # 状态栏
        self.create_status_bar()
        
    def create_menu(self):
        """创建菜单栏"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # 文件菜单
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)
        file_menu.add_command(label="加载模型", command=self.load_model)
        file_menu.add_command(label="保存结果", command=self.save_results)
        file_menu.add_command(label="导出JSON", command=self.export_json)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.quit)
        
        # 检测菜单
        detect_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="检测", menu=detect_menu)
        detect_menu.add_command(label="开始检测", command=self.start_detection)
        detect_menu.add_command(label="停止检测", command=self.stop_detection)
        detect_menu.add_command(label="选择捕获区域", command=self.select_capture_region)
        detect_menu.add_separator()
        detect_menu.add_command(label="清空结果", command=self.clear_results)
        
       
        
        # 帮助菜单
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="使用说明", command=self.show_help)
        help_menu.add_command(label="关于", command=self.show_about)
        
    def create_control_panel(self, parent):
        """创建控制面板"""
        control_frame = ttk.LabelFrame(parent, text="控制面板", padding=10)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        # 模型控制
        self.create_model_controls(control_frame)
        
        # 检测控制
        self.create_detection_controls(control_frame)
        
        # 区域设置
        self.create_region_controls(control_frame)
        
        # 统计信息
        self.create_stats_controls(control_frame)
        
    def create_model_controls(self, parent):
        """创建模型控制区域"""
        model_frame = ttk.LabelFrame(parent, text="模型控制", padding=5)
        model_frame.pack(fill=tk.X, pady=(0, 10))
        
        # 模型路径
        ttk.Label(model_frame, text="模型路径:").pack(anchor=tk.W)
        path_frame = ttk.Frame(model_frame)
        path_frame.pack(fill=tk.X, pady=(0, 5))
        
        self.model_path_var = tk.StringVar(value=self.model_path)
        ttk.Entry(path_frame, textvariable=self.model_path_var, width=25).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(path_frame, text="浏览", command=self.browse_model, width=8).pack(side=tk.RIGHT, padx=(5, 0))
        
        # 模型按钮
        btn_frame = ttk.Frame(model_frame)
        btn_frame.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(btn_frame, text="加载模型", command=self.load_model).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        ttk.Button(btn_frame, text="重新加载", command=self.reload_model).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(2, 0))
        
        # 模型状态
        self.model_status_label = ttk.Label(model_frame, text="未加载", foreground='red')
        self.model_status_label.pack(anchor=tk.W)
        
        # 优化状态显示
        self.optimization_status_label = ttk.Label(model_frame, text="优化: 未启用", foreground='gray', font=('Arial', 8))
        self.optimization_status_label.pack(anchor=tk.W)
        
    def create_detection_controls(self, parent):
        """创建检测控制区域"""
        detect_frame = ttk.LabelFrame(parent, text="检测控制", padding=5)
        detect_frame.pack(fill=tk.X, pady=(0, 10))
        
        # 检测按钮
        self.start_stop_btn = ttk.Button(detect_frame, text="开始检测", command=self.toggle_detection)
        self.start_stop_btn.pack(fill=tk.X, pady=(0, 5))
        
        ttk.Button(detect_frame, text="选择捕获区域", command=self.select_capture_region).pack(fill=tk.X, pady=(0, 5))
        
        # 检测参数
        param_frame = ttk.Frame(detect_frame)
        param_frame.pack(fill=tk.X, pady=(0, 5))
        
        ttk.Label(param_frame, text="置信度:").grid(row=0, column=0, sticky=tk.W)
        self.confidence_var = tk.DoubleVar(value=self.config['model']['confidence_threshold'])
        ttk.Scale(param_frame, from_=0.1, to=1.0, variable=self.confidence_var, orient=tk.HORIZONTAL).grid(row=0, column=1, sticky=tk.EW, padx=(5, 0))
        
        ttk.Label(param_frame, text="IOU:").grid(row=1, column=0, sticky=tk.W)
        self.iou_var = tk.DoubleVar(value=self.config['model']['iou_threshold'])
        ttk.Scale(param_frame, from_=0.1, to=1.0, variable=self.iou_var, orient=tk.HORIZONTAL).grid(row=1, column=1, sticky=tk.EW, padx=(5, 0))
        
        param_frame.columnconfigure(1, weight=1)
        
    def create_region_controls(self, parent):
        """创建区域控制区域"""
        region_frame = ttk.LabelFrame(parent, text="捕获区域", padding=5)
        region_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.region_info = ttk.Label(region_frame, text="未设置", foreground='red')
        self.region_info.pack(anchor=tk.W)
        
        ttk.Button(region_frame, text="重置区域", command=self.reset_capture_region).pack(fill=tk.X, pady=(5, 0))
        
    def create_stats_controls(self, parent):
        """创建统计信息区域"""
        stats_frame = ttk.LabelFrame(parent, text="检测统计", padding=5)
        stats_frame.pack(fill=tk.X)
        
        # 统计标签
        self.stats_labels = {}
        stats_items = [
            ('detection_count', '检测次数:', '0'),
            ('avg_time', '平均耗时:', '0ms'),
            ('fps', 'FPS:', '0'),
            ('total_cards', '总牌数:', '0'),
            ('accuracy', '准确率:', '0%')
        ]
        
        for i, (key, label, default_value) in enumerate(stats_items):
            ttk.Label(stats_frame, text=label).grid(row=i, column=0, sticky=tk.W)
            self.stats_labels[key] = ttk.Label(stats_frame, text=default_value)
            self.stats_labels[key].grid(row=i, column=1, sticky=tk.W, padx=(5, 0))
            
    def create_display_panel(self, parent):
        """创建显示面板"""
        display_frame = ttk.LabelFrame(parent, text="实时显示", padding=10)
        display_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # 图像显示
        self.image_label = ttk.Label(display_frame, text="等待开始检测...", anchor=tk.CENTER)
        self.image_label.pack(fill=tk.BOTH, expand=True)
        
        # 检测信息覆盖
        self.info_overlay = tk.Label(display_frame, text="", bg='black', fg='white', font=('Arial', 12))
        self.info_overlay.place(relx=0.5, rely=0.1, anchor=tk.CENTER)
        
    def create_result_panel(self, parent):
        """创建结果显示面板"""
        result_frame = ttk.LabelFrame(parent, text="检测结果", padding=10)
        result_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))
        
        # 结果显示区域
        self.result_text = tk.Text(result_frame, height=8, width=80)
        self.result_text.pack(fill=tk.BOTH, expand=True)
        
        # 滚动条
        scrollbar = ttk.Scrollbar(result_frame, orient=tk.VERTICAL, command=self.result_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.result_text.configure(yscrollcommand=scrollbar.set)
        
        # 底部按钮
        button_frame = ttk.Frame(result_frame)
        button_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Button(button_frame, text="清空结果", command=self.clear_results).pack(side=tk.LEFT)
        ttk.Button(button_frame, text="保存结果", command=self.save_results).pack(side=tk.LEFT, padx=(5, 0))
        ttk.Button(button_frame, text="导出JSON", command=self.export_json).pack(side=tk.LEFT, padx=(5, 0))
        ttk.Button(button_frame, text="实时统计", command=self.show_real_time_stats).pack(side=tk.RIGHT)
        ttk.Button(button_frame, text="模型信息", command=self.show_model_info).pack(side=tk.RIGHT, padx=(5, 0))
        
    def create_status_bar(self):
        """创建状态栏"""
        status_frame = ttk.Frame(self.root)
        status_frame.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.status_bar = ttk.Label(status_frame, text="就绪", relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(side=tk.LEFT, fill=tk.X, expand=True)
        

        
    def browse_model(self):
        """浏览选择模型文件"""
        filename = filedialog.askopenfilename(
            title="选择YOLOv8模型文件",
            filetypes=[("PyTorch模型", "*.pt"), ("所有文件", "*.*")]
        )
        if filename:
            self.model_path_var.set(filename)
            self.model_path = filename
            
    def load_model(self):
        """加载YOLOv8模型"""
        try:
            model_path = self.model_path_var.get()
            if not os.path.exists(model_path):
                messagebox.showerror("错误", f"模型文件不存在: {model_path}")
                return
                
            # 设置设备
            device = self.config['model']['device']
            if device == 'auto':
                device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
                
            # 记录设备信息
            device_info = f"GPU: {torch.cuda.get_device_name(0)}" if 'cuda' in device else "CPU"
            self.log_result(f"使用设备: {device_info}")
            
            # 加载模型
            self.model = YOLO(model_path)
            
            # 获取优化配置
            optimization_config = self.config['model'].get('optimization', {})
            
            # 使用半精度推理加速 (如果支持CUDA且启用)
            if 'cuda' in device and optimization_config.get('enable_fp16', True):
                self.model.fp16 = True
                self.log_result("启用半精度推理 (FP16)")
                
            # 将模型移动到指定设备
            self.model.to(device)
            
            # 预热模型 
            if 'cuda' in device and optimization_config.get('enable_warmup', True):
                warmup_iterations = optimization_config.get('warmup_iterations', 10)
                self.log_result(f"开始模型预热... (迭代次数: {warmup_iterations})")
                try:
                    # 创建虚拟输入进行预热
                    input_size = optimization_config.get('input_size', [640, 640])
                    # 使用torch.rand生成0-1范围的归一化数据，避免归一化警告
                    dummy_input = torch.rand(1, 3, input_size[0], input_size[1]).to(device)
                    
                    for i in range(warmup_iterations):
                        with torch.no_grad():  # 不计算梯度
                            _ = self.model(dummy_input)
                        if i % max(1, warmup_iterations // 3) == 0:  # 显示预热进度
                            self.log_result(f"模型预热进度: {i+1}/{warmup_iterations}")
                    
                    # 清理GPU内存
                    del dummy_input
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    self.log_result("模型预热完成")
                except Exception as e:
                    self.log_result(f"模型预热失败: {str(e)}")
            
            # 设置模型推理参数
            self.model.conf = self.config['model']['confidence_threshold']
            self.model.iou = self.config['model']['iou_threshold']
            
            # 显示模型信息
            model_info = f"模型加载成功: {os.path.basename(model_path)} | 设备: {device_info}"
            if 'cuda' in device:
                model_info += " | 半精度: 启用"
            
            self.model_status_label.config(text="已加载", foreground='green')
            self.status_bar.config(text=model_info)
            
            # 更新优化状态显示
            optimization_text = f"优化: FP16={'启用' if 'cuda' in device and optimization_config.get('enable_fp16', True) else '禁用'}"
            if 'cuda' in device and optimization_config.get('enable_warmup', True):
                optimization_text += f", 预热={optimization_config.get('warmup_iterations', 10)}次"
            self.optimization_status_label.config(text=optimization_text, foreground='green')
            
            self.log_result("模型加载成功")
            
            messagebox.showinfo("成功", f"模型加载成功！\n设备: {device_info}")
            
        except Exception as e:
            error_msg = f"模型加载失败: {str(e)}"
            self.model_status_label.config(text="加载失败", foreground='red')
            self.status_bar.config(text=error_msg)
            self.log_result(error_msg)
            messagebox.showerror("错误", error_msg)
            
    def reload_model(self):
        """重新加载模型"""
        if self.is_detecting:
            messagebox.showwarning("警告", "请先停止检测再重新加载模型")
            return
        self.load_model()
        
    def select_capture_region(self):
        """选择屏幕捕获区域"""
        self.root.withdraw()
        
        # 创建区域选择窗口
        region_window = tk.Toplevel()
        region_window.title("选择捕获区域")
        region_window.attributes('-fullscreen', True)
        region_window.attributes('-alpha', 0.3)
        region_window.configure(bg='black')
        
        # 创建画布
        canvas = tk.Canvas(region_window, bg='black', highlightthickness=0)
        canvas.pack(fill=tk.BOTH, expand=True)
        
        start_x, start_y = 0, 0
        rect_id = None
        
        def on_mouse_down(event):
            nonlocal start_x, start_y
            start_x, start_y = event.x, event.y
            
        def on_mouse_move(event):
            nonlocal rect_id
            if rect_id:
                canvas.delete(rect_id)
            rect_id = canvas.create_rectangle(
                start_x, start_y, event.x, event.y,
                outline='red', width=2
            )
            
        def on_mouse_up(event):
            nonlocal rect_id
            if rect_id:
                x1, y1, x2, y2 = canvas.coords(rect_id)
                x, y = min(x1, x2), min(y1, y2)
                width, height = abs(x2 - x1), abs(y2 - y1)
                
                self.capture_region = (int(x), int(y), int(width), int(height))
                self.region_info.config(text=f"({x}, {y}) {width}x{height}", foreground='green')
                
                region_window.destroy()
                self.root.deiconify()
                self.log_result(f"设置捕获区域: ({x}, {y}) {width}x{height}")
                
        canvas.bind('<Button-1>', on_mouse_down)
        canvas.bind('<B1-Motion>', on_mouse_move)
        canvas.bind('<ButtonRelease-1>', on_mouse_up)
        
        # 说明文字
        instruction = tk.Label(region_window, text="按住鼠标左键拖动选择捕获区域，松开确认", 
                             bg='black', fg='white', font=('Arial', 16))
        instruction.place(relx=0.5, rely=0.1, anchor=tk.CENTER)
        
    def reset_capture_region(self):
        """重置捕获区域"""
        self.capture_region = None
        self.region_info.config(text="未设置", foreground='red')
        self.log_result("重置捕获区域")
        
    def toggle_detection(self):
        """开始/停止检测"""
        if not self.model:
            messagebox.showerror("错误", "请先加载模型")
            return
            
        if not self.capture_region:
            messagebox.showerror("错误", "请先选择捕获区域")
            return
            
        if self.is_detecting:
            self.stop_detection()
        else:
            self.start_detection()
            
    def start_detection(self):
        """开始检测"""
        self.is_detecting = True
        self.start_stop_btn.config(text="停止检测")
        self.status_bar.config(text="检测中...")
        
        self.detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
        self.detection_thread.start()
        
        self.log_result("开始实时检测")
        
    def stop_detection(self):
        """停止检测"""
        self.is_detecting = False
        self.start_stop_btn.config(text="开始检测")
        self.status_bar.config(text="检测已停止")
        
        if self.detection_thread:
            self.detection_thread.join(timeout=1)
            
        self.log_result("停止检测")
        
    def detection_loop(self):
        """检测循环"""
        detection_count = 0
        total_time = 0
        fps_counter = 0
        last_fps_time = time.time()
        
        while self.is_detecting:
            try:
                start_time = time.time()
                
                # 捕获屏幕区域
                x, y, w, h = self.capture_region
                screenshot = ImageGrab.grab(bbox=(x, y, x + w, y + h))
                screenshot_np = np.array(screenshot)
                
                # 转换为BGR格式
                if len(screenshot_np.shape) == 3:
                    screenshot_np = cv2.cvtColor(screenshot_np, cv2.COLOR_RGB2BGR)
                
                # 模型推理
                confidence = self.confidence_var.get()
                iou = self.iou_var.get()
                results = self.model(screenshot_np, conf=confidence, iou=iou)
                
                # 处理结果
                detection_time = (time.time() - start_time) * 1000
                total_time += detection_time
                detection_count += 1
                fps_counter += 1
                
                # 计算FPS
                current_time = time.time()
                if current_time - last_fps_time >= 1.0:
                    fps = fps_counter / (current_time - last_fps_time)
                    self.root.after(0, lambda: self.update_fps_display(fps))
                    fps_counter = 0
                    last_fps_time = current_time
                
                # 更新统计信息
                self.root.after(0, lambda: self.update_stats_display(detection_count, total_time))
                
                # 处理检测结果
                self.process_results(results[0], screenshot_np, detection_time)
                
                # 控制检测频率
                time.sleep(self.config['detection']['capture_interval'])
                
            except Exception as e:
                self.log_result(f"检测错误: {str(e)}")
                time.sleep(1)
                
    def update_fps_display(self, fps):
        """更新FPS显示"""
        self.stats_labels['fps'].config(text=f"{fps:.1f}")
        
    def update_stats_display(self, detection_count, total_time):
        """更新统计显示"""
        self.stats_labels['detection_count'].config(text=str(detection_count))
        if detection_count > 0:
            avg_time = total_time / detection_count
            self.stats_labels['avg_time'].config(text=f"{avg_time:.1f}ms")
            
    def process_results(self, result, image, detection_time):
        """处理检测结果"""
        # 绘制检测结果
        annotated_image = result.plot()
        
        # 获取检测到的麻将牌
        detected_cards = []
        try:
            if result.boxes is not None:
                for box in result.boxes:
                    try:
                        if box.conf > 0.5:  # 置信度阈值
                            class_id = int(box.cls[0])
                            confidence = float(box.conf[0])
                            bbox = box.xyxy[0].cpu().numpy()  # bbox格式：[x1, y1, x2, y2]（左上角x/y，右下角x/y）
                            
                            # 验证bbox数据
                            if not isinstance(bbox, np.ndarray) or len(bbox) != 4:
                                self.log_result(f"警告：无效的bbox数据: {type(bbox)} {bbox}")
                                continue
                            
                            card_name = self.class_names[class_id]
                            center_x = float((bbox[0] + bbox[2]) / 2)  # 确保是Python float类型
                            
                            detected_cards.append({
                                'name': card_name,
                                'confidence': confidence,
                                'bbox': bbox.tolist(),
                                'center_x': center_x
                            })
                    except Exception as e:
                        self.log_result(f"处理单个检测框时出错: {str(e)}")
                        continue
        except Exception as e:
            self.log_result(f"处理检测结果时出错: {str(e)}")
            detected_cards = []
        
        # 直接使用检测结果，不进行碰/杠牌过滤
        self.latest_results = detected_cards
        
        # 验证记录结构并添加到历史记录
        record = {
            'timestamp': datetime.now().isoformat(),
            'cards': detected_cards,  # 存检测数据
            'detection_time': detection_time
        }
        
        # 验证记录结构
        if self.validate_record_structure(record):
            self.detection_history.append(record)
        else:
            self.log_result("警告：记录结构验证失败，跳过添加")

        # 转换为PIL图像格式
        image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        
        # 使用PIL绘制中文文本
        draw = ImageDraw.Draw(pil_image)
        
        # 尝试加载中文字体
        try:
            # 加载中文字体
            font_paths = [
                "C:/Windows/Fonts/simhei.ttf",  # 黑体
                "C:/Windows/Fonts/simsun.ttc",  # 宋体
                "C:/Windows/Fonts/msyh.ttc",    # 微软雅黑
            ]
            font = None
            for path in font_paths:
                if os.path.exists(path):
                    font = ImageFont.truetype(path, 20)
                    break
            if font is None:
                # 如果没有找到字体，使用默认字体（可能不支持中文）
                font = ImageFont.load_default()
        except:
            font = ImageFont.load_default()
        
        # 在图像上添加检测信息
        info_text = f"检测到 {len(detected_cards)} 张牌 | 耗时: {detection_time:.1f}ms"
        draw.text((10, 30), info_text, fill=(0, 255, 0), font=font)

        # 调整图像大小以适应显示区域
        display_width = 800
        display_height = 600
        pil_image.thumbnail((display_width, display_height), Image.Resampling.LANCZOS)
        
        tk_image = ImageTk.PhotoImage(pil_image)
        
        # 更新图像显示
        self.image_label.configure(image=tk_image, text="")
        self.image_label.image = tk_image  # 保持引用
        
        # 更新结果显示
        self.update_result_display(detected_cards, detection_time)
        
        # 更新总牌数统计
        try:
            total_cards = 0
            for record in self.detection_history:
                if isinstance(record, dict) and 'cards' in record and isinstance(record['cards'], list):
                    total_cards += len(record['cards'])
                else:
                    # 记录结构不正确，跳过或记录错误
                    self.log_result(f"警告：检测到无效的记录结构: {type(record)}")
            self.stats_labels['total_cards'].config(text=str(total_cards))
        except Exception as e:
            self.log_result(f"计算总牌数时出错: {str(e)}")
            self.stats_labels['total_cards'].config(text="错误")
        
        # 限制历史记录数量
        max_history = self.config['detection']['max_history']
        if len(self.detection_history) > max_history:
            self.detection_history = self.detection_history[-max_history:]
    

    
    def validate_record_structure(self, record):
        """验证记录数据结构是否正确"""
        try:
            # 检查基本结构
            if not isinstance(record, dict):
                return False
            
            # 检查必需字段
            required_fields = ['timestamp', 'cards', 'detection_time']
            for field in required_fields:
                if field not in record:
                    return False
            
            # 检查字段类型
            if not isinstance(record['timestamp'], str):
                return False
            
            if not isinstance(record['cards'], list):
                return False
            
            if not isinstance(record['detection_time'], (int, float)):
                return False
            
            # 检查cards列表中的每个元素
            for card in record['cards']:
                if not isinstance(card, dict):
                    return False
                
                card_required_fields = ['name', 'confidence', 'bbox', 'center_x']
                for card_field in card_required_fields:
                    if card_field not in card:
                        return False
                
                if not isinstance(card['name'], str):
                    return False
                
                if not isinstance(card['confidence'], (int, float)):
                    return False
                
                if not isinstance(card['bbox'], list) or len(card['bbox']) != 4:
                    return False
                
                if not isinstance(card['center_x'], (int, float)):
                    return False
            
            return True
            
        except Exception as e:
            self.log_result(f"记录结构验证出错: {str(e)}")
            return False
    
        
    def update_result_display(self, detected_cards, detection_time):
        """更新结果显示"""
        # 清空之前的结果
        self.result_text.delete(1.0, tk.END)
        
        # 显示检测统计
        stats_text = f"检测时间: {datetime.now().strftime('%H:%M:%S')}\n"
        stats_text += f"检测耗时: {detection_time:.1f}ms\n"
        stats_text += f"检测到牌数: {len(detected_cards)}\n"
        stats_text += "-" * 50 + "\n\n"
        
        # 显示检测到的牌
        if detected_cards:
            stats_text += "检测结果:\n"
            for i, card in enumerate(detected_cards, 1):
                stats_text += f"{i}. {card['name']} (置信度: {card['confidence']:.2f})\n"
                bbox = card['bbox']
                stats_text += f"   位置: ({bbox[0]:.1f}, {bbox[1]:.1f}) -> ({bbox[2]:.1f}, {bbox[3]:.1f})\n\n"
        else:
            stats_text += "未检测到麻将牌\n"
            
        self.result_text.insert(tk.END, stats_text)
        self.result_text.see(tk.END)
        
    def log_result(self, message):
        """记录日志"""
        timestamp = datetime.now().strftime('%H:%M:%S')
        log_message = f"[{timestamp}] {message}\n"
        self.result_text.insert(tk.END, log_message)
        self.result_text.see(tk.END)
        self.logger.info(message)
        
    def clear_results(self):
        """清空结果显示"""
        self.result_text.delete(1.0, tk.END)
        self.detection_history.clear()
        self.log_result("检测结果已清空")
        
    def save_results(self):
        """保存检测结果到文件"""
        if not self.detection_history:
            messagebox.showwarning("警告", "没有检测结果可保存")
            return
            
        filename = filedialog.asksaveasfilename(
            title="保存检测结果",
            defaultextension=".txt",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")]
        )
        
        if filename:
            try:
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write("麻将手牌检测结果\n")
                    f.write("=" * 50 + "\n\n")
                    
                    for record in self.detection_history:
                        f.write(f"时间: {record['timestamp']}\n")
                        f.write(f"检测耗时: {record['detection_time']:.1f}ms\n")
                        f.write(f"检测到牌数: {len(record['cards'])}\n")
                        
                        if record['cards']:
                            f.write("检测结果:\n")
                            for card in record['cards']:
                                f.write(f"  - {card['name']} (置信度: {card['confidence']:.2f})\n")
                        else:
                            f.write("未检测到麻将牌\n")
                        f.write("-" * 30 + "\n\n")
                        
                messagebox.showinfo("成功", f"结果已保存到: {filename}")
                self.log_result(f"结果已保存到: {filename}")
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {str(e)}")
                
    def export_json(self):
        """导出检测结果为JSON格式"""
        # 添加调试信息
        self.log_result(f"导出JSON - detection_history长度: {len(self.detection_history)}")
        self.log_result(f"导出JSON - detection_history类型: {type(self.detection_history)}")
        
        if not self.detection_history:
            messagebox.showwarning("警告", "没有检测结果可导出")
            self.log_result("导出JSON失败：detection_history为空")
            return
            
        filename = filedialog.asksaveasfilename(
            title="导出JSON结果",
            defaultextension=".json",
            filetypes=[("JSON文件", "*.json"), ("所有文件", "*.*")]
        )
        
        if filename:
            try:
                # 创建可序列化的数据副本
                serializable_history = []
                for record in self.detection_history:
                    serializable_record = {
                        'timestamp': record['timestamp'],
                        'detection_time': float(record['detection_time']),  # 转换为Python float
                        'cards': []
                    }
                    
                    for card in record['cards']:
                        serializable_card = {
                            'name': card['name'],
                            'confidence': float(card['confidence']),  # 转换为Python float
                            'bbox': [float(x) for x in card['bbox']],  # 转换为Python float列表
                            'center_x': float(card['center_x'])  # 转换为Python float
                        }
                        serializable_record['cards'].append(serializable_card)
                    
                    serializable_history.append(serializable_record)
                
                export_data = {
                    'export_time': datetime.now().isoformat(),
                    'model_path': self.model_path,
                    'capture_region': self.capture_region,
                    'class_names': self.class_names,
                    'detection_history': serializable_history,
                    'statistics': {
                        'total_detections': self.stats['total_detections'],
                        'total_time': float(self.stats['total_time']) if isinstance(self.stats['total_time'], (np.floating, float)) else 0.0,
                        'fps_history': [float(x) for x in self.stats['fps_history']] if self.stats['fps_history'] else [],
                        'accuracy_history': [float(x) for x in self.stats['accuracy_history']] if self.stats['accuracy_history'] else []
                    }
                }
                
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(export_data, f, ensure_ascii=False, indent=2)
                    
                messagebox.showinfo("成功", f"JSON结果已导出到: {filename}")
                self.log_result(f"JSON结果已导出到: {filename}")
            except Exception as e:
                messagebox.showerror("错误", f"导出失败: {str(e)}")
                self.log_result(f"导出JSON失败: {str(e)}")
                

        
    def show_help(self):
        """显示帮助信息"""
        help_text = """
麻将手牌识别Demo使用说明：

1. 加载模型：选择训练好的YOLOv8模型文件
2. 选择捕获区域：点击"选择捕获区域"按钮，在屏幕上拖动选择要检测的区域
3. 开始检测：点击"开始检测"按钮开始实时检测
4. 查看结果：在右侧实时显示检测结果和统计信息
5. 保存结果：可以将检测结果保存为文本或JSON格式

注意事项：
- 确保模型文件路径正确
- 选择合适的捕获区域以提高检测精度
- 可以调整置信度和IOU阈值来优化检测效果
        """
        messagebox.showinfo("使用说明", help_text)
        
    def show_about(self):
        """显示关于信息"""
        about_text = f"""
麻将手牌识别Demo v1.0.0

基于YOLOv8的实时麻将手牌识别系统

功能特性：
- 实时屏幕捕获
- 高精度手牌识别
- 可视化结果显示
- 检测结果导出
- 性能统计监控

技术支持：YOLOv8 + PyTorch
        """
        messagebox.showinfo("关于", about_text)
        
    def show_real_time_stats(self):
        """显示实时统计信息"""
        if not self.detection_history:
            messagebox.showwarning("警告", "没有检测数据可显示")
            return
            
        # 创建统计窗口
        stats_window = tk.Toplevel(self.root)
        stats_window.title("实时统计信息")
        stats_window.geometry("600x400")
        
        # 统计内容
        stats_text = tk.Text(stats_window, wrap=tk.WORD)
        stats_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 计算统计信息
        total_detections = len(self.detection_history)
        
        # 安全计算总牌数
        total_cards = 0
        valid_records = 0
        total_time = 0
        
        for record in self.detection_history:
            if isinstance(record, dict) and 'cards' in record and isinstance(record['cards'], list):
                total_cards += len(record['cards'])
                valid_records += 1
                if 'detection_time' in record and isinstance(record['detection_time'], (int, float)):
                    total_time += record['detection_time']
        
        avg_time = total_time / valid_records if valid_records > 0 else 0
        
        stats_content = f"""
实时统计信息
{'='*50}

检测统计：
- 总检测次数: {total_detections}
- 总检测牌数: {total_cards}
- 平均检测耗时: {avg_time:.2f}ms

最近检测记录：
"""
        
        # 显示最近10次检测
        recent_records = self.detection_history[-10:]
        for i, record in enumerate(recent_records, 1):
            stats_content += f"\n{i}. 时间: {record['timestamp'][11:19]}"
            stats_content += f" | 牌数: {len(record['cards'])}"
            stats_content += f" | 耗时: {record['detection_time']:.1f}ms"
            
        stats_text.insert(tk.END, stats_content)
        stats_text.config(state=tk.DISABLED)
        
    def show_model_info(self):
        """显示模型详细信息"""
        if not self.model:
            messagebox.showwarning("警告", "请先加载模型")
            return
            
        # 获取设备信息
        device = self.config['model']['device']
        if device == 'auto':
            device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            
        # 获取优化配置
        optimization_config = self.config['model'].get('optimization', {})
        
        # 构建模型信息
        model_info = f"""
模型详细信息
{'='*50}

基本信息:
- 模型路径: {self.model_path}
- 当前设备: {device}
- 模型状态: 已加载

优化配置:
- 半精度推理 (FP16): {'启用' if 'cuda' in device and optimization_config.get('enable_fp16', True) else '禁用'}
- 模型预热: {'启用' if 'cuda' in device and optimization_config.get('enable_warmup', True) else '禁用'}
- 预热迭代次数: {optimization_config.get('warmup_iterations', 10)}
- 输入尺寸: {optimization_config.get('input_size', [640, 640])}
- 批次大小: {optimization_config.get('batch_size', 1)}

检测参数:
- 置信度阈值: {self.config['model']['confidence_threshold']}
- IOU阈值: {self.config['model']['iou_threshold']}

系统信息:
- CUDA可用: {'是' if torch.cuda.is_available() else '否'}
- GPU数量: {torch.cuda.device_count() if torch.cuda.is_available() else 0}
"""
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            model_info += f"- 当前GPU: {gpu_name}\n"
            model_info += f"- GPU显存: {gpu_memory:.1f} GB\n"
            
        messagebox.showinfo("模型信息", model_info)
        
    def run(self):
        """运行应用程序"""
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.stop_detection()
        finally:
            if self.is_detecting:
                self.stop_detection()

if __name__ == "__main__":
    app = EnhancedMahjongDetector()
    app.run()
