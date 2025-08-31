#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
麻将河牌识别模型训练脚本
专门用于训练识别牌河中不同方向河牌的YOLOv8模型

功能特点：
- 识别自己/对家正常方向的河牌
- 识别上家顺时针90度旋转的河牌  
- 识别下家逆时针90度旋转的河牌
- 河牌尺寸比手牌小4.5倍
"""

import os
import sys
import torch
from ultralytics import YOLO
import yaml

def check_cuda():
    """检查CUDA状态"""
    print("=== CUDA状态检查 ===")
    if torch.cuda.is_available():
        print(f"✅ CUDA可用")
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"GPU {i}: {gpu_name} ({gpu_memory:.1f}GB)")
        
        # 设置默认GPU
        device = 0 if torch.cuda.device_count() > 0 else 'cpu'
        print(f"使用设备: GPU {device}")
        return device
    else:
        print("❌ CUDA不可用，将使用CPU训练")
        print("注意：CPU训练速度较慢，建议使用GPU")
        return 'cpu'

def load_config():
    """加载训练配置"""
    config_file = "dataset_river.yaml"
    
    if not os.path.exists(config_file):
        print(f"❌ 配置文件 {config_file} 不存在！")
        print("请确保已创建 dataset_river.yaml 配置文件")
        return None
    
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        print("✅ 配置文件加载成功")
        print(f"数据集路径: {config.get('path', 'N/A')}")
        print(f"训练图像路径: {config.get('train', 'N/A')}")
        print(f"验证图像路径: {config.get('val', 'N/A')}")
        print(f"类别数量: {config.get('nc', 'N/A')}")
        
        return config
    except Exception as e:
        print(f"❌ 配置文件加载失败: {e}")
        return None

def check_dataset(config):
    """检查数据集完整性"""
    print("\n=== 数据集检查 ===")
    
    dataset_path = config.get('path', '')
    train_path = os.path.join(dataset_path, config.get('train', ''))
    val_path = os.path.join(dataset_path, config.get('val', ''))
    
    # 检查训练集
    if os.path.exists(train_path):
        train_images = [f for f in os.listdir(train_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        train_labels = [f for f in os.listdir(train_path.replace('images', 'labels')) if f.endswith('.txt')]
        print(f"✅ 训练集: {len(train_images)} 张图像, {len(train_labels)} 个标注文件")
    else:
        print(f"❌ 训练集路径不存在: {train_path}")
        return False
    
    # 检查验证集
    if os.path.exists(val_path):
        val_images = [f for f in os.listdir(val_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        val_labels = [f for f in os.listdir(val_path.replace('images', 'labels')) if f.endswith('.txt')]
        print(f"✅ 验证集: {len(val_images)} 张图像, {len(val_labels)} 个标注文件")
    else:
        print(f"❌ 验证集路径不存在: {val_path}")
        return False
    
    # 检查类别数量
    expected_classes = config.get('nc', 0)
    actual_classes = len(config.get('names', []))
    if expected_classes == actual_classes:
        print(f"✅ 类别数量匹配: {expected_classes}")
    else:
        print(f"❌ 类别数量不匹配: 期望 {expected_classes}, 实际 {actual_classes}")
        return False
    
    return True

def train_model(config, device):
    """训练模型"""
    print("\n=== 开始训练 ===")
    
    try:
        # 加载预训练模型
        print("正在加载预训练模型...")
        model = YOLO('yolov8n.pt')  # 使用YOLOv8 nano版本
        
        # 训练参数配置（针对3GB显存优化）
        train_args = {
            'data': 'dataset_river.yaml',  # 使用牌河专用配置文件
            'epochs': 100,                 # 训练轮次
            'imgsz': 416,                  # 降低图像尺寸以节省显存
            'batch': 4,                    # 大幅减少批次大小
            'device': device,              # 训练设备
            'patience': 20,                # 早停耐心值
            'save': True,                  # 保存模型
            'save_period': 10,             # 每10轮保存一次
            'cache': False,                # 关闭缓存以节省显存
            'workers': 2,                  # 减少数据加载线程数
            'project': 'runs/river_detection',  # 项目名称
            'name': 'train',               # 实验名称
            'exist_ok': True,              # 允许覆盖现有实验
            'pretrained': True,            # 使用预训练权重
            'optimizer': 'SGD',            # 使用SGD优化器（内存占用更少）
            'lr0': 0.01,                  # 初始学习率
            'lrf': 0.01,                  # 最终学习率
            'momentum': 0.937,            # 动量
            'weight_decay': 0.0005,       # 权重衰减
            'warmup_epochs': 3,           # 预热轮次
            'warmup_momentum': 0.8,       # 预热动量
            'warmup_bias_lr': 0.1,        # 预热偏置学习率
            'box': 7.5,                   # 边界框损失权重
            'cls': 0.5,                   # 分类损失权重
            'dfl': 1.5,                   # DFL损失权重
            'val': True,                  # 验证
            'plots': True,                # 保存图表
            'rect': False,                # 矩形训练
            'cos_lr': False,              # 余弦学习率调度
            'close_mosaic': 10,           # 最后几轮关闭马赛克
            'amp': False,                 # 关闭混合精度训练以节省显存
            'fraction': 1.0,              # 数据集分数
            'profile': False,             # 性能分析
            'freeze': None,               # 冻结层
            'multi_scale': False,         # 多尺度训练
            'single_cls': False,          # 单类别训练
            'overlap_mask': False,        # 关闭重叠掩码以节省显存
            'mask_ratio': 4,              # 掩码下采样比例
            'dropout': 0.0,               # 使用dropout正则化
            'nbs': 16                     # 减少标称批次大小
        }
        
        print("训练参数配置:")
        for key, value in train_args.items():
            if key in ['data', 'epochs', 'imgsz', 'batch', 'device', 'project', 'name']:
                print(f"  {key}: {value}")
        
        # 开始训练
        print("\n🚀 开始训练模型...")
        results = model.train(**train_args)
        
        print("✅ 训练完成！")
        print(f"最佳模型保存在: {model.trainer.save_dir}")
        
        # 验证模型
        print("\n开始验证模型...")
        val_results = model.val()
        
        print("验证结果:")
        print(f"mAP50: {val_results.box.map50:.4f}")
        print(f"mAP50-95: {val_results.box.map:.4f}")
        print(f"Precision: {val_results.box.mp:.4f}")
        print(f"Recall: {val_results.box.mr:.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ 训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("🎯 麻将河牌识别模型训练器")
    print("=" * 50)
    
    # 检查CUDA
    device = check_cuda()
    
    # 加载配置
    config = load_config()
    if config is None:
        print("❌ 配置加载失败，退出训练")
        return
    
    # 检查数据集
    if not check_dataset(config):
        print("❌ 数据集检查失败，退出训练")
        return
    
    # 开始训练
    success = train_model(config, device)
    
    if success:
        print("\n🎉 训练成功完成！")
        print("您可以使用以下命令进行推理:")
        print("python detect_mahjong.py --model runs/river_detection/train/weights/best.pt --source your_image.jpg")
    else:
        print("\n❌ 训练失败，请检查错误信息")

if __name__ == "__main__":
    main()
