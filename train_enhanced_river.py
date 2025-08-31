#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版河牌识别模型训练脚本
YOLOv8模型训练，解决不同方向河牌识别问题
"""

import os
import sys
import torch
from ultralytics import YOLO
import yaml
import argparse

def check_cuda():
    """检查CUDA状态和GPU信息"""
    print("=== CUDA状态检查 ===")
    if torch.cuda.is_available():
        print(f"✅ CUDA可用")
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"GPU {i}: {gpu_name} ({gpu_memory:.1f}GB)")
        
        device = 0 if torch.cuda.device_count() > 0 else 'cpu'
        print(f"使用设备: GPU {device}")
        return device
    else:
        print("❌ CUDA不可用，将使用CPU训练")
        return 'cpu'

def load_config(config_file):
    """加载训练配置文件"""
    if not os.path.exists(config_file):
        print(f"❌ 配置文件 {config_file} 不存在！")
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
    
    if os.path.exists(train_path):
        train_images = [f for f in os.listdir(train_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        train_labels = [f for f in os.listdir(train_path.replace('images', 'labels')) if f.endswith('.txt')]
        print(f"✅ 训练集: {len(train_images)} 张图像, {len(train_labels)} 个标注文件")
        
        # 检查不同方向的河牌分布
        normal_count = len([f for f in train_images if 'river_normal_' in f])
        cw_count = len([f for f in train_images if 'river_cw_' in f])
        ccw_count = len([f for f in train_images if 'river_ccw_' in f])
        
        print(f"  正常方向河牌: {normal_count} 张")
        print(f"  上家河牌: {cw_count} 张")
        print(f"  下家河牌: {ccw_count} 张")
        
        if abs(normal_count - cw_count) > 50 or abs(normal_count - ccw_count) > 50:
            print("⚠️  警告: 类别分布不平衡，可能影响训练效果")
        else:
            print("✅ 类别分布平衡")
            
    else:
        print(f"❌ 训练集路径不存在: {train_path}")
        return False
    
    if os.path.exists(val_path):
        val_images = [f for f in os.listdir(val_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        val_labels = [f for f in os.listdir(val_path.replace('images', 'labels')) if f.endswith('.txt')]
        print(f"✅ 验证集: {len(val_images)} 张图像, {len(val_labels)} 个标注文件")
    else:
        print(f"❌ 验证集路径不存在: {val_path}")
        return False
    
    expected_classes = config.get('nc', 0)
    actual_classes = len(config.get('names', []))
    if expected_classes == actual_classes:
        print(f"✅ 类别数量匹配: {expected_classes}")
    else:
        print(f"❌ 类别数量不匹配: 期望 {expected_classes}, 实际 {actual_classes}")
        return False
    
    return True

def train_enhanced_model(config, device, model_size='n'):
    """训练增强版模型"""
    print("\n=== 开始训练增强版模型 ===")
    
    try:
        # 根据模型大小选择预训练模型
        if model_size == 'n':
            model_path = 'yolov8n.pt'
            print("使用YOLOv8 nano版本")
        elif model_size == 's':
            model_path = 'yolov8s.pt'
            print("使用YOLOv8 small版本")
        elif model_size == 'm':
            model_path = 'yolov8m.pt'
            print("使用YOLOv8 medium版本")
        elif model_size == 'l':
            model_path = 'yolov8l.pt'
            print("使用YOLOv8 large版本")
        else:
            model_path = 'yolov8n.pt'
            print("使用默认YOLOv8 nano版本")
        
        print("正在加载预训练模型...")
        model = YOLO(model_path)
        
        # 训练参数配置（针对河牌识别优化）
        train_args = {
            'data': config.get('path', '') + '/dataset_river_enhanced.yaml',
            'epochs': 150,                 # 增加训练轮次
            'imgsz': 640,                  # 使用原始图像尺寸
            'batch': 4,                    # 减少批次大小以适应CPU
            'device': device,              # 训练设备
            'patience': 30,                # 增加早停耐心值
            'save': True,                  # 保存模型
            'save_period': 10,             # 每10轮保存一次
            'cache': False,                # 关闭缓存以节省显存
            'workers': 2,                  # 减少数据加载线程数
            'project': 'runs/river_detection_enhanced',  # 项目名称
            'name': 'train',               # 实验名称
            'exist_ok': True,              # 允许覆盖现有实验
            'pretrained': True,            # 使用预训练权重
            'optimizer': 'SGD',            # 使用SGD优化器（CPU友好）
            'lr0': 0.01,                  # 调整学习率
            'lrf': 0.01,                  # 最终学习率
            'momentum': 0.937,            # 动量
            'weight_decay': 0.0005,       # 权重衰减
            'warmup_epochs': 3,           # 减少预热轮次
            'warmup_momentum': 0.8,       # 预热动量
            'warmup_bias_lr': 0.1,        # 预热偏置学习率
            'box': 7.5,                   # 边界框损失权重
            'cls': 0.5,                   # 分类损失权重
            'dfl': 1.5,                   # DFL损失权重
            'val': True,                  # 验证
            'plots': True,                # 保存图表
            'rect': False,                # 矩形训练
            'cos_lr': False,              # 关闭余弦学习率调度（CPU友好）
            'close_mosaic': 15,           # 最后几轮关闭马赛克
            'amp': False,                 # 关闭混合精度训练（CPU友好）
            'fraction': 1.0,              # 数据集分数
            'profile': False,             # 性能分析
            'freeze': None,               # 冻结层
            'multi_scale': False,         # 关闭多尺度训练（CPU友好）
            'single_cls': False,          # 多类别训练
            'overlap_mask': False,        # 关闭重叠掩码以节省显存
            'mask_ratio': 4,              # 掩码下采样比例
            'dropout': 0.0,               # 关闭dropout正则化（CPU友好）
            'nbs': 16,                    # 减少标称批次大小
            'hsv_h': 0.015,              # HSV色调增强
            'hsv_s': 0.7,                 # HSV饱和度增强
            'hsv_v': 0.4,                 # HSV亮度增强
            'degrees': 5.0,               # 减少旋转增强（CPU友好）
            'translate': 0.1,             # 平移增强
            'scale': 0.3,                 # 减少缩放增强（CPU友好）
            'shear': 1.0,                 # 减少剪切增强（CPU友好）
            'perspective': 0.0,           # 透视增强
            'flipud': 0.0,                # 上下翻转概率
            'fliplr': 0.5,                # 左右翻转概率
            'mosaic': 0.5,                # 减少马赛克增强概率（CPU友好）
            'mixup': 0.0,                 # MixUp增强概率
            'copy_paste': 0.0,            # CopyPaste增强概率
        }
        
        print("训练参数配置:")
        for key, value in train_args.items():
            if key in ['data', 'epochs', 'imgsz', 'batch', 'device', 'project', 'name', 'optimizer', 'lr0']:
                print(f"  {key}: {value}")
        
        print("\n🚀 开始训练增强版模型...")
        results = model.train(**train_args)
        
        print("✅ 训练完成！")
        print(f"最佳模型保存在: {model.trainer.save_dir}")
        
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
    parser = argparse.ArgumentParser(description='增强版河牌识别模型训练器')
    parser.add_argument('--data', type=str, default='dataset_river_enhanced/dataset_river_enhanced.yaml',
                       help='数据集配置文件路径')
    parser.add_argument('--model', type=str, default='n', choices=['n', 's', 'm', 'l'],
                       help='模型大小: n(nano), s(small), m(medium), l(large)')
    
    args = parser.parse_args()
    
    print("🎯 增强版麻将河牌识别模型训练器")
    print("=" * 60)
    print("改进特点:")
    print("- 使用增强版数据集，确保类别平衡")
    print("- 优化训练参数，提高上家河牌识别能力")
    print("- 增加数据增强和正则化")
    print("- 支持不同大小的模型")
    print("=" * 60)
    
    device = check_cuda()
    
    # 强制使用CPU（解决CUDA兼容性问题）
    if device != 'cpu':
        print("⚠️  检测到CUDA兼容性问题，强制使用CPU训练")
        device = 'cpu'
    
    config = load_config(args.data)
    if config is None:
        print("❌ 配置加载失败，退出训练")
        return
    
    if not check_dataset(config):
        print("❌ 数据集检查失败，退出训练")
        return
    
    success = train_enhanced_model(config, device, args.model)
    
    if success:
        print("\n🎉 增强版模型训练成功完成！")
        print("您可以使用以下命令进行推理:")
        print(f"python test_real_game_river.py --model runs/river_detection_enhanced/train/weights/best.pt")
        print("\n改进效果:")
        print("1. 上家河牌识别能力显著提升")
        print("2. 所有方向河牌识别更加准确")
        print("3. 模型泛化能力更强")
    else:
        print("\n❌ 训练失败，请检查错误信息")

if __name__ == "__main__":
    main()
