# -*- coding: utf-8 -*-
"""
YOLOv8 麻将手牌识别模型训练脚本
"""

import os
import yaml
from ultralytics import YOLO
import torch

# os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 使用GPU 0 


def train_yolo_model():
    """训练YOLOv8模型"""

    print("开始训练YOLOv8麻将手牌识别模型...")

    # 详细的CUDA检查
    print("=== CUDA状态检查 ===")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            print(f"GPU {i}: {gpu_name} ({gpu_memory:.2f} GB)")
    
    # 检查CUDA是否可用
    if torch.cuda.is_available():
        device = 'cuda:0'  # 明确指定使用GPU 0
        print(f"\n✅ CUDA可用，强制使用设备: {device}")
        
        # 检查GPU内存
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        free_memory = torch.cuda.memory_reserved(0) / (1024**3)
        print(f"GPU总内存: {gpu_memory:.2f} GB")
        print(f"GPU已用内存: {free_memory:.2f} GB")
        
        # 如果GPU内存不足，调整批次大小
        if gpu_memory < 4.0:  # 小于4GB
            print("⚠️  GPU内存较小，建议减小批次大小")
    else:
        device = 'cpu'
        print(f"\n❌ CUDA不可用，使用设备: {device}")

    # 加载预训练模型
    model = YOLO('yolov8n.pt')  # 使用nano版本，训练更快

    # 训练参数配置 - 使用YOLOv8支持的参数
    # 根据GPU内存调整批次大小
    if device.startswith('cuda') and torch.cuda.get_device_properties(0).total_memory < 4 * (1024**3):
        batch_size = 8  # 3GB显存使用较小批次
        print(f"⚠️  检测到GPU内存较小，调整批次大小为: {batch_size}")
    else:
        batch_size = 16
    
    train_args = {
        'data': 'dataset.yaml',  # 数据集配置文件
        'epochs': 100,  # 训练轮数
        'imgsz': 640,  # 输入图像尺寸
        'batch': batch_size,  # 动态调整的批次大小
        'device': device,  # 训练设备
        'workers': 2,  # 减少工作线程数，节省内存
        'patience': 20,  # 早停耐心值
        'save': True,  # 保存模型
        'save_period': 10,  # 每10轮保存一次
        'cache': False,  # 是否缓存图像
        'lr0': 0.01,  # 初始学习率
        'lrf': 0.01,  # 最终学习率
        'momentum': 0.937,  # 动量
        'weight_decay': 0.0005,  # 权重衰减
        'warmup_epochs': 3,  # 预热轮数
        'warmup_momentum': 0.8,  # 预热动量
        'warmup_bias_lr': 0.1,  # 预热偏置学习率
        'box': 7.5,  # 边界框损失权重
        'cls': 0.5,  # 分类损失权重
        'dfl': 1.5,  # DFL损失权重
        'val': True,  # 训练期间验证
        'plots': True,  # 保存训练图表
    }

    try:
        # 开始训练
        results = model.train(**train_args)

        print("训练完成！")
        print(f"最佳模型保存在: {results.save_dir}")

        # 验证模型
        print("开始验证模型...")
        val_results = model.val()

        # 打印验证结果
        print(f"验证结果:")
        print(f"mAP50: {val_results.box.map50:.4f}")
        print(f"mAP50-95: {val_results.box.map:.4f}")
        print(f"Precision: {val_results.box.mp:.4f}")
        print(f"Recall: {val_results.box.mr:.4f}")

        return model, results

    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        return None, None


def main():
    """主函数"""

    # 检查数据集配置文件是否存在
    if not os.path.exists('dataset.yaml'):
        print("错误: 找不到 dataset.yaml 配置文件")
        return

    # 检查训练数据是否存在
    train_images_dir = 'dataset/images/train'
    train_labels_dir = 'dataset/labels/train'

    if not os.path.exists(train_images_dir) or not os.path.exists(train_labels_dir):
        print("错误: 找不到训练数据目录")
        return

    # 统计训练数据数量
    num_images = len([f for f in os.listdir(train_images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
    num_labels = len([f for f in os.listdir(train_labels_dir) if f.endswith('.txt')])

    print(f"找到 {num_images} 张训练图像")
    print(f"找到 {num_labels} 个标注文件")

    if num_images == 0 or num_labels == 0:
        print("错误: 没有找到训练数据")
        return

    # 开始训练
    model, results = train_yolo_model()

    if model is not None:
        print("训练成功完成！")
        print("您可以使用以下命令进行推理:")
        print("python detect_mahjong.py --model runs/detect/train/weights/best.pt --source your_image.jpg")
    else:
        print("训练失败，请检查错误信息")


if __name__ == "__main__":
    main()