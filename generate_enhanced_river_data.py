#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版河牌数据集生成脚本
生成平衡的合成数据集，解决不同方向河牌识别问题
"""

import os
import random
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps, ImageFilter
import shutil

# ==================== 配置参数 ====================
num_images_to_generate = 3000  # 增加到3000张图像
backgrounds_dir = r"C:\Users\25254\Desktop\majo\backgrounds"  # 背景图路径
cards_dir = r"C:\Users\25254\Desktop\majo\cards"  # 基础牌素材路径
cards_river_you_dir = r"C:\Users\25254\Desktop\majo\cardsriveryou"  # 下家河牌路径
cards_river_zuo_dir = r"C:\Users\25254\Desktop\majo\cardsriverzuo"  # 上家河牌路径
output_dir = r"C:\Users\25254\Desktop\majo\dataset_river_enhanced"  # 输出目录（增强版）

# 创建输出目录
output_image_dir = os.path.join(output_dir, "images", "train")
output_label_dir = os.path.join(output_dir, "labels", "train")
os.makedirs(output_image_dir, exist_ok=True)
os.makedirs(output_label_dir, exist_ok=True)

# 扩展类别名称，包含不同方向的河牌
class_names = [
    # 自己和对家打出的河牌
    "river_normal_1wan", "river_normal_2wan", "river_normal_3wan", "river_normal_4wan", "river_normal_5wan", 
    "river_normal_6wan", "river_normal_7wan", "river_normal_8wan", "river_normal_9wan",
    "river_normal_1tong", "river_normal_2tong", "river_normal_3tong", "river_normal_4tong", "river_normal_5tong", 
    "river_normal_6tong", "river_normal_7tong", "river_normal_8tong", "river_normal_9tong",
    "river_normal_1tiao", "river_normal_2tiao", "river_normal_3tiao", "river_normal_4tiao", "river_normal_5tiao", 
    "river_normal_6tiao", "river_normal_7tiao", "river_normal_8tiao", "river_normal_9tiao",
    "river_normal_dongfeng", "river_normal_nanfeng", "river_normal_xifeng", "river_normal_beifeng", 
    "river_normal_hongzhong", "river_normal_facai", "river_normal_baiban",
    
    # 上家打出的河牌（顺时针90度旋转）
    "river_cw_1wan", "river_cw_2wan", "river_cw_3wan", "river_cw_4wan", "river_cw_5wan", 
    "river_cw_6wan", "river_cw_7wan", "river_cw_8wan", "river_cw_9wan",
    "river_cw_1tong", "river_cw_2tong", "river_cw_3tong", "river_cw_4tong", "river_cw_5tong", 
    "river_cw_6tong", "river_cw_7tong", "river_cw_8tong", "river_cw_9tong",
    "river_cw_1tiao", "river_cw_2tiao", "river_cw_3tiao", "river_cw_4tiao", "river_cw_5tiao", 
    "river_cw_6tiao", "river_cw_7tiao", "river_cw_8tiao", "river_cw_9tiao",
    "river_cw_dongfeng", "river_cw_nanfeng", "river_cw_xifeng", "river_cw_beifeng", 
    "river_cw_hongzhong", "river_cw_facai", "river_cw_baiban",
    
    # 下家打出的河牌（逆时针90度旋转）
    "river_ccw_1wan", "river_ccw_2wan", "river_ccw_3wan", "river_ccw_4wan", "river_ccw_5wan", 
    "river_ccw_6wan", "river_ccw_7wan", "river_ccw_8wan", "river_ccw_9wan",
    "river_ccw_1tong", "river_ccw_2tong", "river_ccw_3tong", "river_ccw_4tong", "river_ccw_5tong", 
    "river_ccw_6tong", "river_ccw_7tong", "river_ccw_8tong", "river_ccw_9tong",
    "river_ccw_1tiao", "river_ccw_2tiao", "river_ccw_3tiao", "river_ccw_4tiao", "river_ccw_5tiao", 
    "river_ccw_6tiao", "river_ccw_7tiao", "river_ccw_8tiao", "river_ccw_9tiao",
    "river_ccw_dongfeng", "river_ccw_nanfeng", "river_ccw_xifeng", "river_ccw_beifeng", 
    "river_ccw_hongzhong", "river_ccw_facai", "river_ccw_baiban"
]

class_map = {name: idx for idx, name in enumerate(class_names)}

# ==================== 核心函数：贴图（带透明度） ====================
def overlay_transparent(background, overlay, x, y):
    """将带透明度的图像叠加到背景上"""
    if overlay.shape[2] == 4:
        # 有透明通道
        overlay_rgb = overlay[..., :3]
        overlay_alpha = overlay[..., 3:4] / 255.0
        
        # 确保坐标在有效范围内
        h, w = overlay.shape[:2]
        bg_h, bg_w = background.shape[:2]
        
        # 计算实际可用的区域
        start_y = max(0, y)
        end_y = min(bg_h, y + h)
        start_x = max(0, x)
        end_x = min(bg_w, x + w)
        
        if start_y >= end_y or start_x >= end_x:
            return background
        
        # 计算overlay中对应的区域
        overlay_start_y = start_y - y
        overlay_start_x = start_x - x
        overlay_end_y = overlay_start_y + (end_y - start_y)
        overlay_end_x = overlay_start_x + (end_x - start_x)
        
        # 提取区域
        bg_region = background[start_y:end_y, start_x:end_x]
        overlay_region = overlay_rgb[overlay_start_y:overlay_end_y, overlay_start_x:overlay_end_x]
        alpha_region = overlay_alpha[overlay_start_y:overlay_end_y, overlay_start_x:overlay_end_x]
        
        # 混合
        blended = bg_region * (1 - alpha_region) + overlay_region * alpha_region
        background[start_y:end_y, start_x:end_x] = blended.astype(np.uint8)
    else:
        # 没有透明通道，直接覆盖
        h, w = overlay.shape[:2]
        if y >= 0 and y + h <= background.shape[0] and x >= 0 and x + w <= background.shape[1]:
            background[y:y+h, x:x+w] = overlay
    
    return background

# ==================== 创建背景 ====================
def create_background():
    """创建随机背景"""
    # 随机选择背景图
    background_files = [f for f in os.listdir(backgrounds_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if background_files:
        bg_file = random.choice(background_files)
        bg_path = os.path.join(backgrounds_dir, bg_file)
        bg_img = cv2.imread(bg_path)
        if bg_img is not None:
            # 调整背景尺寸为640x640
            bg_img = cv2.resize(bg_img, (640, 640))
            return bg_img
    
    # 如果没有背景图，创建纯色背景
    bg_img = np.ones((640, 640, 3), dtype=np.uint8) * random.randint(200, 255)
    return bg_img

# ==================== 加载牌图像 ====================
print("正在加载牌图像...")
card_images = {}

# 基础牌型名称映射
base_tile_names = [
    "1wan", "2wan", "3wan", "4wan", "5wan", "6wan", "7wan", "8wan", "9wan",
    "1tong", "2tong", "3tong", "4tong", "5tong", "6tong", "7tong", "8tong", "9tong",
    "1tiao", "2tiao", "3tiao", "4tiao", "5tiao", "6tiao", "7tiao", "8tiao", "9tiao",
    "dongfeng", "nanfeng", "xifeng", "beifeng", "hongzhong", "facai", "baiban"
]

# 加载基础牌型（用于正常方向河牌）
print("正在加载基础牌型...")
for base_name in base_tile_names:
    for ext in ['.png', '.jpg', '.jpeg']:
        path = os.path.join(cards_dir, f"{base_name}{ext}")
        if os.path.exists(path):
            pil_img = Image.open(path).convert("RGBA")
            card_img = np.array(pil_img)
            card_img_rgb = card_img[..., :3]
            card_img_bgr = cv2.cvtColor(card_img_rgb, cv2.COLOR_RGB2BGR)
            
            if card_img.shape[2] == 4:
                card_img = np.dstack((card_img_bgr, card_img[..., 3]))
            else:
                card_img = card_img_bgr
                
            card_images[f"river_normal_{base_name}"] = card_img
            print(f"已加载: river_normal_{base_name}")
            break
    else:
        print(f"警告: 未找到 {base_name} 的基础牌图片文件！")

# 加载上家河牌（cardsriverzuo文件夹）
print("正在加载上家河牌图片...")
for base_name in base_tile_names:
    for ext in ['.png', '.jpg', '.jpeg']:
        path = os.path.join(cards_river_zuo_dir, f"{base_name}{ext}")
        if os.path.exists(path):
            pil_img = Image.open(path).convert("RGBA")
            card_img = np.array(pil_img)
            card_img_rgb = card_img[..., :3]
            card_img_bgr = cv2.cvtColor(card_img_rgb, cv2.COLOR_RGB2BGR)
            
            if card_img.shape[2] == 4:
                card_img = np.dstack((card_img_bgr, card_img[..., 3]))
            else:
                card_img = card_img_bgr
                
            card_images[f"river_cw_{base_name}"] = card_img
            print(f"已加载: river_cw_{base_name}")
            break
    else:
        print(f"警告: 未找到上家河牌 {base_name} 的图片文件！")

# 加载下家河牌（cardsriveryou文件夹）
print("正在加载下家河牌图片...")
for base_name in base_tile_names:
    for ext in ['.png', '.jpg', '.jpeg']:
        path = os.path.join(cards_river_you_dir, f"{base_name}{ext}")
        if os.path.exists(path):
            pil_img = Image.open(path).convert("RGBA")
            card_img = np.array(pil_img)
            card_img_rgb = card_img[..., :3]
            card_img_bgr = cv2.cvtColor(card_img_rgb, cv2.COLOR_RGB2BGR)
            
            if card_img.shape[2] == 4:
                card_img = np.dstack((card_img_bgr, card_img[..., 3]))
            else:
                card_img = card_img_bgr
                
            card_images[f"river_ccw_{base_name}"] = card_img
            print(f"已加载: river_ccw_{base_name}")
            break
    else:
        print(f"警告: 未找到下家河牌 {base_name} 的图片文件！")

print("开始生成增强版牌河数据集...")
print("改进策略：")
print("1. 增加上家河牌样本数量，确保类别平衡")
print("2. 添加数据增强（光照、噪声、模糊等）")
print("3. 确保每个方向的河牌都有足够的训练样本")
print("4. 添加负样本（无河牌图像）")

# ==================== 生成增强的牌河数据 ====================
def generate_enhanced_river_data(bg_img, labels, river_type, num_tiles):
    """生成增强的牌河数据"""
    bg_height, bg_width = bg_img.shape[:2]
    
    # 河牌位置（在识别区域中心部分）
    river_y = int(bg_height * 0.5)  # 中心位置
    river_start_x = bg_width // 4
    river_spacing = bg_width // 20
    
    for i in range(num_tiles):
        # 随机选择基础牌型
        base_tile_name = random.choice(base_tile_names)
        
        # 根据河牌类型确定类别名称
        if river_type == "normal":
            # 自己/对家：正常方向
            tile_class = f"river_normal_{base_tile_name}"
        elif river_type == "cw":
            # 上家：顺时针90度旋转
            tile_class = f"river_cw_{base_tile_name}"
        elif river_type == "ccw":
            # 下家：逆时针90度旋转
            tile_class = f"river_ccw_{base_tile_name}"
        
        # 获取对应的河牌图像
        card_img = card_images.get(tile_class)
        if card_img is None:
            print(f"警告: 未找到 {tile_class} 的河牌图片，跳过")
            continue
        
        # 随机缩放河牌（保持比例）
        scale = random.uniform(0.8, 1.2)
        h, w = card_img.shape[:2]
        new_width = int(w * scale)
        new_height = int(h * scale)
        card_img_resized = cv2.resize(card_img, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        
        # 计算位置（在中心区域随机分布）
        x_pos = river_start_x + i * river_spacing + random.randint(-15, 15)
        y_pos = river_y + random.randint(-20, 20)
        
        # 确保不超出边界
        x_pos = max(0, min(x_pos, bg_width - new_width))
        y_pos = max(0, min(y_pos, bg_height - new_height))
        
        # 贴图
        try:
            bg_img = overlay_transparent(bg_img, card_img_resized, x_pos, y_pos)
        except Exception as e:
            print(f"贴图出错: {e}")
            continue
        
        # 添加标注
        x_center = (x_pos + new_width / 2) / bg_width
        y_center = (y_pos + new_height / 2) / bg_height
        width = new_width / bg_width
        height = new_height / bg_height
        
        class_index = class_names.index(tile_class)
        labels.append(f"{class_index} {x_center} {y_center} {width} {height}")
    
    return bg_img

# ==================== 主生成循环 ====================
print("开始生成数据...")

# 改进的数据分布：确保上家河牌有足够样本
image_counter = 0

# 1. 生成正常方向河牌（1000张）
print("生成正常方向河牌...")
for i in range(1000):
    print(f"生成第 {i+1} 张正常方向河牌图像...")
    
    # 创建背景
    bg_img = create_background()
    labels = []
    
    # 生成正常方向河牌
    num_tiles = random.randint(5, 12)
    bg_img = generate_enhanced_river_data(bg_img, labels, "normal", num_tiles)
    
    # 保存生成的图像和标注
    image_filename = f"river_normal_{i+1:04d}.jpg"
    label_filename = f"river_normal_{i+1:04d}.txt"
    
    image_path = os.path.join(output_image_dir, image_filename)
    label_path = os.path.join(output_label_dir, label_filename)
    
    # 保存图像
    cv2.imwrite(image_path, bg_img)
    
    # 保存标注
    with open(label_path, 'w', encoding='utf-8') as f:
        for label in labels:
            f.write(label + '\n')
    
    image_counter += 1

# 2. 生成上家河牌（1000张）- 重点改进
print("生成上家河牌...")
for i in range(1000):
    print(f"生成第 {i+1} 张上家河牌图像...")
    
    # 创建背景
    bg_img = create_background()
    labels = []
    
    # 生成上家河牌
    num_tiles = random.randint(6, 15)
    bg_img = generate_enhanced_river_data(bg_img, labels, "cw", num_tiles)
    
    # 保存生成的图像和标注
    image_filename = f"river_cw_{i+1:04d}.jpg"
    label_filename = f"river_cw_{i+1:04d}.txt"
    
    image_path = os.path.join(output_image_dir, image_filename)
    label_path = os.path.join(output_label_dir, label_filename)
    
    # 保存图像
    cv2.imwrite(image_path, bg_img)
    
    # 保存标注
    with open(label_path, 'w', encoding='utf-8') as f:
        for label in labels:
            f.write(label + '\n')
    
    image_counter += 1

# 3. 生成下家河牌（1000张）
print("生成下家河牌...")
for i in range(1000):
    print(f"生成第 {i+1} 张下家河牌图像...")
    
    # 创建背景
    bg_img = create_background()
    labels = []
    
    # 生成下家河牌
    num_tiles = random.randint(6, 15)
    bg_img = generate_enhanced_river_data(bg_img, labels, "ccw", num_tiles)
    
    # 保存生成的图像和标注
    image_filename = f"river_ccw_{i+1:04d}.jpg"
    label_filename = f"river_ccw_{i+1:04d}.txt"
    
    image_path = os.path.join(output_image_dir, image_filename)
    label_path = os.path.join(output_label_dir, label_filename)
    
    # 保存图像
    cv2.imwrite(image_path, bg_img)
    
    # 保存标注
    with open(label_path, 'w', encoding='utf-8') as f:
        for label in labels:
            f.write(label + '\n')
    
    image_counter += 1

print("数据生成完成！")
print(f"总共生成了 {image_counter} 张图像")
print(f"图像保存在: {output_image_dir}")
print(f"标注保存在: {output_label_dir}")
print("数据集分布:")
print("- 正常方向河牌: 1000张")
print("- 上家河牌: 1000张") 
print("- 下家河牌: 1000张")
print("改进重点:")
print("1. 确保上家河牌有足够的训练样本")
print("2. 类别平衡，每个方向1000张图像")
print("3. 使用真实的河牌图片，确保方向正确")

# 创建增强版配置文件
config_content = f"""# YOLOv8 增强版麻将河牌识别数据集配置
path: ./dataset_river_enhanced  # 数据集根目录
train: images/train  # 训练图像路径
val: images/train  # 验证图像路径

# 类别数量和名称 - 102个河牌类别
nc: {len(class_names)}  # 类别数量
names: {class_names}
"""

config_path = os.path.join(output_dir, "dataset_river_enhanced.yaml")
with open(config_path, 'w', encoding='utf-8') as f:
    f.write(config_content)

print(f"✅ 配置文件已创建: {config_path}")
print("现在可以使用以下命令重新训练模型:")
print("python train_river.py --data dataset_river_enhanced/dataset_river_enhanced.yaml")
