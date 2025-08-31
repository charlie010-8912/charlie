import os
import random
import cv2
import numpy as np
from PIL import Image, ImageEnhance

# ==================== 配置参数 ====================
num_images_to_generate = 1500  # 生成1500张训练图像
backgrounds_dir = r"C:\Users\25254\Desktop\majo\backgrounds"  # 背景图路径
cards_dir = r"C:\Users\25254\Desktop\majo\cards"  # 牌素材路径
output_image_dir = r"C:\Users\25254\Desktop\majo\dataset\images\train"  # 输出图像路径
output_label_dir = r"C:\Users\25254\Desktop\majo\dataset\labels\train"  # 输出标注路径

# 创建输出目录
os.makedirs(output_image_dir, exist_ok=True)
os.makedirs(output_label_dir, exist_ok=True)

# 定义你的34个类别名称 (必须与cards文件夹中的文件名严格对应！)
class_names = [
    "1wan", "2wan", "3wan", "4wan", "5wan", "6wan", "7wan", "8wan", "9wan",
    "1tong", "2tong", "3tong", "4tong", "5tong", "6tong", "7tong", "8tong", "9tong",
    "1tiao", "2tiao", "3tiao", "4tiao", "5tiao", "6tiao", "7tiao", "8tiao", "9tiao",
    "dongfeng", "nanfeng", "xifeng", "beifeng", "hongzhong", "facai", "baiban"
]
class_map = {name: idx for idx, name in enumerate(class_names)}


# ==================== 核心函数：贴图（带透明度） ====================
def overlay_transparent(background, overlay, x, y):
    """
    将带透明通道的overlay图像贴到background上指定位置(x, y)
    """
    bg = background.copy()

    # 防止贴图位置超出背景边界
    if x < 0 or y < 0 or x + overlay.shape[1] > bg.shape[1] or y + overlay.shape[0] > bg.shape[0]:
        return bg

    # 确保overlay是4通道(RGBA)，如果不是则转换
    if overlay.shape[2] == 3:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_RGB2RGBA)

    # 分离 overlay 图像的色彩和alpha通道
    overlay_img = overlay[..., :3]
    alpha_mask = overlay[..., 3:] / 255.0

    # 获取感兴趣区域(ROI)
    roi = bg[y:y + overlay.shape[0], x:x + overlay.shape[1]]

    # 确保ROI和overlay_img有相同的通道数
    if roi.shape[2] == 3 and overlay_img.shape[2] == 3:
        # 混合操作：(1 - alpha) * roi + alpha * overlay_img
        blended = (1 - alpha_mask) * roi + alpha_mask * overlay_img
    else:
        # 如果通道数不匹配，先转换通道
        if roi.shape[2] == 4:
            roi = cv2.cvtColor(roi, cv2.COLOR_RGBA2RGB)
        if overlay_img.shape[2] == 4:
            overlay_img = cv2.cvtColor(overlay_img, cv2.COLOR_RGBA2RGB)
        blended = (1 - alpha_mask) * roi + alpha_mask * overlay_img

    # 将混合后的ROI放回原图
    bg[y:y + overlay.shape[0], x:x + overlay.shape[1]] = blended.astype(np.uint8)
    return bg


# ==================== 准备素材 ====================
print("正在加载素材...")
# 获取所有背景图路径
background_paths = [os.path.join(backgrounds_dir, p) for p in os.listdir(backgrounds_dir) if
                    p.endswith(('.png', '.jpg', '.jpeg'))]
# 加载所有牌素材 (确保文件名是 '1wan.png', 'dongfeng.png' 等)
card_images = {}
for card_name in class_names:
    # 尝试不同的扩展名
    for ext in ['.png', '.jpg', '.jpeg']:
        path = os.path.join(cards_dir, f"{card_name}{ext}")
        if os.path.exists(path):
            # 使用PIL打开并确保有Alpha通道，然后转回numpy数组
            pil_img = Image.open(path).convert("RGBA")
            card_img = np.array(pil_img)

            # 关键修复：将PIL的RGB转换为OpenCV的BGR
            # PIL是RGB，OpenCV是BGR，所以需要转换
            card_img_rgb = card_img[..., :3]  # 获取RGB部分
            card_img_bgr = cv2.cvtColor(card_img_rgb, cv2.COLOR_RGB2BGR)  # 转换为BGR

            # 重新组合BGR和Alpha通道
            if card_img.shape[2] == 4:
                card_img = np.dstack((card_img_bgr, card_img[..., 3]))
            else:
                card_img = card_img_bgr

            card_images[card_name] = card_img
            print(f"已加载: {card_name}")
            break
    else:
        print(f"警告: 未找到 {card_name} 的图片文件！")

print("开始生成数据...")
# ==================== 主生成循环 ====================
for i in range(num_images_to_generate):
    # 1. 随机选择一张背景图并加载
    bg_path = random.choice(background_paths)
    bg_img = cv2.imread(bg_path)  # OpenCV读取的是BGR格式

    # 确保背景图是3通道(BGR)
    if bg_img.shape[2] == 4:
        bg_img = cv2.cvtColor(bg_img, cv2.COLOR_BGRA2BGR)

    bg_height, bg_width = bg_img.shape[:2]

    labels = []  # 存储这张图的所有标注

    # 2. 决定这张图上要贴几张牌 (13或14张)
    num_cards_in_image = random.randint(13, 14)

    # 3. 预设一个初始位置和偏移量，模拟手牌排列
    start_x = bg_width // 10
    start_y = bg_height // 2
    x_offset = bg_width // 15  # 牌与牌之间的水平偏移

    for j in range(num_cards_in_image):
        # 随机选择一张牌
        card_name = random.choice(class_names)
        card_img = card_images.get(card_name)
        if card_img is None:
            continue  # 如果没找到素材就跳过

        # 4. 对牌进行随机增强和变换
        # 使用PIL进行增强（色彩、亮度、对比度）
        # 先将OpenCV的BGR转换为PIL的RGB进行处理
        if card_img.shape[2] == 4:
            # 分离BGR和Alpha
            card_bgr = card_img[..., :3]
            card_alpha = card_img[..., 3]
            # 转换为RGB
            card_rgb = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2RGB)
            # 合并RGB和Alpha
            card_rgba = np.dstack((card_rgb, card_alpha))
            pil_card = Image.fromarray(card_rgba, 'RGBA')
        else:
            card_rgb = cv2.cvtColor(card_img, cv2.COLOR_BGR2RGB)
            pil_card = Image.fromarray(card_rgb, 'RGB')

        # 随机亮度
        enhancer = ImageEnhance.Brightness(pil_card)
        pil_card = enhancer.enhance(random.uniform(0.85, 1.15))
        # 随机对比度
        enhancer = ImageEnhance.Contrast(pil_card)
        pil_card = enhancer.enhance(random.uniform(0.9, 1.1))

        # 转回numpy数组
        if card_img.shape[2] == 4:
            card_img = np.array(pil_card)
            # 分离RGB和Alpha
            card_rgb = card_img[..., :3]
            card_alpha = card_img[..., 3]
            # 转换为BGR
            card_bgr = cv2.cvtColor(card_rgb, cv2.COLOR_RGB2BGR)
            # 重新合并BGR和Alpha
            card_img = np.dstack((card_bgr, card_alpha))
        else:
            card_img = np.array(pil_card)
            card_img = cv2.cvtColor(card_img, cv2.COLOR_RGB2BGR)

        # 随机缩放 (80% 到 120%)
        scale = random.uniform(0.8, 1.2)
        new_width = int(card_img.shape[1] * scale)
        new_height = int(card_img.shape[0] * scale)
        card_img = cv2.resize(card_img, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

        # 随机旋转 (±5度)
        angle = random.uniform(-5, 5)
        center = (new_width // 2, new_height // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        card_img = cv2.warpAffine(card_img, rotation_matrix, (new_width, new_height), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

        # 5. 计算贴图位置 (模拟手牌水平排列)
        x_pos = start_x + j * x_offset + random.randint(-5, 5)  # 加一点随机抖动
        y_pos = start_y + random.randint(-10, 10)  # 加一点垂直抖动

        # 确保贴图不超出背景边界
        card_h, card_w = card_img.shape[:2]
        x_pos = max(0, min(x_pos, bg_width - card_w))
        y_pos = max(0, min(y_pos, bg_height - card_h))

        # 6. 将牌贴到背景上
        try:
            bg_img = overlay_transparent(bg_img, card_img, x_pos, y_pos)
        except Exception as e:
            print(f"贴图出错: {e}")
            continue

        # 7. 生成YOLO格式标注 (归一化坐标)
        x_center = x_pos + card_w / 2
        y_center = y_pos + card_h / 2
        x_center_norm = x_center / bg_width
        y_center_norm = y_center / bg_height
        width_norm = card_w / bg_width
        height_norm = card_h / bg_height
        class_id = class_map[card_name]

        label_line = f"{class_id} {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n"
        labels.append(label_line)

    # 8. 保存生成的图像和标注文件
    image_filename = f"generated_{i:04d}.jpg"
    label_filename = f"generated_{i:04d}.txt"

    cv2.imwrite(os.path.join(output_image_dir, image_filename), bg_img)
    with open(os.path.join(output_label_dir, label_filename), 'w', encoding='utf-8') as f:
        f.writelines(labels)

    # 打印进度
    if (i + 1) % 100 == 0:
        print(f"已生成 {i + 1}/{num_images_to_generate} 张图片...")

print("数据生成全部完成！")