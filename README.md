 Mahjong River Tile Detection System

基于YOLOv8的麻将河牌识别系统，专门解决不同方向河牌的检测问题。

 项目特点

- 多方向识别: 支持正常、顺时针、逆时针三个方向的河牌识别
- 平衡数据集: 3000张合成图像，每个方向1000张，确保类别平衡
- GPU兼容: 自动检测GPU兼容性，支持CPU/GPU训练
- 优化训练: 针对河牌识别优化的训练参数和数据增强策略

 🏗️ 系统架构

```
majo/
├── train_enhanced_river.py           增强版训练脚本
├── generate_enhanced_river_data.py   数据集生成脚本
├── dataset_river_enhanced/           增强版数据集
│   ├── images/train/                训练图像
│   ├── labels/train/                训练标注
│   └── dataset_river_enhanced.yaml  数据集配置
├── cards/                           正常方向河牌素材
├── cardsriveryou/                   顺时针河牌素材
├── cardsriverzuo/                   逆时针河牌素材
└── backgrounds/                     背景图像
```

 🔧 技术栈

- 深度学习框架: PyTorch + Ultralytics YOLOv8
- 计算机视觉: OpenCV, PIL
- 数据处理: NumPy, YAML
- 模型训练: YOLOv8 (nano/small/medium/large)

 📊 数据集信息

 类别分布
- 正常方向河牌: 1000张 (river_normal_)
- 顺时针河牌: 1000张 (river_cw_) - 上家
- 逆时针河牌: 1000张 (river_ccw_) - 下家

 数据增强策略
- HSV色彩空间调整
- 随机旋转、平移、缩放
- 马赛克增强
- 左右翻转

 快速开始

 1. 环境准备
```bash
 激活conda环境
conda activate yolo

 安装依赖
pip install -r requirements.txt
```

 2. 生成数据集
```bash
python generate_enhanced_river_data.py
```

 3. 训练模型
```bash
 使用nano模型训练
python train_enhanced_river.py --model n

 使用small模型训练
python train_enhanced_river.py --model s

 使用medium模型训练
python train_enhanced_river.py --model m

 使用large模型训练
python train_enhanced_river.py --model l
```

 4. 模型推理
```bash
python test_real_game_river.py --model runs/river_detection_enhanced/train/weights/best.pt
```

 训练参数优化

 核心优化策略
- 学习率调度: 余弦退火学习率
- 数据增强: 多尺度训练、马赛克增强
- 正则化: Dropout、权重衰减
- 早停机制: 30轮耐心值，防止过拟合

 训练配置
```yaml
epochs: 150
imgsz: 640
batch: 4-8 (根据设备调整)
optimizer: SGD/AdamW
lr0: 0.01/0.001
patience: 30
```

核心算法

 1. 河牌方向识别
- 正常方向: 0度旋转，用于自己和下家河牌
- 顺时针: 90度旋转，用于上家河牌
- 逆时针: -90度旋转，用于对家河牌

 2. 数据合成策略
- 随机背景选择
- 河牌位置随机化
- 透明通道处理
- 边界框标注生成

 3. 模型优化
- 类别平衡训练
- 多尺度特征提取
- 损失函数权重调整
- 数据增强参数优化

 📊 性能指标

 预期改进效果
- 上家河牌识别: 从0%提升到90%+
- 下家河牌识别: 从90%提升到95%+
- 正常方向河牌: 从90%提升到95%+
- 整体mAP: 显著提升

 评估指标
- mAP50 (平均精度@IoU=0.5)
- mAP50-95 (平均精度@IoU=0.5:0.95)
- Precision (精确率)
- Recall (召回率)

 🔍 问题诊断

 常见问题
1. CUDA兼容性: 自动检测并回退到CPU训练
2. 类别不平衡: 通过数据增强和平衡采样解决
3. 过拟合: 使用正则化和早停机制
4. 欠拟合: 增加训练轮次和数据增强

 解决方案
- GPU兼容性检查
- 数据集完整性验证
- 训练参数动态调整
- 模型性能监控

 🚀 部署说明

 生产环境
- 模型量化优化
- 推理速度优化
- 内存使用优化
- 多GPU支持

 集成方案
- RESTful API接口
- 实时视频流处理
- 批量图像处理
- 移动端部署

 📝 开发日志

 v2.0 (当前版本)
- ✅ 增强版数据集生成
- ✅ 多方向河牌识别
- ✅ GPU兼容性优化
- ✅ 训练参数优化

 v1.0
- ✅ 基础河牌识别
- ✅ YOLOv8模型训练
- ✅ 数据集生成