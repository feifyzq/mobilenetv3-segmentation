# MobileNetV3 图像语义分割项目

本项目基于 `segmentation_models_pytorch` 实现图像语义分割，编码器主要使用 `timm-mobilenetv3_large_100`，支持 DeepLabV3Plus、UNet、Linknet、FPN 四种分割网络。仓库中包含数据集、训练框架代码、PyTorch 权重、ONNX FP16 模型、单图推理脚本、ONNX 推理脚本和 PyQt5 桌面演示界面。

## 项目结构

```text
.
├── css/                         # 当前分割数据集
│   ├── images/                  # 原始图像，共 3475 张
│   └── masks/                   # 标注掩码，共 3475 张
├── seglossbias/                 # 训练、数据、模型、损失、评估等核心代码
│   ├── config/                  # yacs 默认配置
│   ├── data/                    # 数据集与 DataLoader 构建
│   ├── engine/                  # 训练器、测试器、参数解析
│   ├── evaluation/              # 指标计算
│   ├── modeling/                # 网络与损失函数
│   ├── solver/                  # 优化器与学习率调度
│   └── utils/                   # 检查点、日志、文件工具
├── weights/                     # 已训练权重和 ONNX 模型
├── predict.py                   # PyTorch 单图推理
├── ui.py                        # PyQt5 图形化分割界面
├── bushu.py                     # PyTorch 权重导出 ONNX
├── trans.py                     # ONNX Runtime 推理测试
├── test.py                      # Torch/CUDA 环境检查
├── css-dataset-maker.ipynb      # 数据集制作相关 notebook
└── cssss.ipynb                  # 训练/实验相关 notebook
```

## 环境要求

建议使用 Python 3.9 或兼容版本。主要依赖如下：

```bash
pip install torch torchvision torchaudio
pip install segmentation-models-pytorch timm pytorch-lightning
pip install opencv-python pillow matplotlib numpy
pip install PyQt5 onnx onnxruntime onnx-simplifier
pip install albumentations yacs wandb scikit-learn scikit-image
```

如果使用 GPU，请根据本机 CUDA 版本安装对应的 PyTorch 版本。
`torch==2.3.0+cu121`、`torchvision==0.18.0+cu121`、`segmentation-models-pytorch==0.3.3`。

## 数据集

当前数据位于 `css/` 目录：

```text
css/
├── images/image_0.png
├── images/image_1.png
├── ...
├── masks/mask_0.png
├── masks/mask_1.png
└── ...
```

项目推理代码默认按 34 类语义分割输出，输入图像为 RGB 三通道。ONNX 推理脚本中默认将图像缩放到 `512 x 512`，再归一化到 `[0, 1]`。

## 权重文件

`weights/` 目录已经包含四类模型的 PyTorch 权重和 FP16 ONNX 模型：

| 模型 | PyTorch 权重 | ONNX 模型 |
| --- | --- | --- |
| DeepLabV3Plus | `deeplabv3plus_model_weights_100.pth` | `deeplabv3plus_model_weights_100_fp16.onnx` |
| UNet | `unet_model_weights_100.pth` | `unet_model_weights_100_fp16.onnx` |
| Linknet | `Linknet_model_weights_100.pth` | `linknet_model_weights_100_fp16.onnx` |
| FPN | `fpn_model_weights_100.pth` | `fpn_model_weights_100_fp16.onnx` |

另有 `deeplabv3plus_model_weights_100_dicece.pth`，可用于对比不同损失函数训练出的 DeepLabV3Plus 权重。

# 结果展示
## 损失函数
![[README-2.png]]
## 参数
![[README-3.png]]
## 分割效果
![[README-4.png]]
![[README-5.png]]

## GUI设计
![[README-6.png]]
## 边缘设备部署测试
嵌入式设备树莓派 4B 
![[README-7.png]]