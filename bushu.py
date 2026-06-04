import numpy as np
import cv2
import onnxruntime as ort
import time

# 加载ONNX模型
model_name = 'linknet' #deeplabv3plus  fpn  linknet unet
model_path = f'./weights/{model_name}_model_weights_100_fp16.onnx'

session = ort.InferenceSession(model_path)

# 加载图像
image_path = './img0.png'
image = cv2.imread(image_path)

# 图像预处理
input_height, input_width = 512, 512  # 模型期望的输入尺寸
resized_image = cv2.resize(image, (input_width, input_height))
normalized_image = resized_image.astype(np.float16) / 255.0  # 将像素值归一化到 [0, 1]，并转换为 float16
input_image = np.expand_dims(normalized_image.transpose(2, 0, 1), axis=0)  # 调整通道顺序并添加批次维度

# 模型推理
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name


start_time = time.time()  # 记录推理开始时间
output = session.run([output_name], {input_name: input_image})[0]
end_time = time.time()  # 记录推理结束时间

# 计算推理时间
inference_time = (end_time - start_time)*1000
fps=1000/inference_time;
print(f"Inference time: {inference_time} ms")
print(f"fps: {fps} ")


# 后处理
segmentation_mask = np.argmax(output, axis=1)  # 提取预测结果中的类别索引
segmentation_mask = segmentation_mask.squeeze()  # 去除批次维度
segmentation_mask = cv2.resize(segmentation_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)  # 调整预测结果的尺寸与原图一致


# # 根据类别数量扩展颜色映射表
# num_classes = 34
# colormap = np.random.randint(0, 256, (num_classes, 3), dtype=np.uint8)
#
# colored_mask = np.zeros((segmentation_mask.shape[0], segmentation_mask.shape[1], 3), dtype=np.uint8)
# for i, color in enumerate(colormap):
#     colored_mask[segmentation_mask == i] = color

#定义34类颜色
num_classes = 34
color_list = [
    [0, 0, 0],    # 类别 0 的颜色
    [0, 0, 0],  # 类别 1 的颜色
    [0, 0, 0],  # 类别 2 的颜色
    [0, 0, 0],
    [0, 0, 0],
    [111, 74, 0],
    [81, 0, 81],
    [128, 64, 128],
    [244, 35, 232],
    [250, 170, 160],
    [230, 150, 140],
    [70, 70, 70],
    [102, 102, 156],
    [190, 153, 153],
    [180, 165, 180],
    [150, 100, 100],
    [150, 120, 90],
    [153, 153, 153],
    [153, 153, 153],
    [250, 170, 30],
    [220, 220, 0],
    [107, 142, 35],
    [152, 251, 152],
    [70, 130, 180],
    [220, 20, 60],
    [255, 0, 0],
    [0, 0, 142],
    [0, 0, 70],
    [0, 60, 100],
    [0, 0, 90],
    [0, 0, 110],
    [0, 80, 100],
    [0, 0, 230],
    [119, 11, 32],
    [0, 0, 142]
]

colormap = np.array(color_list, dtype=np.uint8)

colored_mask = np.zeros((segmentation_mask.shape[0], segmentation_mask.shape[1], 3), dtype=np.uint8)
for i, color in enumerate(colormap):
    colored_mask[segmentation_mask == i] = color


#result = cv2.addWeighted(image, 0.6, colored_mask, 0.4, 0)

# 显示结果
cv2.imshow('Segmentation Result', colored_mask)
cv2.waitKey(0)
cv2.destroyAllWindows()