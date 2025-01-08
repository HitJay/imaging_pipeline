import cv2
import os
import numpy as np

#****************************************************************************
# 指定TIFF所在文件夹和JPEG保存文件夹
tiff_folder = r'/NNRCC_Image/processed_data/UHYG/UHYG_20241015_2/projection/'
jpeg_output_folder = r'/NNRCC_Image/processed_data/UHYG/UHYG_20241015_2/PRGB_CLAHE/'
#****************************************************************************

# 创建JPEG保存文件夹（如果不存在的话）
if not os.path.exists(jpeg_output_folder):
    os.makedirs(jpeg_output_folder)

# 获取文件夹中所有TIFF文件的文件名
tiff_files = [f for f in os.listdir(tiff_folder) if f.endswith('.tiff')]

# 定义一个函数来提取文件名中的基础名称和通道信息
def extract_channel_info(filename):
    base_name = filename.split('-')[0]  # 获取r02c02f03部分
    channel_info = filename.split('-')[1].split('ch')[1].split('sk')[0]  # 获取通道号
    return base_name, int(channel_info)

# 对所有TIFF文件按基础名称分组
file_groups = {}
for tiff_file in tiff_files:
    base_name, channel = extract_channel_info(tiff_file)
    if base_name not in file_groups:
        file_groups[base_name] = {}
    file_groups[base_name][channel] = tiff_file

# 处理每个基础名称的文件组
for base_name, channels in file_groups.items():
    if all(ch in channels for ch in [2, 3, 4]):
        # 读取通道图像
        red_channel = cv2.imread(os.path.join(tiff_folder, channels[2]), cv2.IMREAD_GRAYSCALE)
        blue_channel = cv2.imread(os.path.join(tiff_folder, channels[3]), cv2.IMREAD_GRAYSCALE)
        green_channel = cv2.imread(os.path.join(tiff_folder, channels[4]), cv2.IMREAD_GRAYSCALE)

        # 定义结构元素
        kernel = np.ones((30,30),np.uint8)
        # 进行Top-Hat变换
        tophat_green_channel = cv2.morphologyEx(green_channel, cv2.MORPH_TOPHAT, kernel)

        # 创建CLAHE对象
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))  # You can adjust clipLimit and tileGridSize as per your requirements

        # 应用局部直方图均衡化到各个通道
        red_channel_equalized = clahe.apply(red_channel)
        blue_channel_equalized = clahe.apply(blue_channel)
        green_channel_equalized = clahe.apply(tophat_green_channel)

        # 创建一个空的RGB图像
        rgb_image = np.zeros((red_channel.shape[0], red_channel.shape[1], 3), dtype=np.uint8)

        # 分配通道
        rgb_image[:, :, 0] = blue_channel_equalized  # Blue
        rgb_image[:, :, 1] = green_channel_equalized  # Green
        rgb_image[:, :, 2] = red_channel_equalized  # Red

        # 保存为JPEG文件
        output_filename = os.path.join(jpeg_output_folder, f"{base_name}.jpg")
        print(output_filename)
        cv2.imwrite(output_filename, rgb_image)

print("TIFF to JPEG conversion with local histogram equalization completed.")