import cv2
import os

#****************************************************************************
# 指定TIFF所在文件夹和JPEG保存文件夹
tiff_folder = r'/NNRCC_Image/processed_data/EJNH/240709_L032521B_Stimulated/projection/'
jpeg_output_folder = r'/NNRCC_Image/processed_dataEJNH/240709_L032521B_Stimulated/jpg/'
#****************************************************************************

# 创建JPEG保存文件夹（如果不存在的话）
if not os.path.exists(jpeg_output_folder):
    os.makedirs(jpeg_output_folder)

# 获取文件夹中所有TIFF文件的文件名
tiff_files = [f for f in os.listdir(tiff_folder) if f.endswith('.tiff')]

for tiff_file in tiff_files:
    # 读取16位TIFF图像
    tiff_image = cv2.imread(os.path.join(tiff_folder, tiff_file), cv2.IMREAD_ANYDEPTH)

    # 将16位图像转换为8位
    eight_bit_image = cv2.normalize(tiff_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # 将8位图像转换为RGB格式
    rgb_image = cv2.cvtColor(eight_bit_image, cv2.COLOR_GRAY2RGB)

    # # 分离RGB通道
    # b, g, r = cv2.split(rgb_image)
    # # 将B和R通道设置为0
    # b.fill(0)
    # r.fill(0)
    # # 合并通道
    # result_image = cv2.merge([b, g, r])

    # 构造JPEG文件名
    output_filename = os.path.splitext(tiff_file)[0] + '.jpg'

    # 保存G通道为JPEG文件到新的文件夹
    cv2.imwrite(os.path.join(jpeg_output_folder, output_filename), rgb_image)
    print('writing:',os.path.join(jpeg_output_folder, output_filename))