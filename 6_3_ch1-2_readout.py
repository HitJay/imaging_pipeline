import cv2
import numpy as np
from matplotlib import pyplot as plt
import pandas as pd
import os
import sys
import argparse
from cellpose import models
from skimage import measure
import random
import logging
import torch

random.seed(42)
# Configure logging to write errors to a log file
logging.basicConfig(filename='error_log.log', level=logging.ERROR, format='%(asctime)s:%(levelname)s:%(message)s')

def perform_nuclei_segmentation_and_get_count(image_path, model):
    # Read the image in grayscale using cv2
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Define CHANNELS to run segmentation on
    # grayscale=0, R=1, G=2, B=3
    # channels = [cytoplasm, nucleus]
    chan = [0,0]
    model = model

    try:
        # Perform nuclei segmentation
        # masks, flows, styles, diams = model.eval([img], diameter=None, channels=chan) # Auto-diameter may increase time
        masks, flows, styles, diams = model.eval([img], diameter=30, channels=chan)

        # Calculate the number of nuclei
        cell_count = len(measure.regionprops(measure.label(masks[0])))

        return cell_count
    except Exception as e:
        # If there is an error during segmentation, return None
        error_message = f"An error occurred during cell count for image:\n{image_path}\nError: {e}"
        print(error_message)
        logging.error(error_message)  # Log the error message with image path on a new line
        return None

def classify_files_in_folder(folder_path):
    ch1_files = []
    ch2_files = []
    ch3_files = []

    for filename in os.listdir(folder_path):
        if filename.endswith(".tiff"):
            if "ch1" in filename:
                ch1_files.append(os.path.join(folder_path, filename))
            elif "ch2" in filename:
                ch2_files.append(os.path.join(folder_path, filename))
            elif "ch3" in filename:
                ch3_files.append(os.path.join(folder_path, filename))

    return ch1_files, ch2_files, ch3_files

def process_ch1_image(image_path, output_path, clip_limit=2.0, tile_grid_size=(8, 8)):
    ## readout: ch1 Intensity & area
    img = cv2.imread(image_path, 0)  # 0表示以灰度图像的形式读取
    # print(img.shape)
    
    ## 对图像进行反转
    img = cv2.bitwise_not(img)
    # plt.imshow(img, cmap='gray')
    ##计算Intensity
    mean_intensity = cv2.mean(img)[0]
    # print('ch1_mean_intensity:', mean_intensity)

    # # 创建CLAHE对象
    # clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    # # 应用CLAHE
    # img_clahe = clahe.apply(img)

    # 二值化，基于OTSU法
    # ret, thresh = cv2.threshold(img_clahe, 0, 255, cv2.THRESH_BINARY+ cv2.THRESH_OTSU)  # 反转后，使得前景为高亮
    # plt.imshow(thresh)
    # 二值化，基于自适应
    thresh = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)# cv.ADAPTIVE_THRESH_MEAN_C / cv.ADAPTIVE_THRESH_GAUSSIAN_C
    # plt.imshow(thresh, cmap='gray')
    
    # Save thresh image to output_path/ch2 folder
    image_name = os.path.splitext(os.path.basename(image_path))[0]  # Remove the file extension
    mask_folder_path = os.path.join(output_path, 'ch1')
    os.makedirs(mask_folder_path, exist_ok=True)  # Create the ch2 folder if it doesn't exist
    thresh_image_path = os.path.join(mask_folder_path, image_name  + '_thresh.png')
    cv2.imwrite(thresh_image_path, thresh)
    
    # 计算前景区域的面积
    foreground_pixel_count = np.count_nonzero(thresh == 255) / 1000  # 用**k个计数
    # print('ch1_area(counts/k):', foreground_pixel_count)
    
    return mean_intensity, foreground_pixel_count

def process_ch2_image(image_path, output_path):
    ## readout: ch2 intensity & area
    # calculating the intensity
    img = cv2.imread(image_path, 0)  # 0表示以灰度图像的形式读取
    # print(img.shape)
    # plt.imshow(img, cmap='gray')
    
    ##计算Intensity
    # mean_intensity = cv2.mean(img)[0] #based on original images
    
    ret, tozero = cv2.threshold(img,0,255,cv2.THRESH_TOZERO+cv2.THRESH_OTSU)#using tozero threshold images
    mean_intensity = cv2.mean(tozero)[0]
    
    
    # print('ch2_mean_intensity:', mean_intensity)

    ## adaptive threshold
    # ret, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, -2)# cv.ADAPTIVE_THRESH_MEAN_C / cv.ADAPTIVE_THRESH_GAUSSIAN_C
    # plt.imshow(thresh)
    
    # Save thresh image to output_path/ch3 folder
    image_name = os.path.splitext(os.path.basename(image_path))[0]  # Remove the file extension
    mask_folder_path = os.path.join(output_path, 'ch2')
    os.makedirs(mask_folder_path, exist_ok=True)  # Create the ch3 folder if it doesn't exist
    thresh_image_path = os.path.join(mask_folder_path, image_name  + '_thresh.png')
    cv2.imwrite(thresh_image_path, thresh)
    
    ## 计算前景区域的面积
    foreground_pixel_count = np.count_nonzero(thresh == 255) / 1000
    # print('ch2_area(counts/k):', foreground_pixel_count)

    return mean_intensity, foreground_pixel_count

def process_ch4_image(image_path):
    ## readout: ch2 intensity & area
    
    img = cv2.imread(image_path, 0)  # 0表示以灰度图像的形式读取
    # print(img.shape)
    # plt.imshow(img, cmap='gray')
    ret, tozero = cv2.threshold(img,0,255,cv2.THRESH_TOZERO+cv2.THRESH_OTSU)

    mean_intensity = cv2.mean(tozero)[0]
    # print('ch2_mean_intensity:', mean_intensity)

    ## 二值化
    # ret, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)# cv.ADAPTIVE_THRESH_MEAN_C / cv.ADAPTIVE_THRESH_GAUSSIAN_C
    # plt.imshow(thresh)

    ## 计算前景区域的面积
    foreground_pixel_count = np.count_nonzero(thresh == 255) / 1000
    # print('ch2_area(counts/k):', foreground_pixel_count)

    return mean_intensity, foreground_pixel_count

def classify_files_in_folder(folder_path):
    ch1_files = []
    ch2_files = []
    ch3_files = []
    ch4_files = []

    for filename in os.listdir(folder_path):
        if filename.endswith(".tiff"):
            if "ch1" in filename:
                ch1_files.append(os.path.join(folder_path, filename))
            elif "ch2" in filename:
                ch2_files.append(os.path.join(folder_path, filename))
            elif "ch3" in filename:
                ch3_files.append(os.path.join(folder_path, filename))
            elif "ch4" in filename:
                ch4_files.append(os.path.join(folder_path, filename))

    return ch1_files, ch2_files, ch3_files, ch4_files

def strip_middle_character(filename, keyword):
    return filename.replace(keyword, '%')



if __name__=='__main__':
    # 从命令行获取文件夹路径
    parser = argparse.ArgumentParser(description='Classify files in a folder')
    
    parser.add_argument('-f', '--folder_path', help='Path to the folder containing images')

    args = parser.parse_args()
    folder_path = args.folder_path

    # Get the parent directory of the folder_path
    parent_directory = os.path.dirname(folder_path)
    
    # Set output_path to be the parent_directory with '/mask' subdirectory
    output_path = os.path.join(parent_directory, '../mask')
    
    # Print the input folder path and output path for confirmation
    print('Input folder path:', folder_path)
    print('Output path:', output_path)
    
    ch1_files, ch2_files, ch3_files, ch4_files = classify_files_in_folder(folder_path)
    
    # folder_path = sys.argv[1]
    # ch1_files, ch2_files, ch3_files = classify_files_in_folder(folder_path)
    
    print("ch1 files:", len(ch1_files))
    print("ch2 files:", len(ch2_files))
    print("ch3 files:", len(ch3_files))
    print("ch4 files:", len(ch4_files))
    
    # 去掉ch1中间字符
    ch1_files_stripped = [strip_middle_character(filename, 'ch1') for filename in ch1_files]
    # 去掉ch2中间字符
    ch2_files_stripped = [strip_middle_character(filename, 'ch2') for filename in ch2_files]
    # 去掉ch3中间字符
    ch3_files_stripped = [strip_middle_character(filename, 'ch3') for filename in ch3_files]
    # 去掉ch4中间字符
    ch4_files_stripped = [strip_middle_character(filename, 'ch4') for filename in ch4_files]

    # 检查是否存在相同的文件名
    common_files = list(set(ch1_files_stripped) & set(ch2_files_stripped))
    common_files.sort(key=str.lower)
    if common_files:
        print("Common files found:", len(common_files))
    else:
        print("No common files found")
        
    common_data = []
    
    # Create a model
    model = models.Cellpose(gpu=True, model_type='nuclei', device=torch.device(5))
    # model = models.Cellpose(gpu=False, model_type='nuclei')
    
    for filename in common_files:
        print('processing:', filename)
        
        # 将%替换为ch1并提取参数
        ch1_filename = filename.replace('%', 'ch1')
        ch1_intensity, ch1_area = process_ch1_image(ch1_filename, output_path)  # 假设process_ch1_image是您提供的函数

        # 将%替换为ch2并提取参数
        ch2_filename = filename.replace('%', 'ch2')
        ch2_intensity, ch2_area = process_ch2_image(ch2_filename, output_path)  # 假设process_ch2_image是您提供的函数
        # common_data.append({'img_name': os.path.basename(filename), 'ch1_intensity': ch1_intensity,
                            # 'ch1_area': ch1_area, 'ch2_intensity': ch2_intensity, 'ch2_area': ch2_area})
        # # 将%替换为ch3并提取参数
        # ch3_filename = filename.replace('%', 'ch3')
        # # image_path = os.path.join(base_path, 'Images', ch3_filename)
        # # count = perform_nuclei_segmentation_and_get_count(image_path)
        # cell_count = perform_nuclei_segmentation_and_get_count(ch3_filename, model)
        # print(f"nuclei number: {cell_count}")
        # # cell_counts.append(count)
        
        # 将%替换为ch4并提取参数
        # ch4_filename = filename.replace('%', 'ch4')
        # ch4_intensity, ch4_area = process_ch4_image(ch4_filename)  # 假设process_ch2_image是您提供的函数
        common_data.append({'img_name': os.path.basename(filename), 
                            'ch1_intensity': ch1_intensity, 'ch1_area': ch1_area, 
                            'ch2_intensity': ch2_intensity, 'ch2_area': ch2_area, 
                            # 'cell_count': cell_count,
                            })    
        

    base_path = os.path.dirname(os.path.dirname(folder_path))
    common_df = pd.DataFrame(common_data)
    csv_path = os.path.join(base_path, 'readout.csv')  # 设置CSV文件路径
    common_df.to_csv(csv_path, index=False)

    # 读取CSV文件
    csv_path = os.path.join(base_path,'readout.csv')
    df = pd.read_csv(csv_path)

    # Caculating ch2_intensity/ch1_area
    df['ch2_ch1_intensity_area_ratio'] = df['ch2_intensity'] / df['ch1_area']
    
    # Caculating ch2_area/ch1_area
    df['ch2_ch1_area_area_ratio'] = df['ch2_area'] / df['ch1_area']
    
    # # Caculating ch2_intensity/cell_count
    # df['ch2_intensity_cell_count_ratio'] = df['ch2_intensity'] / df['cell_count']
    
    # # Caculating ch2_area/cell_count
    # df['ch2_area_cell_count_ratio'] = df['ch2_area'] / df['cell_count']
    
    # # Caculating ch4_intensity/ch1_area
    # df['ch4_ch1_intensity_area_ratio'] = df['ch4_intensity'] / df['ch1_area']
    
    # # Caculating ch4_area/ch1_area
    # df['ch4_ch1_area_area_ratio'] = df['ch4_area'] / df['ch1_area']
    
    # # Caculating ch4_intensity/cell_count
    # df['ch4_intensity_cell_count_ratio'] = df['ch4_intensity'] / df['cell_count']
    
    # # Caculating ch4_area/cell_count
    # df['ch4_area_cell_count_ratio'] = df['ch4_area'] / df['cell_count']
    

    # 保存为新的CSV文件
    new_csv_path = os.path.join(base_path,'new_readout.csv')
    df.to_csv(new_csv_path, index=False)

    print('finished!')
