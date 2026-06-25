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
from pathlib import Path
from tqdm import tqdm  # 用于进度条显示
import warnings
warnings.filterwarnings('ignore')  # 忽略非关键警告

# 全局配置 - 集中管理可配置参数
CONFIG = {
    "SEED": 42,
    "GPU_DEVICE_ID": 5,
    "CELLPOSE_DIAMETER": 30,
    "ADAPTIVE_THRESH_BLOCK_SIZE": 11,
    "ADAPTIVE_THRESH_C": 2,
    "LOG_FILE": "error_log.log",
    "OUTPUT_CSV": "new_readout.csv",
    "MASK_ROOT_DIR": "processing_masks"  # 所有mask的根目录
}

# 设置随机种子
random.seed(CONFIG["SEED"])
np.random.seed(CONFIG["SEED"])
torch.manual_seed(CONFIG["SEED"])

# 配置日志
logging.basicConfig(
    filename=CONFIG["LOG_FILE"],
    level=logging.ERROR,
    format='%(asctime)s:%(levelname)s:%(message)s',
    encoding='utf-8'  # 添加编码支持
)

def init_cellpose_model(gpu=True):
    """初始化Cellpose模型，增加错误处理"""
    try:
        device = torch.device(f"cuda:{CONFIG['GPU_DEVICE_ID']}" if gpu and torch.cuda.is_available() else "cpu")
        if hasattr(models, "Cellpose"):
            model = models.Cellpose(gpu=gpu, model_type='nuclei', device=device)
        else:
            model = models.CellposeModel(gpu=gpu, model_type='nuclei', device=device)
        logging.info(f"Cellpose模型初始化成功，使用设备: {device}")
        return model
    except Exception as e:
        logging.error(f"Cellpose模型初始化失败: {e}")
        raise

def save_mask_image(mask_data, image_path, mask_root_dir, mask_type):
    """
    通用的mask保存函数
    mask_type: 'nuclei' (ch3), 'ch1_binary', 'ch2_binary', 'ch4_binary'
    """
    try:
        # 创建mask保存目录结构
        mask_dir_path = Path(mask_root_dir) / mask_type
        mask_dir_path.mkdir(exist_ok=True, parents=True)
        
        # 生成mask文件名（在原文件名基础上添加_mask后缀）
        img_name = Path(image_path).name
        mask_filename = img_name.replace(".tiff", f"_{mask_type}.tiff")
        mask_save_path = mask_dir_path / mask_filename
        
        # 将mask数据归一化到0-255范围以便保存
        if mask_data.max() > 0:
            mask_normalized = (mask_data / mask_data.max()) * 255
        else:
            mask_normalized = mask_data
        
        # 保存mask图像
        cv2.imwrite(str(mask_save_path), mask_normalized.astype(np.uint8))
        logging.info(f"{mask_type} Mask已保存: {mask_save_path}")
        
    except Exception as e:
        logging.error(f"保存{mask_type} mask失败 - {image_path}: {e}")
        print(f"警告: 保存{mask_type} mask失败 - {image_path}: {e}")

def perform_nuclei_segmentation_and_get_count(image_path, model, save_mask=False, mask_root_dir=None):
    """执行细胞核分割并计数，保存ch3的nuclei mask"""
    if not os.path.exists(image_path):
        error_msg = f"图像文件不存在: {image_path}"
        logging.error(error_msg)
        print(error_msg)
        return None
    
    try:
        # 读取图像
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # Cellpose分割配置
        chan = [0, 0]  # grayscale for nucleus
        
        # 执行分割
        eval_result = model.eval([img], diameter=CONFIG["CELLPOSE_DIAMETER"], channels=chan)
        masks = eval_result[0]
        
        # 可选：保存nuclei mask图像
        if save_mask and mask_root_dir is not None:
            save_mask_image(masks[0], image_path, mask_root_dir, "nuclei")
        
        # 计算细胞数量（排除背景）
        labeled_masks = measure.label(masks[0])
        cell_count = len(measure.regionprops(labeled_masks))
        
        return cell_count
    
    except Exception as e:
        error_message = f"细胞核分割出错 - 图像: {image_path}, 错误: {e}"
        print(error_message)
        logging.error(error_message)
        return None

def classify_files_in_folder(folder_path):
    """分类文件夹中的多通道TIFF文件，优化路径处理"""
    folder = Path(folder_path)
    if not folder.is_dir():
        raise NotADirectoryError(f"文件夹路径无效: {folder_path}")
    
    channel_files = {
        "ch1": [],
        "ch2": [],
        "ch3": [],
        "ch4": []
    }
    
    for file in folder.glob("*.tiff"):  # 使用glob更高效
        filename = str(file).lower()
        for ch in channel_files.keys():
            if ch in filename:
                channel_files[ch].append(str(file))
                break
    
    # 排序保证一致性
    for ch in channel_files:
        channel_files[ch].sort()
    
    return (
        channel_files["ch1"],
        channel_files["ch2"],
        channel_files["ch3"],
        channel_files["ch4"]
    )

def get_base_filename(file_path, channel):
    """获取去除通道标识的基础文件名，更可靠的匹配方式"""
    filename = Path(file_path).name
    # 替换通道标识为空，处理不同格式（如ch1、_ch1、-ch1等）
    base_name = filename.replace(f"{channel}", "").replace(f"_{channel}", "").replace(f"-{channel}", "")
    return str(Path(file_path).parent / base_name)

def match_channel_files(ch1_files, ch2_files, ch3_files, ch4_files):
    """匹配不同通道的同名文件，替代脆弱的字符串替换"""
    # 构建基础文件名到原文件名的映射
    ch1_map = {get_base_filename(f, "ch1"): f for f in ch1_files}
    ch2_map = {get_base_filename(f, "ch2"): f for f in ch2_files}
    ch3_map = {get_base_filename(f, "ch3"): f for f in ch3_files}
    ch4_map = {get_base_filename(f, "ch4"): f for f in ch4_files}
    
    # 找共同的基础文件名
    common_basenames = set(ch1_map.keys()) & set(ch2_map.keys()) & set(ch3_map.keys()) & set(ch4_map.keys())
    
    # 构建匹配的文件对
    matched_files = []
    for basename in sorted(common_basenames):
        matched_files.append({
            "base": basename,
            "ch1": ch1_map[basename],
            "ch2": ch2_map[basename],
            "ch3": ch3_map[basename],
            "ch4": ch4_map[basename]
        })
    
    return matched_files

def process_grayscale_image(image_path, process_type="ch1", save_mask=False, mask_root_dir=None):
    """通用的灰度图像处理函数，保存二值化mask"""
    if not os.path.exists(image_path):
        logging.error(f"图像文件不存在: {image_path}")
        return None, None
    
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # 根据通道类型处理
        if process_type == "ch1":
            # CH1: 反转图像
            img = cv2.bitwise_not(img)
            # 计算平均强度
            mean_intensity = cv2.mean(img)[0]
            # 自适应阈值二值化（反相）
            thresh = cv2.adaptiveThreshold(
                img, 255, 
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV,
                CONFIG["ADAPTIVE_THRESH_BLOCK_SIZE"],
                CONFIG["ADAPTIVE_THRESH_C"]
            )
            mask_type = "ch1_binary"
            
        elif process_type == "ch2":
            # CH2: TOZERO阈值后计算强度
            ret, tozero = cv2.threshold(img, 0, 255, cv2.THRESH_TOZERO + cv2.THRESH_OTSU)
            mean_intensity = cv2.mean(tozero)[0]
            
            # 自适应阈值二值化（正相）
            thresh = cv2.adaptiveThreshold(
                img, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                CONFIG["ADAPTIVE_THRESH_BLOCK_SIZE"],
                -2
            )
            mask_type = "ch2_binary"
            
        elif process_type == "ch4":
            # CH4: TOZERO阈值后计算强度
            ret, tozero = cv2.threshold(img, 0, 255, cv2.THRESH_TOZERO + cv2.THRESH_OTSU)
            mean_intensity = cv2.mean(tozero)[0]
            
            # 自适应阈值二值化（反相）
            thresh = cv2.adaptiveThreshold(
                img, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                CONFIG["ADAPTIVE_THRESH_BLOCK_SIZE"],
                CONFIG["ADAPTIVE_THRESH_C"]
            )
            mask_type = "ch4_binary"
            
        else:
            raise ValueError(f"不支持的处理类型: {process_type}")
        
        # 保存二值化mask
        if save_mask and mask_root_dir is not None:
            save_mask_image(thresh, image_path, mask_root_dir, mask_type)
        
        # 计算前景面积（千像素单位）
        foreground_pixel_count = np.count_nonzero(thresh == 255) / 1000
        
        return mean_intensity, foreground_pixel_count
    
    except Exception as e:
        logging.error(f"处理{process_type}图像出错 - {image_path}: {e}")
        return None, None

def calculate_additional_ratios(df):
    """计算各类比值，集中处理"""
    # 创建副本避免修改原数据
    df_new = df.copy()
    
    # 计算比值（添加NaN处理）
    df_new['ch2_ch1_intensity_area_ratio'] = df_new['ch2_intensity'] / df_new['ch1_area'].replace(0, np.nan)
    df_new['ch2_ch1_area_area_ratio'] = df_new['ch2_area'] / df_new['ch1_area'].replace(0, np.nan)
    df_new['ch2_intensity_cell_count_ratio'] = df_new['ch2_intensity'] / df_new['cell_count'].replace(0, np.nan)
    df_new['ch2_area_cell_count_ratio'] = df_new['ch2_area'] / df_new['cell_count'].replace(0, np.nan)
    
    df_new['ch4_ch1_intensity_area_ratio'] = df_new['ch4_intensity'] / df_new['ch1_area'].replace(0, np.nan)
    df_new['ch4_ch1_area_area_ratio'] = df_new['ch4_area'] / df_new['ch1_area'].replace(0, np.nan)
    df_new['ch4_intensity_cell_count_ratio'] = df_new['ch4_intensity'] / df_new['cell_count'].replace(0, np.nan)
    df_new['ch4_area_cell_count_ratio'] = df_new['ch4_area'] / df_new['cell_count'].replace(0, np.nan)
    
    return df_new

def main(folder_path, save_mask=False):
    """主处理函数"""
    try:
        # 1. 分类文件
        print(f"正在扫描文件夹: {folder_path}")
        ch1_files, ch2_files, ch3_files, ch4_files = classify_files_in_folder(folder_path)
        
        print(f"找到文件数量:")
        print(f"  CH1: {len(ch1_files)}")
        print(f"  CH2: {len(ch2_files)}")
        print(f"  CH3: {len(ch3_files)}")
        print(f"  CH4: {len(ch4_files)}")
        
        # 2. 匹配同名文件
        matched_files = match_channel_files(ch1_files, ch2_files, ch3_files, ch4_files)
        print(f"\n找到匹配的文件组数: {len(matched_files)}")
        
        if not matched_files:
            print("没有找到匹配的文件组，程序退出")
            return
        
        # 3. 初始化Cellpose模型
        print("\n初始化Cellpose模型...")
        model = init_cellpose_model(gpu=True)
        
        # 4. 处理每个匹配的文件组
        results = []
        # 确定mask根目录（相对于输入文件夹的上级目录）
        mask_root_dir = Path(folder_path).parent / CONFIG["MASK_ROOT_DIR"] if save_mask else None
        
        if save_mask:
            print(f"\n所有Mask将保存到根目录: {mask_root_dir}")
            print("  - nuclei/: CH3细胞核分割mask")
            print("  - ch1_binary/: CH1二值化mask")
            print("  - ch2_binary/: CH2二值化mask")
            print("  - ch4_binary/: CH4二值化mask")
        
        for file_group in tqdm(matched_files, desc="处理图像文件"):
            # 提取基础文件名
            img_name = Path(file_group["base"]).name
            
            # 处理各通道（传递save_mask参数）
            ch1_intensity, ch1_area = process_grayscale_image(
                file_group["ch1"], 
                "ch1", 
                save_mask=save_mask, 
                mask_root_dir=mask_root_dir
            )
            
            ch2_intensity, ch2_area = process_grayscale_image(
                file_group["ch2"], 
                "ch2", 
                save_mask=save_mask, 
                mask_root_dir=mask_root_dir
            )
            
            # 处理CH3细胞核分割
            cell_count = perform_nuclei_segmentation_and_get_count(
                file_group["ch3"], 
                model, 
                save_mask=save_mask, 
                mask_root_dir=mask_root_dir
            )
            
            ch4_intensity, ch4_area = process_grayscale_image(
                file_group["ch4"], 
                "ch4", 
                save_mask=save_mask, 
                mask_root_dir=mask_root_dir
            )
            
            # 添加结果（跳过有缺失值的记录）
            if all(v is not None for v in [ch1_intensity, ch1_area, ch2_intensity, ch2_area, cell_count, ch4_intensity, ch4_area]):
                results.append({
                    'img_name': img_name,
                    'ch1_intensity': ch1_intensity,
                    'ch1_area': ch1_area,
                    'ch2_intensity': ch2_intensity,
                    'ch2_area': ch2_area,
                    'cell_count': cell_count,
                    'ch4_intensity': ch4_intensity,
                    'ch4_area': ch4_area
                })
            else:
                logging.warning(f"文件组 {img_name} 处理不完整，跳过")
        
        # 5. 创建DataFrame并计算比值
        if results:
            df = pd.DataFrame(results)
            df_with_ratios = calculate_additional_ratios(df)
            
            # 6. 保存结果
            output_path = Path(folder_path).parent / CONFIG["OUTPUT_CSV"]
            df_with_ratios.to_csv(output_path, index=False, encoding='utf-8')
            print(f"\n结果已保存到: {output_path}")
            print(f"成功处理 {len(results)} 个文件组")
        else:
            print("\n没有有效的处理结果，未生成CSV文件")
        
        # 7. 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
    except Exception as e:
        logging.error(f"主程序执行出错: {e}")
        print(f"\n程序执行出错: {e}")
        raise

if __name__ == '__main__':
    # 命令行参数解析
    parser = argparse.ArgumentParser(description='处理多通道TIFF图像，进行细胞核分割和特征计算')
    parser.add_argument('-f', '--folder_path', required=True, help='包含图像的文件夹路径')
    parser.add_argument('-m', '--save-mask', action='store_true', help='是否保存所有处理过程的mask图像（默认不保存）')
    args = parser.parse_args()
    
    # 执行主程序
    main(args.folder_path, args.save_mask)
    print("\n处理完成！")