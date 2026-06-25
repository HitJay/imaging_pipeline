import os
import argparse
import warnings
import numpy as np
import cv2

if hasattr(cv2, "setLogLevel"):
    cv2.setLogLevel(0)

def create_directory(dir_path):
    """创建目录（如果不存在）"""
    os.makedirs(dir_path, exist_ok=True)
    return dir_path

def maximum_intensity_projection(raw_images_path, output_proj_path, n_channels=3):
    """
    执行最大密度投影(MIP)
    
    参数:
        raw_images_path: 原始TIFF图像文件夹路径
        output_proj_path: MIP结果保存路径
        n_channels: 通道数量，默认3
    """
    # 打印当前使用的通道数
    print(f"\n【MIP处理】当前设置的通道数量: {n_channels}")
    
    # 忽略低对比度图像警告
    warnings.filterwarnings('ignore')
    
    # 确保输出目录存在
    create_directory(output_proj_path)
    
    # 列出目录中的所有TIFF文件
    files = [f for f in os.listdir(raw_images_path) if f.endswith('.tiff')]
    if not files:
        print(f"警告: 在 {raw_images_path} 中未找到TIFF文件")
        return
    
    # 提取唯一的文件组件（适配p01/p02/p10等格式）
    unique_components = set()
    for f in files:
        import re
        # 正则匹配 p+0-1位前缀+1-2位数字+-（覆盖p01-/p10-/p1-等格式），统一替换为p01-
        normalized_name = re.sub(r'p0*(\d{1,2})-', 'p01-', f)
        unique_components.add(normalized_name)
    
    # 排序以保证处理顺序一致
    sorted_components = sorted(unique_components)
    total = len(sorted_components)
    print(f"找到 {total} 组图像需要进行MIP处理 (每组包含 {n_channels} 个通道)")
    
    # 处理每组图像
    for idx, selected_component in enumerate(sorted_components, 1):
        try:
            # 生成对应通道的文件名（补0规则：1位数字补0，2位数字不补）
            image_files = []
            for i in range(1, n_channels + 1):
                # 格式化通道号：1→01，2→02，10→10
                channel_str = f"p{i:02d}-" if i < 10 else f"p{i}-"
                img_file = selected_component.replace('p01-', channel_str)
                image_files.append(img_file)
            
            # 检查文件是否存在
            full_paths = []
            for img_file in image_files:
                full_path = os.path.join(raw_images_path, img_file)
                if not os.path.exists(full_path):
                    raise FileNotFoundError(f"文件不存在: {full_path}")
                full_paths.append(full_path)
            
            # 读取图像并执行MIP
            images = []
            for path in full_paths:
                image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if image is None:
                    raise ValueError(f"无法读取图像: {path}")
                images.append(image)
            max_projection = np.max(np.stack(images, axis=0), axis=0)
            
            # 保存结果
            output_file = os.path.join(output_proj_path, selected_component)
            if not cv2.imwrite(output_file, max_projection):
                raise ValueError(f"无法保存图像: {output_file}")
            
            print(f"[{idx}/{total}] MIP完成: {selected_component}")
            
        except FileNotFoundError as e:
            print(f"错误: 文件未找到 - {e}")
        except Exception as e:
            print(f"错误: 处理 {selected_component} 时出错 - {e}")

def convert_tiff_to_jpg(tiff_folder, jpeg_output_folder):
    """
    将TIFF图像转换为JPG格式
    
    参数:
        tiff_folder: TIFF文件所在文件夹
        jpeg_output_folder: JPG保存文件夹
    """
    # 确保输出目录存在
    create_directory(jpeg_output_folder)
    
    # 获取所有TIFF文件
    tiff_files = [f for f in os.listdir(tiff_folder) if f.endswith('.tiff')]
    if not tiff_files:
        print(f"警告: 在 {tiff_folder} 中未找到TIFF文件")
        return
    
    total = len(tiff_files)
    print(f"找到 {total} 个TIFF文件需要转换为JPG")
    
    # 转换每个文件
    for idx, tiff_file in enumerate(tiff_files, 1):
        try:
            # 读取16位TIFF图像
            tiff_path = os.path.join(tiff_folder, tiff_file)
            tiff_image = cv2.imread(tiff_path, cv2.IMREAD_ANYDEPTH)
            
            if tiff_image is None:
                raise ValueError(f"无法读取图像: {tiff_path}")
            
            # 转换为8位图像
            eight_bit_image = cv2.normalize(
                tiff_image, None, 0, 255, 
                cv2.NORM_MINMAX, dtype=cv2.CV_8U
            )
            
            # 转换为RGB格式
            rgb_image = cv2.cvtColor(eight_bit_image, cv2.COLOR_GRAY2RGB)
            
            # 构造输出文件名
            output_filename = os.path.splitext(tiff_file)[0] + '.jpg'
            output_path = os.path.join(jpeg_output_folder, output_filename)
            
            # 保存JPG
            cv2.imwrite(output_path, rgb_image)
            print(f"[{idx}/{total}] 转换完成: {output_filename}")
            
        except Exception as e:
            print(f"错误: 转换 {tiff_file} 时出错 - {e}")

def main():
    # 设置命令行参数解析（-n改为-p）
    parser = argparse.ArgumentParser(description='图像批处理工具：MIP投影 + TIFF转JPG')
    parser.add_argument('-f', '--folder', required=True, 
                        help='原始图像根文件夹路径 (例如: /NNRCC_Image/raw_images/UHYG/UHYG_20260126_1/)')
    parser.add_argument('-o', '--output-folder', default=None,
                        help='处理结果根文件夹路径；默认由 raw_images 路径自动替换为 processed_data')
    parser.add_argument('-p', '--planes', type=int, default=3,  # 改为-p/--planes
                        help='通道/平面数量，默认3')
    
    args = parser.parse_args()
    
    # 打印核心参数信息
    print("="*60)
    print("图像批处理工具 - 参数配置")
    print("="*60)
    print(f"原始图像根文件夹: {args.folder}")
    if args.output_folder:
        print(f"处理结果根文件夹: {args.output_folder}")
    print(f"通道/平面数量 (-p/--planes): {args.planes}")  # 对应修改提示文字
    print("="*60)
    
    # 定义路径结构
    root_folder = args.folder
    raw_images_path = os.path.join(root_folder, 'Images')
    output_root = args.output_folder if args.output_folder else root_folder.replace('raw_images', 'processed_data')
    proj_path = os.path.join(output_root, 'projection')
    jpg_path = os.path.join(output_root, 'jpg')
    
    # 打印路径信息
    print(f"\n自动推导的路径:")
    print(f"  - 原始图像路径: {raw_images_path}")
    print(f"  - MIP结果路径: {proj_path}")
    print(f"  - JPG结果路径: {jpg_path}")
    
    # 验证原始图像文件夹是否存在
    if not os.path.exists(raw_images_path):
        print(f"\n错误: 原始图像文件夹不存在 - {raw_images_path}")
        return
    
    print("\n" + "="*60)
    print("开始执行最大密度投影(MIP)")
    print("="*60)
    # 传入修改后的参数args.planes
    maximum_intensity_projection(raw_images_path, proj_path, args.planes)
    
    print("\n" + "="*60)
    print("开始转换TIFF到JPG")
    print("="*60)
    convert_tiff_to_jpg(proj_path, jpg_path)
    
    print("\n" + "="*60)
    print("所有处理完成！")
    print(f"MIP结果路径: {proj_path}")
    print(f"JPG结果路径: {jpg_path}")
    print(f"本次处理使用的通道/平面数量: {args.planes}")
    print("="*60)

if __name__ == "__main__":
    main()