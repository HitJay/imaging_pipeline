import os
import numpy as np
import warnings
from skimage import io
from skimage.io import imsave
from skimage import exposure

#****************************************************************************
images_path = r'/NNRCC_Image/raw_images/EJNH/EJNH_20240709_2/Images/'
output_path = r'/NNRCC_Image/processed_data/EJNH/EJNH_20240709_2/projection/'
#****************************************************************************

# 确定需要处理的p-channel数量
n = 4  # 您可以根据需要修改这个值

# 确保输出目录存在
os.makedirs(output_path, exist_ok=True)
# 列出目录中的所有文件
files = os.listdir(images_path)

# 提取唯一的文件组件
unique_components = set()
for f in files:
    if f.endswith('.tiff'):
        # 去掉前缀 'p01', 'p02', ..., 'p0n'
        for i in range(1, n + 1):
            f = f.replace(f'p0{i}', 'p01')
        unique_components.add(f)
        
# 忽略低对比度图像警告
warnings.filterwarnings('ignore')

# 对 unique_components 进行排序
sorted_components = sorted(unique_components)

# 遍历所有 unique_components
for selected_component in sorted_components:
    # 生成 n 个图像文件名，将'p01-', 'p02-', 'p03-'替换为 'p01-'
    image_files = [selected_component.replace('p01-', f'p0{i+1}-') for i in range(n)]
    
    try:
        # 读取这些图像
        images = [io.imread(os.path.join(images_path, img_file)) for img_file in image_files]
        # 如果图像是多通道的，选择一个通道进行最大密度投影
        max_density_projection = np.max(images, axis=0)
        ## 增强图像对比度
        ## max_density_projection = exposure.rescale_intensity(max_density_projection, in_range='image', out_range=(0, 255))
        
        # 保存最大密度投影图像
        output_file = os.path.join(output_path, f'{selected_component}')
        ## imsave(output_file, max_density_projection.astype(np.uint8))
        imsave(output_file, max_density_projection)
        print(f'Saved maximum density projection for {selected_component} to {output_file}')
    except FileNotFoundError as e:
        print(f"File not found for component {selected_component}: {e}")
    except Exception as e:
        print(f"An error occurred for component {selected_component}: {e}")
print('finished!')


