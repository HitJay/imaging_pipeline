import mahotas
import os
import csv
import torch
from transformers import AutoImageProcessor, AutoModel
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import numpy as np

# 指定JPEG所在文件夹
origin_path = r'/NNRCC_Image/processed_data/UHYG/UHYG_20240718/PRGB/'
# 创建保存CSV文件的目录
output_folder = r'/NNRCC_Image/processed_data/UHYG/UHYG_20240718/csv/'
file_name = r'240718_DINO2_CP_STD_features.csv'
# 定义维度
components = 384

os.makedirs(output_folder, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

processor = AutoImageProcessor.from_pretrained('facebook/dinov2-small')  # base/small
model = AutoModel.from_pretrained('facebook/dinov2-small').to(device)  # base/small
print(model)

# 收集所有特征
all_features = []
file_info = []

for root, dirs, files in os.walk(origin_path):
    for file in files:
        if file.endswith('.jpg'):
            # 提取类型描述
            type_description = os.path.basename(root)

            # Skip processing if the type description is ".ipynb_checkpoints"
            if type_description == ".ipynb_checkpoints":
                continue

            # 读取图像
            image_path = os.path.join(root, file)
            image = mahotas.imread(image_path, as_grey=False)

            # 计算DINO_v2特征
            with torch.no_grad():
                inputs = processor(images=image, return_tensors='pt').to(device)
                outputs = model(**inputs)
                image_features = outputs.last_hidden_state
                image_features = image_features.mean(dim=1).cpu().numpy().squeeze()

            # 收集特征和文件信息
            all_features.append(image_features)
            file_info.append([file, type_description])
            print(file)

# 将特征转化为numpy数组
all_features = np.array(all_features)

# # PCA降维
# pca = PCA(n_components=pca_components)
# all_features_pca = pca.fit_transform(all_features)

# 标准化
scaler = StandardScaler()
all_features_standardized = scaler.fit_transform(all_features)

# 创建CSV文件并写入特征数据
csv_file_path = os.path.join(output_folder, file_name)
with open(csv_file_path, 'w', newline='') as csvfile:
    csvwriter = csv.writer(csvfile)
    header = ['Filename', 'Type'] + [f'DINO_Feature_{i}' for i in range(0, components)]  # 根据pca_components定义特征列
    csvwriter.writerow(header)  # 写入CSV文件头部

    for info, features in zip(file_info, all_features_standardized):
        row = info + features.tolist()
        csvwriter.writerow(row)