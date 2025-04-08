# 导入所需的库
import mahotas
import os
import csv
import torch
from transformers import AutoImageProcessor, AutoModel

#****************************************************************************
# 指定JPEG所在文件夹
origin_path = r'/NNRCC_Image/processed_data/UHYG/UHYG_20240520_1/jpg/'
output_folder =  r'/NNRCC_Image/processed_data/UHYG/UHYG_20240520_1/csv/'
file_name = r'240520_DINO2_features_giant.csv'
#****************************************************************************

os.makedirs(output_folder, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
print(device)

processor = AutoImageProcessor.from_pretrained('facebook/dinov2-giant') ## base/small/giant
model = AutoModel.from_pretrained('facebook/dinov2-giant').to(device) ## base/small/giant
print(model)


# 创建CSV文件并写入特征数据
csv_file_path = os.path.join(output_folder, file_name)
with open(csv_file_path, 'w', newline='') as csvfile:
    csvwriter = csv.writer(csvfile)
    header = ['Filename', 'Type'] + [f'DINO_Feature_{i}' for i in range(0, 1536)]  # 1536/768/384个特征for giant base or small
    csvwriter.writerow(header)  # 写入CSV文件头部

    for root, dirs, files in os.walk(origin_path):
        for file in files:
            if file.endswith('.jpg'):
                print(file)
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
                    inputs = processor(images=image, return_tensors="pt").to(device)
                    outputs = model(**inputs)
                    image_features = outputs.last_hidden_state
                    image_features = image_features.mean(dim=1)

                # 将文件名、类型描述和特征写入CSV文件
                row = [file, type_description] + image_features.squeeze().tolist()
                # print(file)
                csvwriter.writerow(row)