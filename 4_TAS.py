# 导入所需的库
import mahotas
import os
import csv

# 指定JPEG所在文件夹
origin_path = r'/NNRCC_Image/processed_data/UHYG/UHYG_20240718/RGB/'
# 创建保存CSV文件的目录
output_folder =  r'/NNRCC_Image/processed_data/UHYG/UHYG_20240718/csv/'
os.makedirs(output_folder, exist_ok=True)

# 创建CSV文件并写入特征数据
csv_file_path = os.path.join(output_folder, 'TAS_features.csv')
with open(csv_file_path, 'w', newline='') as csvfile:
    csvwriter = csv.writer(csvfile)
    header = ['Filename', 'Type'] + [f'TAS_Feature_{i}' for i in range(0, 54)]  # 54个TAS特征
    csvwriter.writerow(header)  # 写入CSV文件头部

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
                image = mahotas.imread(image_path, as_grey=True)

                # 计算Threshold Adjacency Statistics (TAS) 特征
                tas_features = mahotas.features.tas(image)

                # 将文件名、类型描述和TAS特征写入CSV文件
                row = [file, type_description] + list(tas_features)
                print(file)
                csvwriter.writerow(row)

print("finished!")