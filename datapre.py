import argparse
import os
import cv2
import pandas as pd
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument('--size', type=int, default=224)
parser.add_argument('--stride', type=int, default=112)  # 添加步长参数
args = parser.parse_args()


# 滑动窗口采样
def generate_train_dataset(size, stride,
                           train_image_path='C:/Users/ARRF/Desktop/XUZIQIANG/updateVIT/image/train/images/',
                           train_label_path='C:/Users/ARRF/Desktop/XUZIQIANG/updateVIT/image/train/labels/'):
    '''
    该函数用来生成训练集，切图方法为滑动窗口采样
    :param size: 切片的大小
    :param stride: 滑动窗口的步长
    :param train_image_path: 切图保存样本的地址
    :param train_label_path: 切图保存标签的地址
    :return:
    '''

    # 用来记录所有的子图的数目
    g_count = 1
    images_path = ['C:/Users/ARRF/Desktop/updateVIT/image/4.png',
                   'C:/Users/ARRF/Desktop/updateVIT/image/1.png',
                   'C:/Users/ARRF/Desktop/updateVIT/image/2.png',
                   'C:/Users/ARRF/Desktop/updateVIT/image/3.png']
    labels_path = ['C:/Users/ARRF/Desktop/updateVIT/image/4_class.png',
                   'C:/Users/ARRF/Desktop/updateVIT/image/1_class.png',
                   'C:/Users/ARRF/Desktop/updateVIT/image/2_class.png',
                   'C:/Users/ARRF/Desktop/updateVIT/image/3_class.png']

    image_path, label_path = [], []
    for i in tqdm(range(len(images_path))):
        image = cv2.imread(images_path[i])
        label = cv2.imread(labels_path[i], cv2.IMREAD_GRAYSCALE)
        X_height, X_width = image.shape[0], image.shape[1]
        for y in range(0, X_height - size + 1, stride):
            for x in range(0, X_width - size + 1, stride):
                image_patch = image[y: y + size, x: x + size, :]
                label_patch = label[y: y + size, x: x + size]
                image_path.append(train_image_path + '%05d.png' % g_count)
                label_path.append(train_label_path + '%05d.png' % g_count)
                cv2.imwrite((train_image_path + '%05d.png' % g_count), image_patch)
                cv2.imwrite((train_label_path + '%05d.png' % g_count), label_patch)
                g_count += 1

                if g_count % 100 == 0:
                    print(f'完成 {g_count} 张图像')

    df = pd.DataFrame({'image': image_path, 'label': label_path})
    df.to_csv('C:/Users/ARRF/Desktop/updateVIT/path_list.csv', index=False)


if __name__ == '__main__':
    os.makedirs('C:/Users/ARRF/Desktop/updateVIT/image/train/images', exist_ok=True)
    os.makedirs('C:/Users/ARRF/Desktop/updateVIT/image/train/labels', exist_ok=True)
    generate_train_dataset(args.size, args.stride)
