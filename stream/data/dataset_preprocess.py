import os
import random
import cv2
from PIL import Image, ImageEnhance, ImageStat
import numpy as np


def process_images(input_dir, output_dir, target_resolution=(512, 512), contrast_factor=1.5):
    image_files = os.listdir(input_dir)

    # 打乱顺序
    random.shuffle(image_files)

    for idx, filename in enumerate(image_files):
        img_path = os.path.join(input_dir, filename)
        with Image.open(img_path) as img:
            if img.mode != 'L':
                img = img.convert('L')
            img = np.array(img)

            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            h, w = img.shape[:2]
            th, tw = (480, 480)
            start_x = (w - tw) // 2
            start_y = (h - th) // 2
            img = img[start_y:start_y + th, start_x:start_x + tw]

            img = cv2.resize(img, target_resolution, interpolation=cv2.INTER_LINEAR)

            # 增强对比度
            enhancer = ImageEnhance.Contrast(Image.fromarray(img))
            img = np.array(enhancer.enhance(contrast_factor))

            img = Image.fromarray(img)

            output_path = os.path.join(output_dir, f"{idx + 35}.jpg")
            img.save(output_path)
            print(f"Processed and saved: {output_path}")


input_dir = '../test/exp'
output_dir = '../test/exp'
process_images(input_dir, output_dir)
