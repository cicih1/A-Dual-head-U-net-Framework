import cv2
import numpy as np
from segmentation import Segmentation
from featureExtraction import FeatureExtraction
from resultAnalysis import ResultAnalysis
from typing import Dict, Any


class ImageTester:
    """单张图片测试类"""
    def __init__(self):
        self.segmentation = Segmentation()
        self.feature_extraction = FeatureExtraction()
        self.result_analysis = ResultAnalysis()

    def process_image(self, image: np.ndarray) -> Dict[str, Any]:
        """处理单张图片"""
        # 1. 分割
        print("执行分割...")
        seg_result = self.segmentation.process(image)
        if seg_result is None:
            print("分割失败")
            return None
        print("分割完成")

        # 2. 特征提取
        print("执行特征提取...")
        feature_result = self.feature_extraction.process(image, seg_result)
        if feature_result is None:
            print("特征提取失败")
            return None
        print("特征提取完成")

        # 3. 结果分析
        print("执行结果分析...")
        analysis_result = self.result_analysis.process(image, feature_result)
        if analysis_result is None:
            print("结果分析失败")
            return None
        print("结果分析完成")

        return {
            'segmentation': seg_result,
            'features': feature_result,
            'analysis': analysis_result
        }

    def display_results(self, image_name, results, image):
        output_path = 'exp_results.txt'

        with open(output_path, 'a') as f:
            f.write(f"Image {image_name}:\n")
            f.write(f"Angle: {results['analysis']['angle']:.2f}\n")  # 保留2位小数
            f.write(f"Class: {results['analysis']['classification']}\n\n")

        # 存储分割结果
        if 'segmentation' in results:
            seg_results = results['segmentation']['segmentation_results']
            for mode, mask in seg_results.items():
                cv2.imwrite(f"exp_results/{image_name.replace('.txt', '')}_segmentation_{mode}.png", mask)

        # 存储骨架结果
        if 'features' in results:
            for mode in ['vessel', 'catheter']:
                skeleton = results['features']['skeletons'][mode]
                height, width = skeleton.shape
                img = np.zeros((height, width, 1), dtype=np.uint8)
                img[skeleton > 0] = 255
                cv2.imwrite(f"exp_results/{image_name.replace('.txt', '')}_skeleton_{mode}.png", img)

        # 存储分析结果
        if 'analysis' in results and results['analysis']:
            if results['analysis']['visualization'] is not None:
                skeleton = results['analysis']['visualization']
                background = image.copy()
                mask = np.any(skeleton > 0, axis=2)
                background[mask] = skeleton[mask]
                cv2.imwrite(f"exp_results/{image_name.replace('.txt', '')}_analysis.png", background)


def main():
    # 创建测试文件夹
    import os

    exp_dir = './exp/'

    # 读取测试图片
    image_files = [f for f in os.listdir(exp_dir) if f.lower().endswith('.jpg')]
    if not image_files:
        print(f"在 {exp_dir} 目录下未找到jpg图片")
        return

    # 创建测试器实例
    tester = ImageTester()

    for image_file in image_files:
        image_path = os.path.join(exp_dir, image_file)
        print(f"\n开始处理图片: {image_file}")

        image = cv2.imread(image_path)
        results = tester.process_image(image)

        # 显示结果
        if results is not None:
            tester.display_results(image_file, results, image)
            print(f"\n图片{image_file}处理完成")
        else:
            print(f"图片{image_file}处理失败")

    print("\n所有图片处理完成。结果已保存")
    print("按任意键退出...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()