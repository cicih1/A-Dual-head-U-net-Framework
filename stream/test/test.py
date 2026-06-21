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

    def display_results(self, image: np.ndarray, results: Dict[str, Any]):
        """显示处理结果"""
        if results is None:
            cv2.imshow('Original', image)
            return

        # 显示原始图像
        cv2.imshow('Original', image)
        cv2.imwrite('test_results/original.png', image)

        # 显示分割结果
        if 'segmentation' in results:
            seg_results = results['segmentation']['segmentation_results']
            for mode, mask in seg_results.items():
                cv2.imshow(f'Segmentation_{mode}', mask)
                cv2.imwrite(f'test_results/segmentation_{mode}.png', mask)

        # 显示骨架结果
        if 'skeletons' in results:
            for mode, skeleton in results['skeletons'].items():
                cv2.imshow(f'Skeleton_{mode}', skeleton)
                cv2.imwrite(f'test_results/skeleton_{mode}.png', skeleton)

        # 显示分析结果
        if 'analysis' in results and results['analysis']:
            if results['analysis']['visualization'] is not None:
                cv2.imshow('Analysis', results['analysis']['visualization'])
                cv2.imwrite('test_results/analysis.png',
                           results['analysis']['visualization'])

            # 打印调整建议
            adjustment = results['analysis']['adjustment']
            print("\n调整建议：")
            if adjustment == 1:
                print('向右调整')
            elif adjustment == -1:
                print('向左调整')
            else:
                print('保持当前位置')

            # 打印角度
            print(f"当前角度：{results['analysis']['angle']:.1f}度")

            # 保存详细结果
            with open('test_results/analysis_details.txt', 'w') as f:
                f.write(f"导管头部位置: {results['analysis']['tip_position']}\n")
                f.write(f"角度: {results['analysis']['angle']:.1f}度\n")
                f.write(f"调整建议: {'向右' if adjustment == 1 else '向左' if adjustment == -1 else '保持不变'}\n")


def main():
    # 创建测试文件夹
    import os
    if not os.path.exists('test_results'):
        os.makedirs('test_results')

    # 读取测试图片
    test_image_path = './exp/7.jpg'  # 替换为你的测试图片路径
    image = cv2.imread(test_image_path)
    if image is None:
        print(f"无法读取图片: {test_image_path}")
        return

    # 创建测试器实例
    tester = ImageTester()

    # 处理图片
    print(f"开始处理图片: {test_image_path}")
    results = tester.process_image(image)

    # 显示结果
    if results is not None:
        tester.display_results(image, results)
        print("\n处理完成。结果已保存到 test_results 文件夹")
        print("按任意键退出...")
        cv2.waitKey(0)
    else:
        print("处理失败")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()