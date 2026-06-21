import cv2
import numpy as np
from segmentation import Segmentation
from featureExtraction import FeatureExtraction
from resultAnalysis import ResultAnalysis
from typing import Dict, Any
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError


class VideoProcessor:
    def __init__(self, source=0):
        self.source = source
        self.cap = None

        self.segmentation = Segmentation()
        self.feature_extraction = FeatureExtraction()
        self.result_analysis = ResultAnalysis()

    def initialize_capture(self):
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise ValueError("无法打开视频源")

    def release(self):
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()

    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        # seg_start = time.time()
        seg_result = self.segmentation.process(frame)
        # seg_time = time.time() - seg_start
        # print(f"分割处理时间: {seg_time:.3f}秒")
        if seg_result is None:
            return None

        # feat_start = time.time()
        feature_result = self.feature_extraction.process(frame, seg_result)
        # feat_time = time.time() - feat_start
        # print(f"特征提取时间: {feat_time:.3f}秒")
        if feature_result is None:
            return None

        # analysis_start = time.time()
        analysis_result = self.result_analysis.process(frame, feature_result)
        # analysis_time = time.time() - analysis_start
        # print(f"结果分析时间: {analysis_time:.3f}秒")
        if analysis_result is None:
            return None

        results = {
            'segmentation': seg_result,
            'features': feature_result,
            'analysis': analysis_result
        }

        return results

    def run(self):
        try:
            self.initialize_capture()
            print("视频源初始化成功")
            print(f"帧率: {int(self.cap.get(cv2.CAP_PROP_FPS))}")
            print(f"分辨率：{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

            frame_count = 0
            process_interval = 10    # 处理间隔帧数
            timeout_duration = 2.0   # 超时时间（秒）

            cv2.namedWindow('Video Feed', cv2.WINDOW_NORMAL)

            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("无法获取画面")
                    break

                cv2.imshow('Video Feed', frame)
                frame_count += 1

                # 每10帧处理一次
                if frame_count % process_interval == 0:
                    process_start_time = time.time()
                    with ThreadPoolExecutor(max_workers=1) as executor:
                        try:
                            future = executor.submit(self.process_frame, frame)
                            results = future.result(timeout=timeout_duration)

                            process_time = time.time() - process_start_time
                            print(f"处理时间: {process_time:.3f}秒")

                            if results is not None:
                                self.display_results(frame, results)
                            else:
                                print("当前帧错误\n")
                        except TimeoutError:
                            process_time = time.time() - process_start_time
                            print(f"处理超时，跳过当前帧（已用时{process_time:.3f}秒）\n")
                            continue

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except Exception as e:
            print(f"处理错误: {str(e)}")
        finally:
            self.release()

    def display_results(self, frame: np.ndarray, results: Dict[str, Any]):
        if results is None:
            cv2.imshow('Original', frame)
            return

        cv2.imshow('Original', frame)

        if 'segmentation' in results:
            seg_results = results['segmentation']['segmentation_results']
            for mode, mask in seg_results.items():
                cv2.imshow(f'Segmentation_{mode}', mask)

        if 'skeleton' in results:
            for mode, skeleton in results['skeletons'].items():
                cv2.imshow(f'skeleton_{mode}', skeleton)

        if 'analysis' in results and results['analysis']:
            if results['analysis']['visualization'] is not None:
                cv2.imshow('Analysis', results['analysis']['visualization'])

            adjustment = results['analysis']['adjustment']
            if adjustment == 1:
                print('向右\n')
            elif adjustment == -1:
                print('向左\n')
            else:
                print('不变\n')

            print(f"当前角度：{results['analysis']['angle']:.1f}度")


def main():
    processor = VideoProcessor(source=2)
    processor.run()


if __name__ == "__main__":
    main()
