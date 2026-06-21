import concurrent.futures._base
import time

import cv2
import numpy as np
from segmentation import Segmentation
from featureExtraction import FeatureExtraction
from resultAnalysis import ResultAnalysis
from typing import Dict, Any
import os
from tqdm import tqdm
import subprocess
from concurrent.futures import ThreadPoolExecutor


class VideoTester:
    def __init__(self):
        self.segmentation = Segmentation()
        self.feature_extraction = FeatureExtraction()
        self.result_analysis = ResultAnalysis()

    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        seg_result = self.segmentation.process(frame)
        if seg_result is None:
            return None

        feature_result = self.feature_extraction.process(frame, seg_result)
        if feature_result is None:
            return None

        analysis_result = self.result_analysis.process(frame, feature_result)
        if analysis_result is None:
            return None

        return {
            'segmentation': seg_result,
            'features': feature_result,
            'analysis': analysis_result
        }

    def save_frame_results(self, frame_number: int, results: Dict, frame: np.ndarray, output_dir: str):
        """保存单帧处理结果"""
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)

        # 保存结果到文本文件
        with open(output_dir + '/results.txt', 'a') as f:
            f.write(f"\nFrame {frame_number}:\n")
            f.write(f"Angle: {results['analysis']['angle']:.2f}\n")
            f.write(f"Class: {results['analysis']['classification']}\n")

        # 保存分割结果
        '''if 'segmentation' in results:
            seg_results = results['segmentation']['segmentation_results']
            for mode, mask in seg_results.items():
                output_path = os.path.join(output_dir, f'frame_{frame_number:04d}_segmentation_{mode}.png')
                cv2.imwrite(output_path, mask)

        # 保存骨架结果
        if 'features' in results:
            for mode in ['vessel', 'catheter']:
                skeleton = results['features']['skeletons'][mode]
                height, width = skeleton.shape
                img = np.zeros((height, width, 1), dtype=np.uint8)
                img[skeleton > 0] = 255
                output_path = os.path.join(output_dir, f'frame_{frame_number:04d}_skeleton_{mode}.png')
                cv2.imwrite(output_path, img)'''

        # 保存处理后的帧
        if 'analysis' in results and results['analysis']['visualization'] is not None:
            skeleton = results['analysis']['visualization']
            output_frame = frame.copy()
            mask = np.any(skeleton > 0, axis=2)
            output_frame[mask] = skeleton[mask]
            output_path = output_dir + '/frames' + f'/frame_{frame_number:04d}.png'
            os.makedirs(output_dir + '/frames', exist_ok=True)
            cv2.imwrite(output_path, output_frame)


def convert_frames_to_video(input_pattern, output_file, fps):
    """使用 FFmpeg 将图片序列转换为视频"""
    try:
        command = [
            'ffmpeg',
            '-framerate', str(fps),
            '-i', input_pattern,
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            output_file
        ]
        subprocess.run(command, check=True)
        return True
    except subprocess.CalledProcessError:
        print("Error: FFmpeg 转换失败")
        return False
    except FileNotFoundError:
        print("Error: 未找到 FFmpeg，请先安装 FFmpeg")
        return False


def main():
    video_path = './video/test3.mp4'
    output_dir = './video'

    tester = VideoTester()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: 无法打开视频文件")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"视频帧数：{total_frames}, FPS: {fps}")

    with open('./video/video_info.txt', 'w') as f:
        f.write(f"FPS: {fps}\n")
        f.write(f"Total Frames: {total_frames}\n")

    with tqdm(total=total_frames, desc='处理视频') as pbar:
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            process_start_time = time.time()
            with ThreadPoolExecutor(max_workers=1) as executor:
                try:
                    future = executor.submit(tester.process_frame, frame)
                    results = future.result(timeout=2.0)

                    if results is not None:
                        tester.save_frame_results(frame_count, results, frame, output_dir)
                    else:
                        print(f"警告：帧{frame_count}处理失败")
                        output_path = output_dir + '/frames' + f'/frame_{frame_count:04d}.png'
                        os.makedirs(output_dir + '/frames', exist_ok=True)
                        cv2.imwrite(output_path, frame)
                except concurrent.futures._base.TimeoutError:
                    process_time = time.time() - process_start_time
                    print(f"处理超时，跳过当前帧（已用时{process_time:.3f}秒）\n")

            frame_count += 1
            pbar.update(1)

    cap.release()

    print("\n正在将图片序列转换为视频...")
    input_pattern = output_dir + '/frames' + '/frame_%04d.png'
    output_video = output_dir + '/output.mp4'
    if convert_frames_to_video(input_pattern, output_video, fps):
        print(f"视频已保存至: {output_video}")
    else:
        print("视频转换失败，请手动使用其他工具转换")


if __name__ == "__main__":
    main()
