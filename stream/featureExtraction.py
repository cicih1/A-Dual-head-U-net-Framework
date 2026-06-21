from skimage import morphology
from scipy.ndimage import binary_hit_or_miss
from typing import Dict, Any, Tuple, List, Set
import numpy as np
import cv2
from scipy import ndimage


class FeatureExtraction:
    def __init__(self):
        self.config = {
            'min_branch_length': 15,
            'min_object_size': 10
        }

    def prune_skeleton(self, skeleton: np.ndarray, min_branch_length: int = 10) -> np.ndarray:
        pruned_skeleton = skeleton.copy()

        neighbors = [(-1, -1), (-1, 0), (-1, 1),
                     (0, -1), (0, 1),
                     (1, -1), (1, 0), (1, 1)]

        endpoints, crosspoints = self._find_special_points(skeleton, neighbors)

        for endpoint in endpoints:
            path = self._trace_path(pruned_skeleton, endpoint, crosspoints, endpoints, neighbors)

            for i in range(4):
                if path:
                    path.pop()
            if len(path) < min_branch_length:
                for x, y in path:
                    pruned_skeleton[y, x] = 0

        return pruned_skeleton

    def _find_special_points(self, skeleton: np.ndarray, neighbors: List[Tuple[int, int]]) \
                                -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        height, width = skeleton.shape
        endpoints = []
        crosspoints = []

        for y in range(1, height - 1):
            for x in range(1, width - 1):
                if skeleton[y, x] == 0:
                    continue

                neighbor_count = sum(1 for dy, dx in neighbors if skeleton[y + dy, x + dx] == 1)

                if neighbor_count == 1:
                    endpoints.append((x, y))
                elif neighbor_count >= 3:
                    crosspoints.append((x, y))

        return endpoints, crosspoints

    def _trace_path(self, skeleton: np.ndarray, start_point: Tuple[int, int], crosspoints: List[Tuple[int, int]],
                    endpoints: List[Tuple[int, int]], neighbors:List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        current = start_point
        path = [current]
        visited = set([current])
        height, width = skeleton.shape

        while True:
            x, y = current
            found_next = False

            # 检查8邻域
            for dy, dx in neighbors:
                next_x, next_y = x + dx, y + dy

                # 检查边界
                if (next_x < 0 or next_x >= width or
                        next_y < 0 or next_y >= height):
                    continue

                # 若该像素为骨架且为访问过，加入visited
                if (skeleton[next_y, next_x] == 1 and
                        (next_x, next_y) not in visited):
                    current = (next_x, next_y)
                    path.append(current)
                    visited.add(current)
                    found_next = True

                    if current in crosspoints or current in endpoints:
                        break

            if not found_next:
                break

        return path

    def connect_gaps(self, skeleton: np.ndarray) -> np.ndarray:
        """连接骨架中的小间隙"""
        result = skeleton.copy()
        endpoints = self.detect_endpoints(skeleton)

        for i, p1 in enumerate(endpoints):
            for p2 in endpoints[i + 1:]:
                dist = np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
                if dist < self.gap_threshold:
                    # 使用直线连接断开的点
                    cv2.line(result, p1, p2, 255, 1)

        return result

    def detect_endpoints(self, skeleton: np.ndarray) -> List[Tuple[int, int]]:
        """检测骨架图中的端点"""
        kernel = np.array([[1, 1, 1],
                           [1, 10, 1],
                           [1, 1, 1]])

        skeleton_bin = (skeleton > 127).astype(np.uint8)
        conv = ndimage.convolve(skeleton_bin, kernel)
        endpoints = np.where((conv == 11) & (skeleton_bin == 1))

        return list(zip(endpoints[1], endpoints[0]))  # 返回(x,y)格式

    def process(self, frame: np.ndarray, seg_result: Dict) -> Dict[str, Any]:
        try:
            results = {}

            for mode, mask in seg_result['segmentation_results'].items():
                binary_mask = mask.copy()
                binary_mask[binary_mask == 255] = 1

                cleaned_mask = morphology.remove_small_objects(
                    binary_mask.astype(bool),
                    connectivity=2,
                    min_size=self.config['min_object_size']
                )
                cleaned_mask = morphology.remove_small_holes(
                    cleaned_mask,
                    connectivity=2
                )

                skeleton = morphology.skeletonize(cleaned_mask)
                skeleton = skeleton.astype(np.uint8)

                cleaned_skeleton = morphology.remove_small_objects(
                    skeleton.astype(bool),
                    connectivity=2,
                    min_size=self.config['min_object_size']
                )

                '''pruned_skeleton = self.prune_skeleton(
                    cleaned_skeleton,
                    min_branch_length=self.config['min_branch_length']
                )'''

                connected_skeleton = self.connect_gaps(cleaned_skeleton)

                final_skeleton = connected_skeleton.astype(np.uint8) * 255

                results[mode] = final_skeleton

                '''cv2.imshow(mode, final_skeleton)
                cv2.waitKey(0)'''

            return {
                'skeletons': results,
                'original_frame': seg_result['original_frame']
            }

        except Exception as e:
            print(f"特征提取错误：{str(e)}")
            return None

    def update_config(self, new_config: dict):
        self.config.update(new_config)
