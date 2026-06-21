import numpy as np
import cv2
from scipy import ndimage
from typing import List, Tuple, Set
import math
import os


class CatheterAnalyzer:
    def __init__(self, gap_threshold=20, smoothness_weight=2,
                 length_weight=0.5, direction_weight=3,
                 boundary_margin=10):
        self.gap_threshold = gap_threshold
        self.smoothness_weight = smoothness_weight
        self.length_weight = length_weight
        self.direction_weight = direction_weight
        self.boundary_margin = boundary_margin
        self.path = ''

    def process_image(self, image: np.ndarray):
        if image is None:
            raise ValueError("无法读取图像")

        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        self.skeleton = image

        # 确保图像是二值图像
        _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

        # 处理断开的情况
        connected_skeleton = self.connect_gaps(binary)

        # 查找端点和边界点
        endpoints = self.detect_endpoints(connected_skeleton)
        boundary_points = self.detect_boundary_points(connected_skeleton)

        # 过滤边界区域的点
        endpoints = self.filter_endpoints(endpoints, connected_skeleton)

        # 追踪路径并分析
        paths = self.trace_all_paths(connected_skeleton, boundary_points)
        tip_point = self.find_catheter_tip(paths, boundary_points)

        # 可视化结果
        # result_image = self.visualize_results(connected_skeleton, endpoints, boundary_points, tip_point)

        # return result_image
        return tip_point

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

    def detect_boundary_points(self, skeleton: np.ndarray) -> List[Tuple[int, int]]:
        """检测与图像边界相交的点"""
        h, w = skeleton.shape
        boundary_points = []
        margin = self.boundary_margin

        # 检查上边界区域
        for x in range(w):
            for y in range(margin):
                if skeleton[y, x] > 127:
                    boundary_points.append((x, y))

        # 检查下边界区域
        for x in range(w):
            for y in range(h - margin, h):
                if skeleton[y, x] > 127:
                    boundary_points.append((x, y))

        # 检查左边界区域
        for y in range(margin, h - margin):  # 避免重复检查角落
            for x in range(margin):
                if skeleton[y, x] > 127:
                    boundary_points.append((x, y))

        # 检查右边界区域
        for y in range(margin, h - margin):  # 避免重复检查角落
            for x in range(w - margin, w):
                if skeleton[y, x] > 127:
                    boundary_points.append((x, y))

        return boundary_points

    def is_boundary_point(self, point: Tuple[int, int],
                          image_shape: Tuple[int, int]) -> bool:
        """判断一个点是否在边界区域内"""
        x, y = point
        h, w = image_shape
        margin = self.boundary_margin

        return (y < margin or  # 上边界
                y >= h - margin or  # 下边界
                x < margin or  # 左边界
                x >= w - margin)  # 右边界

    def filter_endpoints(self, endpoints: List[Tuple[int, int]],
                         skeleton: np.ndarray) -> List[Tuple[int, int]]:
        """过滤端点，移除边界区域的端点"""
        filtered_endpoints = []
        h, w = skeleton.shape

        for point in endpoints:
            if not self.is_boundary_point(point, (h, w)):
                filtered_endpoints.append(point)

        return filtered_endpoints

    def trace_path(self, skeleton: np.ndarray, start_point: Tuple[int, int],
                   visited: Set[Tuple[int, int]], max_branch_length=50) -> List[Tuple[int, int]]:
        """
        从起点追踪路径
        max_branch_length: 分支探索的最大长度，防止过度探索
        """

        def explore_branch(point: Tuple[int, int], visited_branch: Set[Tuple[int, int]],
                           depth: int = 0, path_length: int = 0) -> Tuple[List[Tuple[int, int]], int]:
            """
            探索一个分支
            返回: (路径, 路径长度)
            """
            if depth > max_branch_length or path_length > skeleton.shape[0] * skeleton.shape[1]:
                return [], 0

            branch_path = [point]
            current = point
            visited_branch.add(point)

            while True:
                y, x = current[1], current[0]
                neighbors = []

                # 检查8邻域
                for dy in [-1, 0, 1]:
                    for dx in [-1, 0, 1]:
                        if dy == 0 and dx == 0:
                            continue

                        ny, nx = y + dy, x + dx
                        if (0 <= ny < skeleton.shape[0] and
                                0 <= nx < skeleton.shape[1] and
                                skeleton[ny, nx] > 127 and
                                (nx, ny) not in visited_branch):
                            # 检查是否形成环
                            is_loop = False
                            for py, px in [(ny + dy, nx + dx) for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]]:
                                if (0 <= py < skeleton.shape[0] and
                                        0 <= px < skeleton.shape[1] and
                                        (px, py) in visited_branch and
                                        (px, py) != current):
                                    is_loop = True
                                    break
                            if not is_loop:
                                neighbors.append((nx, ny))

                if len(neighbors) == 0:
                    break
                elif len(neighbors) == 1:
                    next_point = neighbors[0]
                    current = next_point
                    branch_path.append(current)
                    visited_branch.add(current)
                else:  # 遇到分叉
                    best_continuation = []
                    max_length = 0

                    for next_point in neighbors:
                        new_visited = visited_branch.copy()
                        continuation, length = explore_branch(next_point, new_visited, depth + 1, len(branch_path))
                        if length > max_length:
                            max_length = length
                            best_continuation = continuation

                    if best_continuation:
                        branch_path.extend(best_continuation)
                    break

            return branch_path, len(branch_path)

        # 从起点开始探索
        visited_main = visited.copy()
        best_path, _ = explore_branch(start_point, visited_main)

        # 更新总体已访问集合
        visited.update(visited_main)

        return best_path

    def trace_all_paths(self, skeleton: np.ndarray, boundary_points: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        """追踪所有可能的路径"""
        paths = []
        visited = set()

        for boundary_point in boundary_points:
            if boundary_point not in visited:
                # print(self.path, ': ', boundary_point)

                path = self.trace_path(skeleton, boundary_point, visited)
                paths.append(path)

        return paths

    def calculate_smoothness(self, path: List[Tuple[int, int]]) -> float:
        """计算路径的平滑度"""
        if len(path) < 3:
            return 0

        smoothness = 0
        for i in range(1, len(path) - 1):
            # 计算连续三点形成的角度
            p1, p2, p3 = path[i - 1], path[i], path[i + 1]
            vec1 = (p2[0] - p1[0], p2[1] - p1[1])
            vec2 = (p3[0] - p2[0], p3[1] - p2[1])

            # 计算向量夹角的余弦值
            dot_product = vec1[0] * vec2[0] + vec1[1] * vec2[1]
            norm1 = math.sqrt(vec1[0] ** 2 + vec1[1] ** 2)
            norm2 = math.sqrt(vec2[0] ** 2 + vec2[1] ** 2)

            if norm1 * norm2 == 0:
                continue

            cos_angle = dot_product / (norm1 * norm2)
            # 转换为角度并累加
            smoothness += abs(cos_angle)

        return smoothness / (len(path) - 2) if len(path) > 2 else 0

    def calculate_direction_consistency(self, path: List[Tuple[int, int]]) -> float:
        """计算路径方向的一致性"""
        if len(path) < 2:
            return 0

        # 计算整体方向
        start, end = path[0], path[-1]
        main_direction = (end[0] - start[0], end[1] - start[1])
        main_norm = math.sqrt(main_direction[0] ** 2 + main_direction[1] ** 2)

        if main_norm == 0:
            return 0

        consistency = 0
        for i in range(len(path) - 1):
            # 计算每个段的方向
            curr_direction = (path[i + 1][0] - path[i][0],
                              path[i + 1][1] - path[i][1])
            curr_norm = math.sqrt(curr_direction[0] ** 2 + curr_direction[1] ** 2)

            if curr_norm == 0:
                continue

            # 计算与主方向的一致性
            dot_product = (main_direction[0] * curr_direction[0] +
                           main_direction[1] * curr_direction[1])
            consistency += abs(dot_product / (main_norm * curr_norm))

        return consistency / (len(path) - 1)

    def calculate_path_score(self, path: List[Tuple[int, int]],
                             boundary_points: List[Tuple[int, int]]) -> float:
        """计算路径得分"""
        score = 0

        # 长度因素
        score += len(path) * self.length_weight

        # 平滑度
        smoothness = self.calculate_smoothness(path)
        score += smoothness * self.smoothness_weight

        # 方向一致性
        direction_consistency = self.calculate_direction_consistency(path)
        score += direction_consistency * self.direction_weight

        # print(self.path, ': ', len(path), ' ', smoothness, ' ', direction_consistency, ' ', score)

        return score

    def find_catheter_tip(self, paths: List[List[Tuple[int, int]]],
                          boundary_points: List[Tuple[int, int]]) -> Tuple[int, int]:
        """找到导管头部"""
        best_path = None
        max_score = float('-inf')

        for path in paths:
            score = self.calculate_path_score(path, boundary_points)

            # 检查路径是否至少有一个端点不在边界区域
            has_non_boundary_endpoint = False
            for endpoint in [path[0], path[-1]]:
                if not self.is_boundary_point(endpoint, (self.skeleton.shape[0], self.skeleton.shape[1])):
                    has_non_boundary_endpoint = True
                    break

            if has_non_boundary_endpoint and score > max_score:
                max_score = score
                best_path = path

        if best_path:
            # 返回非边界点的端点
            if best_path[0] in boundary_points:
                return best_path[-1]
            return best_path[0]

        return None

    def visualize_results(self, skeleton: np.ndarray,
                          endpoints: List[Tuple[int, int]],
                          boundary_points: List[Tuple[int, int]],
                          tip_point: Tuple[int, int]) -> np.ndarray:
        """可视化结果"""
        # 创建彩色图像
        result = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)

        # 显示边界区域
        h, w = skeleton.shape
        margin = self.boundary_margin

        # 绘制边界区域（半透明）
        overlay = result.copy()
        # 上边界区域
        cv2.rectangle(overlay, (0, 0), (w, margin), (200, 200, 200), -1)
        # 下边界区域
        cv2.rectangle(overlay, (0, h - margin), (w, h), (200, 200, 200), -1)
        # 左边界区域
        cv2.rectangle(overlay, (0, margin), (margin, h - margin), (200, 200, 200), -1)
        # 右边界区域
        cv2.rectangle(overlay, (w - margin, margin), (w, h - margin), (200, 200, 200), -1)

        # 添加透明效果
        alpha = 0.3
        result = cv2.addWeighted(overlay, alpha, result, 1 - alpha, 0)

        # 标记所有端点
        for point in endpoints:
            cv2.circle(result, point, 5, (0, 0, 255), -1)  # 红色

        # 标记边界点
        for point in boundary_points:
            cv2.circle(result, point, 5, (255, 0, 0), -1)  # 蓝色

        # 特别标记导管头部
        if tip_point:
            cv2.circle(result, tip_point, 7, (0, 255, 0), -1)  # 绿色
            cv2.circle(result, tip_point, 9, (0, 255, 0), 2)

        # 添加图例
        legend_height = 100
        legend = np.ones((legend_height, result.shape[1], 3),
                         dtype=np.uint8) * 255

        # 添加图例文字
        cv2.circle(legend, (30, 20), 5, (0, 0, 255), -1)
        cv2.putText(legend, "Endpoints", (50, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        cv2.circle(legend, (30, 50), 5, (255, 0, 0), -1)
        cv2.putText(legend, "Boundary Points", (50, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        cv2.circle(legend, (30, 80), 5, (0, 255, 0), -1)
        cv2.putText(legend, "Catheter Tip", (50, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # 合并图例和结果图
        final_result = np.vstack([result, legend])

        return final_result


'''def main():
    imgs = [f for f in os.listdir('./v2_data/centerline')]

    # 使用示例
    analyzer = CatheterAnalyzer()
    for img in imgs:
        path = './v2_data/centerline/' + img
        result = analyzer.process_image(path)

        # 显示结果
        cv2.imshow('Catheter Analysis Result', result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # 保存结果
        # cv2.imwrite('./v2_data/tip/' + img, result)
        print(result)


if __name__ == '__main__':
    main()'''