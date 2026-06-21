import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from utils.head import CatheterAnalyzer
import os


def extract_skeleton_points(skeleton_img):
    """从二值化骨架图中提取骨架点坐标"""
    points = np.column_stack(np.where(skeleton_img > 0))
    points = np.flip(points, axis=1)
    return points


def find_nearest_vessel_point(vessel_points, tip_point, eps=10, min_samples=5):
    # print("find nearest vessel point...")
    """找到最接近导管头部的血管骨架点"""
    distances = np.sqrt(np.sum((vessel_points - tip_point) ** 2, axis=1))
    nearest_idx = np.argmin(distances)
    return vessel_points[nearest_idx], nearest_idx


def get_local_vessel_points(vessel_points, center_idx, length=60):
    """获取以某点为中心的局部血管点"""
    # print("get local vessel...")

    def get_8_neighbors(point, all_points, visited):
        """获取一个点的八邻域点的索引"""
        neighbors = []
        for idx in range(len(all_points)):
            if idx not in visited:
                dist = np.sqrt(np.sum((all_points[idx] - point) ** 2))
                # 允许在一定范围内的点都算作邻域点
                if dist <= 2:  # 可以调整这个阈值
                    neighbors.append(idx)
        return neighbors

    half_length = length // 2
    center_point = vessel_points[center_idx]

    # 用于存储结果点的索引
    result_indices = {center_idx}  # 使用集合避免重复

    # 分别向两个方向搜索
    forward_points = {center_idx}
    backward_points = {center_idx}

    # 当前层的点
    current_forward = {center_idx}
    current_backward = {center_idx}

    # 记录已访问的点
    visited = {center_idx}

    max_iterations = 100
    iteration = 0
    prev_size = 0

    while len(result_indices) < length:
        iteration += 1
        if iteration > max_iterations or len(result_indices) == prev_size:
            # 如果达到最大迭代次数或大小没有变化，退出循环
            # print(f"Breaking loop: iteration={iteration}, size={len(result_indices)}")
            break

        prev_size = len(result_indices)

        # 向前搜索
        next_forward = set()
        if len(forward_points) < half_length and current_forward:
            for idx in current_forward:
                neighbors = get_8_neighbors(vessel_points[idx], vessel_points, visited)
                next_forward.update(neighbors)
            visited.update(next_forward)
            forward_points.update(next_forward)
            current_forward = next_forward

        # 向后搜索
        next_backward = set()
        if len(backward_points) < half_length and current_backward:
            for idx in current_backward:
                neighbors = get_8_neighbors(vessel_points[idx], vessel_points, visited)
                next_backward.update(neighbors)
            visited.update(next_backward)
            backward_points.update(next_backward)
            current_backward = next_backward

        # 如果两个方向都没有找到新的点，退出循环
        if not next_forward and not next_backward:
            # print("No new points found in either direction")
            break

        # 更新结果集
        result_indices = forward_points | backward_points

        # 如果找到的点太多，进行截断
        if len(result_indices) > length:
            # 计算所有点到中心点的距离
            distances = np.sqrt(np.sum((vessel_points[list(result_indices)] - center_point) ** 2, axis=1))
            # 保留最近的length个点
            closest_indices = np.argsort(distances)[:length]
            result_indices = set(np.array(list(result_indices))[closest_indices])
            break

    return vessel_points[list(result_indices)]


def fit_vessel_line(points, start_pt_c, end_pt_c, line_length=40):
    """拟合血管直线"""
    # print("fit vessel line...")

    # 计算x和y方向的方差，判断血管的主要方向
    x_var = np.var(points[:, 0])
    y_var = np.var(points[:, 1])

    # 获取中心点
    center_point = points[len(points) // 2]

    if x_var > y_var:  # 血管更偏向水平方向
        # 使用x预测y的线性回归
        X = points[:, 0].reshape(-1, 1)
        y = points[:, 1]
        reg = LinearRegression().fit(X, y)
        direction = np.array([1, reg.coef_[0]])
    else:  # 血管更偏向竖直方向
        # 使用y预测x的线性回归
        X = points[:, 1].reshape(-1, 1)
        y = points[:, 0]
        reg = LinearRegression().fit(X, y)
        direction = np.array([reg.coef_[0], 1])

    # 归一化方向向量
    direction = direction / np.linalg.norm(direction)
    # print(direction)

    # 计算直线起点和终点
    half_length = line_length / 2
    start_point = center_point - direction * half_length
    end_point = center_point + direction * half_length

    dist_start = np.sqrt(np.sum((start_pt_c - start_point) ** 2))
    dist_end = np.sqrt(np.sum((end_pt_c - start_point) ** 2))
    if dist_start > dist_end:
        start_point, end_point = end_point, start_point

    return start_point, end_point, center_point


def visualize_all(original_img, vessel_skeleton, catheter_skeleton, tip_point,
                  vessel_points, fitted_points, start_point, end_point, center_point):
    """可视化所有结果"""
    print("visualize...")
    plt.figure(figsize=(15, 5))

    # 完整视图
    plt.subplot(131)
    plt.imshow(original_img, cmap='gray')
    # 显示血管骨架
    plt.scatter(vessel_points[:, 0], vessel_points[:, 1],
                c='blue', s=1, alpha=0.5, label='Vessel')
    # 显示导管骨架
    catheter_points = extract_skeleton_points(catheter_skeleton)
    plt.scatter(catheter_points[:, 0], catheter_points[:, 1],
                c='green', s=1, alpha=0.5, label='Catheter')
    plt.scatter(tip_point[0], tip_point[1],
                c='red', s=50, label='Tip')
    plt.title('Complete View')
    plt.legend()
    plt.axis('equal')

    # 局部血管拟合视图
    plt.subplot(132)
    margin = 50
    x_min = max(0, int(min(fitted_points[:, 0]) - margin))
    x_max = min(original_img.shape[1], int(max(fitted_points[:, 0]) + margin))
    y_min = max(0, int(min(fitted_points[:, 1]) - margin))
    y_max = min(original_img.shape[0], int(max(fitted_points[:, 1]) + margin))

    plt.imshow(original_img[y_min:y_max, x_min:x_max], cmap='gray')
    plt.scatter(fitted_points[:, 0] - x_min, fitted_points[:, 1] - y_min,
                c='blue', s=20, alpha=0.5, label='Local Vessel')
    plt.scatter(center_point[0] - x_min, center_point[1] - y_min,
                c='green', s=50, label='Center')
    plt.plot([start_point[0] - x_min, end_point[0] - x_min],
             [start_point[1] - y_min, end_point[1] - y_min],
             'r-', linewidth=2, label='Fitted Line')
    plt.title('Local Vessel Fitting')
    plt.legend()
    plt.axis('equal')

    # 骨架叠加视图
    plt.subplot(133)
    combined_skeleton = cv2.addWeighted(vessel_skeleton, 1, catheter_skeleton, 1, 0)
    plt.imshow(combined_skeleton, cmap='gray')
    plt.scatter(tip_point[0], tip_point[1],
                c='red', s=50, label='Tip')
    plt.scatter(fitted_points[:, 0], fitted_points[:, 1],
                c='blue', s=1, alpha=0.5, label='Fitted Region')
    plt.plot([start_point[0], end_point[0]],
             [start_point[1], end_point[1]],
             'r-', linewidth=2, label='Fitted Line')
    plt.title('Skeleton Overlay')
    plt.legend()
    plt.axis('equal')

    plt.tight_layout()
    plt.show()


# 主程序
def process_image(original_img, vessel_skeleton, catheter_skeleton, tip_point):
    """处理单张图像"""
    # 确保图像是二值化的
    _, vessel_skeleton = cv2.threshold(vessel_skeleton, 127, 255, cv2.THRESH_BINARY)
    _, catheter_skeleton = cv2.threshold(catheter_skeleton, 127, 255, cv2.THRESH_BINARY)

    # 提取血管骨架点
    vessel_points = extract_skeleton_points(vessel_skeleton)

    # 找到最近的血管点
    nearest_point, nearest_idx = find_nearest_vessel_point(vessel_points, tip_point)

    # 获取局部血管点
    local_vessel_points = get_local_vessel_points(vessel_points, nearest_idx, length=60)

    # 拟合直线
    start_point, end_point, center_point = fit_vessel_line(local_vessel_points, line_length=40)

    # 可视化
    visualize_all(original_img, vessel_skeleton, catheter_skeleton, tip_point,
                  vessel_points, local_vessel_points, start_point, end_point, center_point)

    return start_point, end_point, center_point


# 使用示例
# original_img = cv2.imread('original.png', cv2.IMREAD_GRAYSCALE)
# vessel_skeleton = cv2.imread('vessel_skeleton.png', cv2.IMREAD_GRAYSCALE)
# catheter_skeleton = cv2.imread('catheter_skeleton.png', cv2.IMREAD_GRAYSCALE)
# tip_point = np.array([x, y])  # 从tips列表中获取
# start_point, end_point, center_point = process_image(original_img, vessel_skeleton,
#                                                     catheter_skeleton, tip_point)

if __name__ == "__main__":
    imgs = [f for f in os.listdir('../v2_data/centerline/vessel')]

    analyzer = CatheterAnalyzer()
    for img in imgs:
        path_vessel = '../v2_data/centerline/vessel/' + img
        path_catheter = '../v2_data/centerline/catheter/' + img.replace('vessel', 'catheter')
        print(path_vessel)

        tip = analyzer.process_image(path_catheter)

        vessel_skeleton = cv2.imread(path_vessel, cv2.IMREAD_GRAYSCALE)
        catheter_skeleton = cv2.imread(path_catheter, cv2.IMREAD_GRAYSCALE)

        start_point, end_point, center_point = process_image(vessel_skeleton, vessel_skeleton,
                                                             catheter_skeleton, tip)
