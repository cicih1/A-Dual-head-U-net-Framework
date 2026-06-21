from utils.head import CatheterAnalyzer
import os
import numpy as np
import cv2
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt


def extract_skeleton(img):
    points = np.column_stack(np.where(img > 0))
    points = np.flip(points, axis=1)
    return points


def get_tip_points(skeleton_points, tip_point, n_points=40):
    """获取距离头部最近的n个点"""
    distances = np.sqrt(np.sum((skeleton_points - tip_point) ** 2, axis=1))
    nearest_indices = np.argsort(distances)[:n_points]
    return skeleton_points[nearest_indices]


def fit_centered_line(points, tip_point, line_length=60):
    """以指定点为中心拟合直线"""
    # 使用线性回归拟合所有点
    X = points[:, 0].reshape(-1, 1)
    y = points[:, 1]
    reg = LinearRegression().fit(X, y)

    # 计算直线方向向量
    direction = np.array([1, reg.coef_[0]])
    direction = direction / np.linalg.norm(direction)  # 单位化

    # 计算所有点到tip的向量的点积，若平均值为正，则反转方向
    dot_products = np.dot(points - tip_point, direction)
    if np.mean(dot_products) > 0:
        direction = -direction

    # 计算直线起点和终点
    half_length = line_length / 2
    start_point = tip_point - direction * half_length
    end_point = tip_point + direction * half_length

    return start_point, end_point, tip_point


def visialize_tip_vector(original_img, skeleton_points, tip_point):
    """可视化骨架和拟合的直线"""
    # 获取头部附近的点
    tip_region_points = get_tip_points(skeleton_points, tip_point, n_points=40)

    # 拟合直线
    start_point, end_point, center_point = fit_centered_line(tip_region_points, tip_point)

    # 创建图像
    plt.figure(figsize=(12, 4))

    # 显示原始图像和骨架
    plt.subplot(121)
    plt.imshow(original_img, cmap='gray')
    plt.scatter(skeleton_points[:, 0], skeleton_points[:, 1],
               c='blue', s=1, alpha=0.5, label='Skeleton')
    plt.scatter(tip_point[0], tip_point[1],
               c='red', s=50, label='Tip Point')
    plt.title('Full Skeleton')
    plt.legend()
    plt.axis('equal')

    # 显示头部区域的放大图
    plt.subplot(122)
    # 计算放大区域的范围
    margin = 50
    x_min = max(0, int(min(tip_region_points[:, 0]) - margin))
    x_max = min(original_img.shape[1], int(max(tip_region_points[:, 0]) + margin))
    y_min = max(0, int(min(tip_region_points[:, 1]) - margin))
    y_max = min(original_img.shape[0], int(max(tip_region_points[:, 1]) + margin))

    plt.imshow(original_img[y_min:y_max, x_min:x_max], cmap='gray')
    plt.scatter(tip_region_points[:, 0] - x_min, tip_region_points[:, 1] - y_min,
               c='blue', s=20, alpha=0.5, label='Tip Region')
    plt.scatter(center_point[0] - x_min, center_point[1] - y_min,
               c='green', s=50, label='Center Point')
    plt.plot([start_point[0] - x_min, end_point[0] - x_min],
             [start_point[1] - y_min, end_point[1] - y_min],
             'r-', linewidth=2, label='Fitted Line')
    plt.title('Tip Region (Zoomed)')
    plt.legend()
    plt.axis('equal')

    plt.tight_layout()
    plt.show()


'''if __name__ == "__main__":
    imgs = [f for f in os.listdir('../v2_data/centerline/catheter')]

    analyzer = CatheterAnalyzer()
    for img in imgs:
        path = '../v2_data/centerline/catheter/' + img
        tip = analyzer.process_image(path)

        skeleton_img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        skeleton = extract_skeleton(skeleton_img)

        visialize_tip_vector(skeleton_img, skeleton, tip)'''
