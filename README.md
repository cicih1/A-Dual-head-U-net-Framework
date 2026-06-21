# A Dual-head U-Net Framework

本仓库为机器视觉课程大作业的相关代码，包含双任务图像分割、骨架与轨迹处理、几何特征计算、位姿状态分类、实验分析及可视化素材。

主要内容：

- `_1_train_v2.py`：模型训练入口；
- `stream/segmentation.py`：血管与介入机器人区域分割；
- `stream/featureExtraction.py`：掩膜清理与骨架提取；
- `stream/resultAnalysis.py`：方向拟合、角度计算与位姿状态分类；
- `stream/test/`：测试脚本、实验记录及结果图表。

受 GitHub 单文件大小限制，模型权重 `vessel.pth` 和 `catheter.pth` 未上传。运行推理代码前，请将相应权重放入 `stream/data/`。
