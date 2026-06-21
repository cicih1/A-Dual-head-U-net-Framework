import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error


# 1. 基本统计量分析
def basic_statistics(algo_angles, manual_angles1, manual_angles2):
    print("=== 基本统计分析 ===")
    # 计算人工测量的平均值作为参考值
    manual_mean = (manual_angles1 + manual_angles2) / 2

    # 计算误差
    errors = algo_angles - manual_mean

    # 基本统计量
    stats_results = {
        '平均误差': np.mean(errors),
        '误差标准差': np.std(errors),
        '最大误差': np.max(np.abs(errors)),
        '最小误差': np.min(np.abs(errors)),
        '误差中位数': np.median(errors)
    }

    for key, value in stats_results.items():
        print(f"{key}: {value:.2f}")


# 2. 相关性分析
def correlation_analysis(algo_angles, manual_angles1, manual_angles2):
    print("\n=== 相关性分析 ===")
    manual_mean = (manual_angles1 + manual_angles2) / 2

    # Pearson相关系数
    pearson_corr = stats.pearsonr(algo_angles, manual_mean)
    print(f"Pearson相关系数: {pearson_corr[0]:.3f} (p-value: {pearson_corr[1]:.3f})")

    # Spearman相关系数
    spearman_corr = stats.spearmanr(algo_angles, manual_mean)
    print(f"Spearman相关系数: {spearman_corr[0]:.3f} (p-value: {spearman_corr[1]:.3f})")


# 3. 误差指标分析
def error_metrics(algo_angles, manual_angles1, manual_angles2):
    print("\n=== 误差指标分析 ===")
    manual_mean = (manual_angles1 + manual_angles2) / 2

    # 均方误差(MSE)和均方根误差(RMSE)
    mse = mean_squared_error(manual_mean, algo_angles)
    rmse = np.sqrt(mse)

    # 平均绝对误差(MAE)
    mae = mean_absolute_error(manual_mean, algo_angles)

    # 平均相对误差(MAPE)
    mape = np.mean(np.abs((manual_mean - algo_angles) / manual_mean)) * 100

    print(f"均方误差(MSE): {mse:.3f}")
    print(f"均方根误差(RMSE): {rmse:.3f}")
    print(f"平均绝对误差(MAE): {mae:.3f}")
    print(f"平均相对误差(MAPE): {mape:.2f}%")


# 4. 可视化分析
def visualization_analysis(algo_angles, manual_angles1, manual_angles2):
    manual_mean = (manual_angles1 + manual_angles2) / 2

    # 创建图形
    # plt.figure(figsize=(15, 10))
    plt.figure(figsize=(8, 6))

    # 1. 散点图和回归线
    '''plt.subplot(2, 2, 1)
    sns.regplot(x=manual_mean, y=algo_angles)
    plt.title('Algorithm vs Manual Measurement')
    plt.xlabel('Mean of Manual Measurements')
    plt.ylabel('Algorithm Measurements')'''

    # 2. Bland-Altman图
    # plt.subplot(2, 2, 2)
    differences = algo_angles - manual_mean
    mean_diff = np.mean(differences)
    std_diff = np.std(differences)

    plt.scatter(manual_mean, differences, s=100)
    plt.axhline(y=mean_diff, color='r', linestyle='-', linewidth=2)
    plt.axhline(y=mean_diff + 1.96 * std_diff, color='g', linestyle='--', linewidth=2)
    plt.axhline(y=mean_diff - 1.96 * std_diff, color='g', linestyle='--', linewidth=2)
    plt.title('Bland-Altman Plot', fontsize=24)
    plt.xlabel('Mean of Measurements', fontsize=20)
    plt.ylabel('Difference (Algorithm - Manual)', fontsize=20)

    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    # 3. 误差分布直方图
    '''plt.subplot(2, 2, 3)
    sns.histplot(differences, kde=True)
    plt.title('Error Distribution')
    plt.xlabel('Error')
    plt.ylabel('Frequency')

    # 4. 箱线图比较
    plt.subplot(2, 2, 4)
    data = pd.DataFrame({
        'Algorithm': algo_angles,
        'Manual 1': manual_angles1,
        'Manual 2': manual_angles2
    })
    sns.boxplot(data=data)
    plt.title('Distribution Comparison')
    plt.ylabel('Angle')'''

    plt.tight_layout()
    plt.show()


def analyze_angle_errors(df):
    df['error'] = abs(df['angle']/180 - (df['angle_m_1'] + df['angle_m_2']) / (2*180))

    bins = np.arange(0, df['error'].max() + 0.04, 0.04)
    labels = [f'{bins[i]:.3f}-{bins[i+1]:.3f}' for i in range(len(bins)-1)]

    error_stats = pd.cut(df['error'], bins=bins, labels=labels,
                         include_lowest=True).value_counts().sort_index()

    error_percentages = (error_stats / len(df) * 100).round(2)

    results = pd.DataFrame({
        '频数': error_stats,
        '百分比(%)': error_percentages,
        '累计百分比(%)': error_percentages.cumsum().round(2)
    })

    return results


def plot_error_distribution(results):
    plt.figure(figsize=(6, 6))

    # Bar plot
    ax = results['频数'].plot(kind='bar', color='skyblue')

    # Set labels and title
    plt.xlabel('Error Range (%)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Angle Measurement Errors', fontsize=16)

    # Get current x-axis labels and convert them to ratio format
    labels = [label.get_text() for label in ax.get_xticklabels()]
    new_labels = []
    for label in labels:
        start, end = label.split('-')
        # Convert to percentage (multiply by 100) and format
        start_pct = f"{float(start) * 100:.1f}"
        end_pct = f"{float(end) * 100:.1f}"
        new_labels.append(f"{start_pct}%-{end_pct}%")
    plt.xticks(range(len(new_labels)), new_labels, rotation=0, fontsize=12)
    plt.yticks(fontsize=12)

    # Add percentage values on top of each bar
    for i, v in enumerate(results['频数']):
        plt.text(i, v, f'{results["百分比(%)"][i]:.1f}%',
                 ha='center', va='bottom', fontsize=12)

    # Adjust layout
    plt.tight_layout()
    plt.savefig('distribution.svg', format='svg', dpi=1200)
    plt.show()


# 主函数
def main():
    # 读取数据
    df = pd.read_excel('exp_results.xlsx')

    df_filtered = df.drop(df.index[[10, 12, 25, 30]])

    algo_angles = df_filtered['angle'].values
    manual_angles1 = df_filtered['angle_m_1'].values
    manual_angles2 = df_filtered['angle_m_2'].values

    # 运行所有分析
    basic_statistics(algo_angles, manual_angles1, manual_angles2)
    correlation_analysis(algo_angles, manual_angles1, manual_angles2)
    error_metrics(algo_angles, manual_angles1, manual_angles2)
    visualization_analysis(algo_angles, manual_angles1, manual_angles2)

    results = analyze_angle_errors(df_filtered)
    print('\n', results)
    plot_error_distribution(results)


if __name__ == "__main__":
    main()