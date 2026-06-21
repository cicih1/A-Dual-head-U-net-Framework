import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, cohen_kappa_score, matthews_corrcoef
from sklearn.metrics import balanced_accuracy_score, fowlkes_mallows_score, jaccard_score, adjusted_mutual_info_score
import matplotlib.pyplot as plt
import seaborn as sns


def classification_analysis(df):
    # 基本一致性分析
    print("=== 基本一致性分析 ===")
    total = len(df)
    matches = (df['class'] == df['class_m']).sum()
    accuracy = accuracy_score(df['class_m'], df['class'])
    print(f"总样本数: {total}")
    print(f"匹配样本数: {matches}")
    print(f"准确率: {accuracy:.3f} ({matches}/{total})")

    # Cohen's Kappa系数
    kappa = cohen_kappa_score(df['class_m'], df['class'])
    print(f"\nCohen's Kappa系数: {kappa:.3f}")

    # Matthews相关系数
    mcc = matthews_corrcoef(df['class_m'], df['class'])
    print(f"MCC系数：{mcc:.3f}")

    # FM指数
    fm_score = fowlkes_mallows_score(df['class_m'], df['class'])
    print(f"FM指数: {fm_score:.3f}")

    # Jaccard相似度
    jaccard = jaccard_score(df['class_m'], df['class'], average='weighted')
    print(f"Jaccard相似度: {jaccard:.3f}")

    # 混淆矩阵
    print("\n=== 混淆矩阵 ===")
    labels = ['B', 'C', 'D']
    cm = confusion_matrix(df['class_m'], df['class'], labels=labels)
    print(cm)

    # 详细分类报告
    print("\n=== 详细分类报告 ===")
    print(classification_report(df['class_m'], df['class']))

    # 绘制混淆矩阵热力图
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, annot_kws={'size': 24})
    ax = plt.gca()
    ax.collections[0].colorbar.ax.tick_params(labelsize=20)
    plt.title('Confusion Matrix', fontsize=28)
    plt.xlabel('Algorithm Classification', fontsize=24)
    plt.ylabel('Manual Classification', fontsize=24)
    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)
    plt.tight_layout()
    plt.savefig('confusion.svg', format='svg', dpi=1200)
    plt.show()

    # 各类别的分布对比
    plt.figure(figsize=(10, 6))
    df_counts = pd.DataFrame({
        'Algorithm': df['class'].value_counts(),
        'Manual': df['class_m'].value_counts()
    }).fillna(0)
    df_counts.plot(kind='bar')
    plt.title('Category Distribution Comparison')
    plt.xlabel('Category')
    plt.ylabel('Number of Samples')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.show()


def main():
    # 读取数据
    df = pd.read_excel('exp_results-2.xlsx')
    df_filtered = df.drop(df.index[[10, 12, 25, 30]])

    # 进行分类分析
    classification_analysis(df_filtered)


if __name__ == "__main__":
    main()