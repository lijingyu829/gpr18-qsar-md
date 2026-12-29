import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor, Pool

def load_data(file_path):
    """加载并预处理数据"""
    df = pd.read_csv(file_path, header=0)
    original_columns = df.columns.tolist()

    # 列名清洗
    clean_columns = [col.replace('[', '_').replace(']', '_').replace('<', '_').replace('>', '_')
                     for col in original_columns]
    df.columns = clean_columns

    return df, original_columns

def remove_high_correlation(X, threshold=0.8):
    """移除高相关特征（相关系数>threshold）"""
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]

    print(f"\n移除高相关特征 ({len(to_drop)} 个):")
    for col in to_drop:
        correlated_with = corr_matrix[col][corr_matrix[col] > threshold].index.tolist()
        correlated_with.remove(col)
        print(f"- {col} (与 {', '.join(correlated_with)} 相关)")

    return X.drop(columns=to_drop), to_drop

def select_important_features(X, y, model, n_features=5):
    """CatBoost特征选择"""
    model.fit(Pool(X, y), verbose=False)
    importance = model.get_feature_importance(Pool(X, y))
    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': importance
    }).sort_values(by='importance', ascending=False)

    return importance_df.head(n_features)['feature'].tolist(), importance_df

def main():
    file_path = '全体描述符归一化.csv'

    try:
        df, original_columns = load_data(file_path)
        print("数据加载成功！前3行预览：\n", df.head(3))
    except FileNotFoundError:
        print(f"错误：文件 {file_path} 未找到！")
        return

    # 目标列处理
    target_clean = df.columns[-1]
    target_original = original_columns[-1]
    print(f"\n目标列识别: {target_original} ({target_clean})")

    if input("确认目标列正确吗？(y/n): ").lower() != 'y':
        print("请手动修改目标列！")
        return

    # 分割特征和目标
    X = df.drop(columns=[target_clean])
    y = df[target_clean]

    # 高相关特征过滤
    X_filtered, removed = remove_high_correlation(X)
    print(f"\n过滤后剩余特征数: {X_filtered.shape[1]}/{X.shape[1]}")

    # 将过滤后的特征保存到新的 CSV 文件中
    filtered_data = pd.concat([X_filtered, y], axis=1)
    filtered_data.to_csv('filtered_data.csv', index=False)
    print("过滤后的数据已保存到 'filtered_data.csv'。")

    # 创建CatBoost模型
    model = CatBoostRegressor(iterations=500, learning_rate=0.05, depth=6, random_seed=42, verbose=0)

    # 特征选择
    selected, importance_df = select_important_features(X_filtered, y, model)

    # 结果映射
    clean_to_original = dict(zip(X_filtered.columns, original_columns[:-1]))
    selected_original = [clean_to_original[feat] for feat in selected]

    # 打印结果
    print("\nTop 5重要特征（已过滤高相关特征）:")
    for i, feat in enumerate(selected_original, 1):
        print(f"{i}. {feat}")

    # 手动设置横坐标标签
    custom_labels = ['HASA-2QCPC', 'LUMOE', 'MERIN', 'MNRIO', 'MERIO', 'HDSA-1QCPC']

    # 可视化
    plt.figure(figsize=(10, 6))
    bars = plt.bar(custom_labels[:6], importance_df['importance'][:6], color='skyblue')
    plt.title('Descriptors Selected by CatBoost')
    plt.xlabel('Descriptors')
    plt.ylabel('Importance Score')

    # 在每个条形上显示具体数值
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 0.005, f'{height:.4f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.show()

    # 打印前5个重要特征的相关矩阵
    top_features = importance_df['feature'][:6].tolist()
    print("\n=== 前5个重要特征的相关矩阵 ===")
    top_features_corr_matrix = X_filtered[top_features].corr()
    print(top_features_corr_matrix)

    # 保存相关矩阵到文本文件
    with open('top_features_correlation_matrix.txt', 'w') as f:
        f.write(top_features_corr_matrix.to_string())
    print("前5个重要特征的相关矩阵已保存到 'top_features_correlation_matrix.txt'。")

if __name__ == "__main__":
    main()