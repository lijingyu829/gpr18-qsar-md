import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

TARGET_FEATURES = ['LUMO+1 energy', '1X GAMMA polarizability (DIP)']  # 必须包含的特征
MAX_ATTEMPTS = 100  # 最大尝试次数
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



def select_important_features(X, y, n_features=5):
    """XGBoost特征选择"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = XGBRegressor(objective='reg:squarederror', random_state=42)
    model.fit(X_train, y_train)

    importance = model.feature_importances_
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

    # 特征选择
    selected, importance_df = select_important_features(X_filtered, y)

    # 结果映射
    clean_to_original = dict(zip(X_filtered.columns, original_columns[:-1]))
    selected_original = [clean_to_original[feat] for feat in selected]

    # 打印结果
    print("\nTop 5重要特征（已过滤高相关特征）:")
    for i, feat in enumerate(selected_original, 1):
        print(f"{i}. {feat}")

    # 可视化
    plt.figure(figsize=(10, 4))
    plt.barh(importance_df['feature'][:5], importance_df['importance'][:5], color='teal')
    plt.title('Top 5 Features (After Correlation Filtering)')
    plt.xlabel('Importance Score')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

    # 打印前5个重要特征的相关矩阵
    top_features = importance_df['feature'][:5].tolist()
    print("\n=== 前5个重要特征的相关矩阵 ===")
    top_features_corr_matrix = X_filtered[top_features].corr()
    print(top_features_corr_matrix)

    # 保存相关矩阵到文本文件
    with open('top_features_correlation_matrix.txt', 'w') as f:
        f.write(top_features_corr_matrix.to_string())
    print("前5个重要特征的相关矩阵已保存到 'top_features_correlation_matrix.txt'。")


if __name__ == "__main__":
    main()