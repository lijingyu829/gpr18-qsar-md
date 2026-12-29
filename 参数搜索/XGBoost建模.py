import numpy as np
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# ==================== 数据加载与预处理 ====================
filename = 'catboost-描述符.txt'

# 根据论文确定的训练集和测试集索引
train_indices = [13, 8, 49, 6, 47, 4, 36, 33, 19, 48, 15, 9, 16, 26, 44, 25,
                 11, 0, 45, 27, 34, 5, 29, 37, 1, 21, 2, 39, 35, 23, 41, 10,
                 22, 18, 50, 20, 7, 42, 14, 28, 38]

test_indices = [43, 40, 46, 12, 24, 31, 17, 32, 3, 30]

def load_data():
    X_tra, X_te, y_tra, y_te = [], [], [], []
    tra_idx_list = []  # 记录训练集原始索引
    te_idx_list = []  # 记录测试集原始索引

    with open(filename, 'r') as f:
        for idx, line in enumerate(f):  # 从0开始计数
            data = list(map(float, line.strip().split()))
            if idx in test_indices:
                X_te.append(data[:-1])
                y_te.append(data[-1])
                te_idx_list.append(idx)
            elif idx in train_indices:
                X_tra.append(data[:-1])
                y_tra.append(data[-1])
                tra_idx_list.append(idx)

    return (np.array(X_tra), np.array(y_tra),
            np.array(X_te), np.array(y_te),
            tra_idx_list, te_idx_list)

# 加载数据
X_train, y_train, X_test, y_test, train_idx_list, test_idx_list = load_data()

# ==================== 最佳参数设置 ====================
params = {
    'n_estimators': 2448,
    'learning_rate': 0.31710134462719775,
    'max_depth': 15,
    'min_child_weight': 2,
    'subsample': 1.0,
    'colsample_bytree': 1.0,
    'gamma': 1.4487944405526052,
    'random_state': 42,
    'objective': 'reg:squarederror'
}

# ==================== 模型训练 ====================
model = xgb.XGBRegressor(**params)
model.fit(X_train, y_train)

# ==================== 模型评估函数 ====================
def concordance_correlation_coefficient(y_true, y_pred):
    cor = np.corrcoef(y_true, y_pred)[0, 1]
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    sd_true = np.std(y_true)
    sd_pred = np.std(y_pred)
    numerator = 2 * cor * sd_true * sd_pred
    denominator = var_true + var_pred + (mean_true - mean_pred) ** 2
    return numerator / denominator

def evaluate_model(model, X, y, set_name):
    pred = model.predict(X)
    r2 = r2_score(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))
    mae = mean_absolute_error(y, pred)
    ccc = concordance_correlation_coefficient(y, pred)
    print(f"{set_name}评估结果:")
    print(f"R²: {r2:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"CCC: {ccc:.4f}\n")
    return pred

# 获取预测结果
train_pred = evaluate_model(model, X_train, y_train, "训练集")
test_pred = evaluate_model(model, X_test, y_test, "测试集")

# ==================== 详细预测结果输出 ====================
print("\n训练集样本预测详情:")
for idx, true, pred in zip(train_idx_list, y_train, train_pred):
    print(f"样本{idx:2d} | 真实值: {true:7.4f} | 预测值: {pred:7.4f}")

print("\n测试集样本预测详情:")
for idx, true, pred in zip(test_idx_list, y_test, test_pred):
    print(f"样本{idx:2d} | 真实值: {true:7.4f} | 预测值: {pred:7.4f}")

# ==================== 结果可视化 ====================
plt.figure(figsize=(10, 6))
plt.scatter(y_train, train_pred, c='blue', alpha=0.6, label='Training set')
plt.scatter(y_test, test_pred, c='red', alpha=0.6, marker='^', label='Testing set')
plt.plot([-2, 3], [-2, 3], 'k--', lw=2)
plt.xlabel('Experimental Values', fontsize=12)
plt.ylabel('Predicted Values', fontsize=12)
plt.title('XGBoost Model Performance', fontsize=14)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.axis([-2, 3, -2, 3])
plt.show()

# ==================== 特征重要性可视化 ====================
plt.figure(figsize=(12, 8))
xgb.plot_importance(model, max_num_features=15, height=0.8)
plt.title('Feature Importance', fontsize=14)
plt.xlabel('F Score', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.tight_layout()
plt.show()

# ==================== 参数输出 ====================
print("\n=== 模型最优参数 ===")
for key, value in params.items():
    print(f"{key}: {value}")

print("\n训练集样本索引:", train_indices)
print("测试集样本索引:", test_indices)

# 保存模型（可选）
model.save_model('xgboost_model.json')