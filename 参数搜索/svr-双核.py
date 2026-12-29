import numpy as np
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel, polynomial_kernel
import matplotlib.pyplot as plt

# ==================== 数据加载与预处理 ====================
filename = 'catboost-描述符.txt'
test_idx = [3, 37, 31, 13, 35, 22, 7, 20, 27, 38]

def load_data():
    X_tra, X_te, y_tra, y_te = [], [], [], []
    tra_indices = []  # 记录训练集样本的原始行号
    te_indices = []   # 记录测试集样本的原始行号
    with open(filename, 'r') as f:
        for idx, line in enumerate(f, 1):
            data = list(map(float, line.strip().split()))
            if idx in test_idx:
                X_te.append(data[:-1])
                y_te.append(data[-1])
                te_indices.append(idx)
            else:
                X_tra.append(data[:-1])
                y_tra.append(data[-1])
                tra_indices.append(idx)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_tra)
    X_test = scaler.transform(X_te)
    return X_train, np.array(y_tra), X_test, np.array(y_te), tra_indices, te_indices

X_train, y_train, X_test, y_test, tra_indices, te_indices = load_data()

# ==================== 最优参数设置 ====================
params = {
    'C': 1986.93499829798,
    'epsilon': 0.19833899951776204,
    'gamma': 1.5738344923061023,
    'coef0': 4.989188327171829,
    'degree': 3,
    'rbf_weight': 0.95,
    'poly_weight': 0.05
}

# ==================== 双核函数定义 ====================
def mix_kernel(X, Y=None):
    """双核混合：RBF核 + 多项式核"""
    rbf_part = rbf_kernel(X, Y, gamma=params['gamma']) * params['rbf_weight']
    poly_part = polynomial_kernel(
        X, Y,
        gamma=params['gamma'],
        degree=params['degree'],
        coef0=params['coef0']
    ) * params['poly_weight']
    return rbf_part + poly_part

# ==================== 模型训练 ====================
model = SVR(
    C=params['C'],
    epsilon=params['epsilon'],
    kernel=mix_kernel
)
model.fit(X_train, y_train)

# ==================== 模型评估 ====================
def concordance_correlation_coefficient(y_true, y_pred):
    cor = np.corrcoef(y_true, y_pred)[0, 1]
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    sd_true = np.std(y_true)
    sd_pred = np.std(y_pred)
    numerator = 2 * cor * sd_true * sd_pred
    denominator = var_true + var_pred + (mean_true - mean_pred)**2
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

train_pred = evaluate_model(model, X_train, y_train, "训练集")
test_pred = evaluate_model(model, X_test, y_test, "测试集")

# ==================== 输出每个样本的预测结果 ====================
print("\n训练集样本详细预测结果:")
for idx, true, pred in zip(tra_indices, y_train, train_pred):
    print(f"样本下标: {idx:2d}, 真实值: {true:7.4f}, 预测值: {pred:7.4f}")

print("\n测试集样本详细预测结果:")
for idx, true, pred in zip(te_indices, y_test, test_pred):
    print(f"样本下标: {idx:2d}, 真实值: {true:7.4f}, 预测值: {pred:7.4f}")

# ==================== 结果可视化 ====================
plt.figure(figsize=(8, 6))
plt.scatter(y_train, train_pred, c='blue', label='Training set')
plt.scatter(y_test, test_pred, c='red', marker='^', label='Testing set')
plt.plot([-2, 3], [-2, 3], 'k--')  # 对角线
plt.xlabel('Experimental Values', fontsize=12)
plt.ylabel('Predicted Values', fontsize=12)
plt.title('SVR with RBF+Polynomial Dual Kernel', fontsize=14)
plt.legend()
plt.axis([-2, 3, -2, 3])
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

# ==================== 参数输出 ====================
print("\n=== 最优参数 ===")
for key, value in params.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")