import numpy as np
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
filename = 'catboost-描述符.txt'
test_idx = [3, 37, 31, 13, 35, 22, 7, 20, 27, 38]

def load_data():
    X_tra, X_te, y_tra, y_te = [], [], [], []
    with open(filename, 'r') as f:
        for idx, line in enumerate(f, 1):
            data = list(map(float, line.strip().split()))
            if idx in test_idx:
                X_te.append(data[:-1])
                y_te.append(data[-1])
            else:
                X_tra.append(data[:-1])
                y_tra.append(data[-1])

    # scaler = StandardScaler()
    X_train = X_tra
    X_test = X_te
    return X_train, np.array(y_tra), X_test, np.array(y_te)

X_train, y_train, X_test, y_test = load_data()

# ==================== 新RBF核参数设置 ====================
params = {
    "C": 4000.0000,       # 正则化参数
    "epsilon": 0.0010,    # 不敏感区域
    "gamma": 0.1988       # RBF核带宽参数
}

# ==================== 模型训练 ====================
model = SVR(
    C=params['C'],
    epsilon=params['epsilon'],
    kernel='rbf',         # 直接使用内置RBF核
    gamma=params['gamma']
)
model.fit(X_train, y_train)

# ==================== 模型评估 ====================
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

# 训练集评估
train_pred = evaluate_model(model, X_train, y_train, "训练集")

# 测试集评估
test_pred = evaluate_model(model, X_test, y_test, "测试集")
#
# ==================== 数据加载与预处理 ====================
def load_data():
    X_tra, X_te, y_tra, y_te = [], [], [], []
    tra_idx, te_idx = [], []  # 新增索引存储
    with open(filename, 'r') as f:
        for idx, line in enumerate(f, 1):
            data = list(map(float, line.strip().split()))
            if idx in test_idx:
                X_te.append(data[:-1])
                y_te.append(data[-1])
                te_idx.append(idx)  # 记录测试集索引
            else:
                X_tra.append(data[:-1])
                y_tra.append(data[-1])
                tra_idx.append(idx)  # 记录训练集索引
    return X_tra, np.array(y_tra), X_te, np.array(y_te), tra_idx, te_idx  # 返回索引

# 加载数据并获取索引
X_train, y_train, X_test, y_test, tra_idx, te_idx = load_data()

# ... [中间模型训练和评估代码保持不变] ...

# ==================== 结果输出 ====================
# 训练集详细预测结果
print("\n训练集样本预测详情:")
for idx, true, pred in zip(tra_idx, y_train, train_pred):
    print(f"样本{idx}: 真实值={true:.4f}, 预测值={pred:.4f}")

# 测试集详细预测结果
print("\n测试集样本预测详情:")
for idx, true, pred in zip(te_idx, y_test, test_pred):
    print(f"样本{idx}: 真实值={true:.4f}, 预测值={pred:.4f}")

# ... [其余可视化代码保持不变] ...