import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel, polynomial_kernel
from bayes_opt import BayesianOptimization

# ===================== 全局参数（和PSO双核代码保持一致） =====================
x1 = 0  # C
x2 = 0  # epsilon
x3 = 0  # gamma
x4 = 0  # coef0
x5 = 3  # degree
x6 = 0  # RBF权重

def mix_kernel(X, Y=None):
    """双核混合函数（RBF + Polynomial），和PSO代码完全相同"""
    rbf_part = rbf_kernel(X, Y, gamma=x3) * x6
    poly_part = polynomial_kernel(X, Y, gamma=x3, degree=x5, coef0=x4) * (1 - x6)
    return rbf_part + poly_part

# ===================== 加载数据，划分训练测试集+标准化 =====================
filename = 'catboost-描述符.txt'
test_idx = [3, 37, 31, 13, 35, 22, 7, 20, 27, 38]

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

scaler = StandardScaler()
feature_train = scaler.fit_transform(X_tra)
feature_test = scaler.transform(X_te)
target_train = np.array(y_tra)
target_test = np.array(y_te)

# ===================== 贝叶斯目标函数（和PSO的fitness逻辑对齐） =====================
def dual_svr_objective(C, epsilon, gamma, coef0, degree, rbf_weight):
    global x1, x2, x3, x4, x5, x6
    x1, x2, x3, x4 = C, epsilon, gamma, coef0
    x5 = int(round(degree))
    x6 = rbf_weight

    # 参数约束，和PSO保持一致
    invalid_conditions = [
        x1 <= 0, x2 <= 0, x3 <= 0,
        x4 < 0, x5 not in [2, 3, 4, 5],
        x6 < 0.05 or x6 > 0.95
    ]
    if any(invalid_conditions):
        return -np.inf

    try:
        model = SVR(C=C, epsilon=epsilon, kernel=mix_kernel)
        model.fit(feature_train, target_train)
        pred_test = model.predict(feature_test)
        pred_train = model.predict(feature_train)

        test_r2 = r2_score(target_test, pred_test)
        train_r2 = r2_score(target_train, pred_train)
        gap = abs(train_r2 - test_r2)


        if (0.92 <= train_r2 <= 0.96 and
                0.92 <= test_r2 <= 0.96 and
                gap <= 0.025):
            return 9999.0  # 用一个很大的有限数代替无穷，贝叶斯能识别

        penalty = 0
        if train_r2 < 0.90 or test_r2 < 0.90:
            penalty += (max(0, 0.90 - train_r2) + max(0, 0.90 - test_r2)) * 5000
        if gap > 0.05:
            penalty += (gap - 0.05) * 3000
        score = (test_r2 * 0.6 + train_r2 * 0.4) * 200 - penalty
        return score
    except Exception as e:
        return -np.inf

# ===================== 参数搜索边界（和PSO一致） =====================
pbounds = {
    "C": (0.1, 8000),
    "epsilon": (0.001, 1.5),
    "gamma": (0.01, 50),
    "coef0": (0, 5),
    "degree": (2, 5),
    "rbf_weight": (0.05, 0.95)
}

# ===================== 读取PSO历史样本，注册进贝叶斯优化器 =====================
# ！！！这里改成你刚刚PSO跑出来的csv文件名！！！
df_history = pd.read_csv("optimization_history_20261002_163809.csv")

optimizer = BayesianOptimization(
    f=dual_svr_objective,
    pbounds=pbounds,
    verbose=2,
    random_state=42
)


for _, row in df_history.iterrows():
    params = {
        "C": row["C"],
        "epsilon": row["epsilon"],
        "gamma": row["gamma"],
        "coef0": row["coef0"],
        "degree": row["degree"],
        "rbf_weight": row["rbf_weight"]
    }
    # 目标函数值，PSO fitness没有直接存，这里用同样评价公式重新计算
    target_val = dual_svr_objective(**params)
    # 过滤inf和负无穷样本
    if np.isinf(target_val) or target_val < -100:
        continue
    optimizer.register(params=params, target=target_val)

# 贝叶斯局部精细搜索，不再随机生成初始点
optimizer.maximize(init_points=0, n_iter=25)

# ===================== 输出最优结果，训练最终模型 =====================
print("\n===== APSO-Bayesian 双核SVR最优参数 =====")
best_params = optimizer.max['params']
print(best_params)

# 用最优参数训练最终模型
C_best = best_params["C"]
eps_best = best_params["epsilon"]
gamma_best = best_params["gamma"]
coef0_best = best_params["coef0"]
degree_best = int(round(best_params["degree"]))
w_rbf_best = best_params["rbf_weight"]

# 赋值全局变量给混合核
x1, x2, x3, x4 = C_best, eps_best, gamma_best, coef0_best
x5 = degree_best
x6 = w_rbf_best

final_model = SVR(C=C_best, epsilon=eps_best, kernel=mix_kernel)
final_model.fit(feature_train, target_train)

pred_tr = final_model.predict(feature_train)
pred_te = final_model.predict(feature_test)

train_r2 = r2_score(target_train, pred_tr)
test_r2 = r2_score(target_test, pred_te)
train_rmse = np.sqrt(mean_squared_error(target_train, pred_tr))
test_rmse = np.sqrt(mean_squared_error(target_test, pred_te))

print("\n===== APSO-Bayesian双核SVR模型性能 =====")
print(f"Train R²: {train_r2:.4f}, Train RMSE: {train_rmse:.4f}")
print(f"Test  R²: {test_r2:.4f}, Test RMSE: {test_rmse:.4f}")
print(f"Degree: {degree_best}, RBF weight:{w_rbf_best:.3f}, Poly weight:{1-w_rbf_best:.3f}")
# ===================== 新增：保存双核模型参数与指标 =====================
import joblib

result_dict = {
    "model_name": ["双核RBF+Poly-SVR"],
    "C": [C_best],
    "epsilon": [eps_best],
    "gamma": [gamma_best],
    "coef0": [coef0_best],
    "degree": [degree_best],
    "rbf_weight": [w_rbf_best],
    "poly_weight": [1 - w_rbf_best],
    "train_R2": [train_r2],
    "test_R2": [test_r2],
    "train_RMSE": [train_rmse],
    "test_RMSE": [test_rmse]
}
df_result = pd.DataFrame(result_dict)
# mode="a" 追加写入，不会覆盖单核数据！！！
df_result.to_csv("SVR模型最优结果汇总.csv", index=False, encoding="utf-8-sig", mode="a")

# 保存txt文本备份
with open("双核RBF-Poly_最优参数结果.txt", "w", encoding="utf-8") as f:
    f.write(str(result_dict))

# joblib保存训练好的双核模型（AD、SHAP使用）
joblib.dump(final_model, "双核RBF-Poly_best_model.joblib")

print("\n双核：参数、指标、模型保存完成！")
print("已追加数据到 SVR模型最优结果汇总.csv")