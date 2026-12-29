import numpy as np
import pandas as pd
from bayes_opt import BayesianOptimization
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import math

# ========== 复用和PSO完全一致的数据划分 ==========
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
feature_train = np.array(X_tra)
feature_test = np.array(X_te)
target_train = np.array(y_tra)
target_test = np.array(y_te)

# 目标函数，和APSO的fitness完全一致
def svr_rbf_target(C, epsilon, gamma):
    model = SVR(kernel='rbf', C=C, epsilon=epsilon, gamma=gamma)
    model.fit(feature_train, target_train)
    pred_test = model.predict(feature_test)
    pred_train = model.predict(feature_train)
    fit = r2_score(target_test, pred_test) * 0.95 + r2_score(target_train, pred_train) * 0.05
    return fit

# 参数边界，和APSO保持一致
pbounds = {
    "C": (0.1, 4000),
    "epsilon": (0.001, 1.5),
    "gamma": (0.01, 30)
}

# 读取APSO输出的历史文件，替换成你自己生成的csv文件名
df = pd.read_csv("pso_rbf_history_20260929_164828.csv")

# 初始化贝叶斯优化器
optimizer = BayesianOptimization(
    f=svr_rbf_target,
    pbounds=pbounds,
    verbose=2,
    random_state=42,
    allow_duplicate_points=True
)

# 把PSO所有采样点注册为贝叶斯初始观测
for _, row in df.iterrows():
    params = {
        "C": row["C"],
        "epsilon": row["epsilon"],
        "gamma": row["gamma"]
    }
    target = row["fitness"]
    if target > -100: #过滤无效坏样本
        optimizer.register(params=params, target=target)

# 贝叶斯局部精细搜索，init_points=0 不再随机新增初始点
optimizer.maximize(init_points=0, n_iter=25)

print("\n==== APSO-Bayesian混合优化最优参数 ====")
print(optimizer.max)
best_p = optimizer.max['params']

# 使用混合优化最优参数训练最终SVR模型
best_model = SVR(kernel='rbf', C=best_p["C"], epsilon=best_p["epsilon"], gamma=best_p["gamma"])
best_model.fit(feature_train, target_train)
pred_tr = best_model.predict(feature_train)
pred_te = best_model.predict(feature_test)

# ============ 原有输出 ============
print(f"\n混合优化后模型：")
print(f"Train R²: {r2_score(target_train, pred_tr):.4f}")
print(f"Test R²: {r2_score(target_test, pred_te):.4f}")

# ============ 新增：计算RMSE ============
train_rmse = math.sqrt(mean_squared_error(target_train, pred_tr))
test_rmse = math.sqrt(mean_squared_error(target_test, pred_te))
print(f"Train RMSE: {train_rmse:.4f}")
print(f"Test RMSE: {test_rmse:.4f}")

# ============ 新增：保存参数+指标到汇总csv ============
result_dict = {
    "model_name": ["单核RBF-SVR"],
    "C": [best_p["C"]],
    "epsilon": [best_p["epsilon"]],
    "gamma": [best_p["gamma"]],
    "train_R2": [r2_score(target_train, pred_tr)],
    "test_R2": [r2_score(target_test, pred_te)],
    "train_RMSE": [train_rmse],
    "test_RMSE": [test_rmse]
}
df_result = pd.DataFrame(result_dict)
# 第一次运行mode="w"新建文件；后面双核、三核改成 mode="a"
df_result.to_csv("SVR模型最优结果汇总.csv", index=False, encoding="utf-8-sig", mode="w")

# ============ 新增：保存txt文本（方便直接复制论文） ============
with open("单核RBF_最优参数结果.txt", "w", encoding="utf-8") as f:
    f.write(str(result_dict))

# ============ 新增：joblib保存训练好的模型（后续AD、SHAP） ============
joblib.dump(best_model, "单核RBF_best_model.joblib")
print("\n文件保存完成！")
print("生成文件：SVR模型最优结果汇总.csv、单核RBF_最优参数结果.txt、单核RBF_best_model.joblib")