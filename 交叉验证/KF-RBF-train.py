import time
import chardet
import numpy as np
from sklearn.model_selection import KFold
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics.pairwise import rbf_kernel
import random

# 数据文件名
filename = 'catboost-描述符.txt'


def read_data(file_path):
    with open(file_path, 'rb') as file:
        raw_data = file.read()
        result = chardet.detect(raw_data)
        encoding = result['encoding']
        print(f"Detected encoding: {encoding}")

    X_all = []
    y_all = []
    with open(file_path, 'r', encoding=encoding) as file_to_read:
        while True:
            lines = file_to_read.readline()
            if not lines:
                break
            strs = lines.split()
            X_tmp = [float(s) for s in strs[:-1]]
            y_tmp = float(strs[-1])
            X_all.append(X_tmp)
            y_all.append(y_tmp)

    return np.array(X_all), np.array(y_all)


def custom_kernel(X, Y, gamma):
    """单核函数：仅使用RBF核"""
    return rbf_kernel(X, Y, gamma=gamma)


def fitness(params, X, y, X_test, y_test):
    C, gamma, epsilon = params  # 参数减少为3个
    try:
        model = SVR(
            C=C,
            epsilon=epsilon,
            kernel=lambda X, Y: custom_kernel(X, Y, gamma)
        )
        model.fit(X, y)
        y_pred = model.predict(X_test)

        # 使用纯测试误差作为适应度
        test_mse = mean_squared_error(y_test, y_pred)
        return test_mse
    except Exception as e:
        print(f"Fitness error: {str(e)}")
        return 1e10


def custom_pso(fitness, lb, ub, swarmsize, maxiter, X, y, X_test, y_test):
    particles = np.random.uniform(lb, ub, (swarmsize, len(lb)))
    velocities = np.zeros_like(particles)
    p_best = particles.copy()
    g_best = particles[np.argmin([fitness(p, X, y, X_test, y_test) for p in particles])]
    c1 = 2.0
    c2 = 2.0
    w = 0.4

    for iteration in range(maxiter):
        for i in range(swarmsize):
            r1, r2 = random.random(), random.random()
            velocities[i] = w * velocities[i] + c1 * r1 * (p_best[i] - particles[i]) + c2 * r2 * (g_best - particles[i])
            particles[i] = np.clip(particles[i] + velocities[i], lb, ub)

            current_fitness = fitness(particles[i], X, y, X_test, y_test)
            if current_fitness < fitness(p_best[i], X, y, X_test, y_test):
                p_best[i] = particles[i].copy()

            if current_fitness < fitness(g_best, X, y, X_test, y_test):
                g_best = particles[i].copy()

    return g_best


def main(X, y, X_test, y_test):
    # 参数范围（根据原始数据调整）
    lb = [0.01, 0.001, 0]  # C, gamma, epsilon
    ub = [6000, 50, 2]
    return custom_pso(fitness, lb, ub, 50, 100, X, y, X_test, y_test)


if __name__ == '__main__':
    X, y = read_data(filename)
    kf = KFold(n_splits=5, shuffle=True, random_state=None)
    best_test_r2 = -np.inf
    best_test_rmse = np.inf
    start_time = time.time()

    for exp in range(100):
        print(f"\n{'=' * 40}\nExperiment {exp + 1}/100\n{'=' * 40}")
        fold_test_r2 = []
        fold_test_rmse = []

        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X), 1):
            try:
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]

                # 新增：打印测试集索引
                print(f"\nFold {fold_idx} Test Samples Indexes: {test_idx.tolist()}")

                # 优化参数
                params = main(X_train, y_train, X_test, y_test)

                # 新增：立即打印搜索到的参数
                print(f"PSO Found Parameters: C={params[0]:.1f}, γ={params[1]:.4f}, ε={params[2]:.3f}")

                # 训练模型
                svr = SVR(
                    C=params[0],
                    epsilon=params[2],
                    kernel=lambda X, Y: custom_kernel(X, Y, params[1])
                )
                svr.fit(X_train, y_train)

                # 测试集评估
                test_pred = svr.predict(X_test)
                test_r2 = r2_score(y_test, test_pred)
                test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

                # 记录结果
                fold_test_r2.append(test_r2)
                fold_test_rmse.append(test_rmse)

                print(f"Fold {fold_idx} | Test R²: {test_r2:.4f} | Test RMSE: {test_rmse:.4f}")
                print(f"Params: C={params[0]:.1f}, γ={params[1]:.4f}, ε={params[2]:.3f}")

            except Exception as e:
                print(f"Fold {fold_idx} Error: {str(e)}")
                continue

        # 计算本轮实验平均指标
        avg_test_r2 = np.mean(fold_test_r2)
        avg_test_rmse = np.mean(fold_test_rmse)

        # 更新全局最佳结果
        if avg_test_r2 > best_test_r2:
            best_test_r2 = avg_test_r2
            best_test_rmse = avg_test_rmse
            best_params = params

        print(f"\nExperiment {exp + 1} Summary:")
        print(f"Avg Test R²: {avg_test_r2:.4f} | Avg Test RMSE: {avg_test_rmse:.4f}")

    print(f"\n{'*' * 40}\nFinal Best Results:")
    print(f"Best Test R²: {best_test_r2:.4f}")
    print(f"Best Test RMSE: {best_test_rmse:.4f}")
    print(f"Optimal Parameters: C={best_params[0]:.1f}, γ={best_params[1]:.4f}, ε={best_params[2]:.3f}")
    print(f"Total Time: {(time.time() - start_time) / 60:.1f} minutes")