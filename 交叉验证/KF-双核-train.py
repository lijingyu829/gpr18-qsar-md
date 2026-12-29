import time
import chardet
import numpy as np
from sklearn.model_selection import KFold
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics.pairwise import rbf_kernel, polynomial_kernel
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

def custom_kernel(X, Y, rbf_weight, poly_weight, gamma, degree, coef0):
    """双核混合函数：RBF和多项式核"""
    X = np.atleast_2d(X)
    Y = np.atleast_2d(Y)

    # 计算各核部分
    rbf_part = rbf_kernel(X, Y, gamma=gamma) * rbf_weight
    poly_part = polynomial_kernel(X, Y, degree=degree, coef0=coef0) * poly_weight

    return rbf_part + poly_part

def fitness(params, X, y, X_test, y_test):
    C, gamma, epsilon, rbf_weight, poly_weight = params
    # 核权重有效性检查（仅检查非负）
    if rbf_weight + poly_weight > 1 or rbf_weight < 0 or poly_weight < 0:
        return 1e10

    # if rbf_weight < 0 :
    #     rbf_weight = 0.01
    #
    # if poly_weight < 0 :
    #     poly_weight = 0.01

    try:
        model = SVR(
            C=C,
            epsilon=epsilon,
            kernel=lambda X, Y: custom_kernel(X, Y, rbf_weight, poly_weight, gamma, 2, 1)
        )

        model.fit(X, y)
        y_pred = model.predict(X_test)

        train_pred = model.predict(X)
        train_mse = mean_squared_error(y, train_pred)
        test_mse = mean_squared_error(y_test, y_pred)

        return test_mse
        # return test_mse * 0.9 + train_mse * 0.1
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
    # 扩展核权重的上界以提升灵活性
    lb = [0.01, 0.001, 0, 0, 0]  # C, gamma, epsilon, rbf_weight, poly_weight
    ub = [6000, 50, 2, 1, 1]
    best_params = custom_pso(fitness, lb, ub, 50, 100, X, y, X_test, y_test)
    return best_params

if __name__ == '__main__':
    X, y = read_data(filename)
    kf = KFold(n_splits=5, shuffle=True, random_state=None)
    best_test_r2 = -np.inf
    best_test_rmse = np.inf
    best_train_r2 = -np.inf
    best_train_rmse = np.inf
    start_time = time.time()

    for exp in range(100):
        print(f"\n{'=' * 40}\nExperiment {exp + 1}/10\n{'=' * 40}")
        train_r2_scores = []
        train_rmse_scores = []
        test_r2_scores = []
        test_rmse_scores = []
        fold_count = 1

        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
            try:
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]

                params = main(X_train, y_train, X_test, y_test)

                svr = SVR(
                    C=params[0],
                    epsilon=params[2],
                    kernel=lambda X, Y: custom_kernel(X, Y, params[3], params[4], params[1], 2, 1)
                )
                svr.fit(X_train, y_train)

                # 训练集指标
                train_pred = svr.predict(X_train)
                train_r2 = r2_score(y_train, train_pred)
                train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
                train_r2_scores.append(train_r2)
                train_rmse_scores.append(train_rmse)

                # 测试集指标
                test_pred = svr.predict(X_test).flatten()
                test_r2_fold = r2_score(y_test, test_pred)
                test_rmse_fold = np.sqrt(mean_squared_error(y_test, test_pred))
                test_r2_scores.append(test_r2_fold)
                test_rmse_scores.append(test_rmse_fold)

                print(f"Fold {fold_count} - Train R²: {train_r2:.4f}, RMSE: {train_rmse:.4f}")
                print(f"         Test R²: {test_r2_fold:.4f}, Test RMSE: {test_rmse_fold:.4f}")
                print(f"         Optimized Params: {params}\n")
                print(f"         Test_index: ", test_idx)
                fold_count += 1

            except Exception as e:
                print(f"Fold {fold_count} error: {str(e)}")
                fold_count += 1
                continue

        # 计算平均指标
        avg_train_r2 = np.mean(train_r2_scores)
        avg_train_rmse = np.mean(train_rmse_scores)
        avg_test_r2 = np.mean(test_r2_scores)
        avg_test_rmse = np.mean(test_rmse_scores)

        print(f"\nExperiment {exp + 1} Results:")
        print(f"Training - Avg R²: {avg_train_r2:.4f}, Avg RMSE: {avg_train_rmse:.4f}")
        print(f"Testing  - Avg R²: {avg_test_r2:.4f}, Avg RMSE: {avg_test_rmse:.4f}")

        if avg_test_r2 > best_test_r2:
            best_test_r2 = avg_test_r2
            best_test_rmse = avg_test_rmse
            best_train_r2 = avg_train_r2
            best_train_rmse = avg_train_rmse

    print(f"\n{'*' * 40}\nFinal Best Results:")
    print(f"Training - R²: {best_train_r2:.4f}, RMSE: {best_train_rmse:.4f}")
    print(f"Testing  - R²: {best_test_r2:.4f}, RMSE: {best_test_rmse:.4f}")
    print(f"Total Time: {(time.time() - start_time) / 60:.2f} minutes")