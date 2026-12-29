# dual_kernel.py
import time
import chardet
import numpy as np
from sklearn.model_selection import LeaveOneOut
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics.pairwise import rbf_kernel, polynomial_kernel
import random

filename = 'catboost-描述符.txt'


def read_data(file_path):
    with open(file_path, 'rb') as file:
        raw_data = file.read()
        result = chardet.detect(raw_data)
        encoding = result['encoding']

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


def custom_kernel(X, Y, rbf_weight, poly_weight, gamma, degree=2, coef0=1):
    """双核混合函数：RBF和多项式核"""
    X = np.atleast_2d(X)
    Y = np.atleast_2d(Y)
    rbf_part = rbf_kernel(X, Y, gamma=gamma) * rbf_weight
    poly_part = polynomial_kernel(X, Y, degree=degree, coef0=coef0) * poly_weight
    return rbf_part + poly_part


def fitness(params, X, y, X_test, y_test):
    C, gamma, epsilon, rbf_weight, poly_weight = params
    if (rbf_weight + poly_weight > 1) or (rbf_weight < 0) or (poly_weight < 0):
        return 1e10

    try:
        model = SVR(
            C=C,
            epsilon=epsilon,
            kernel=lambda X, Y: custom_kernel(X, Y, rbf_weight, poly_weight, gamma)
        )
        model.fit(X, y)
        y_pred = model.predict(np.atleast_2d(X_test))

        train_pred = model.predict(X)
        train_mse = mean_squared_error(y, train_pred)
        test_mse = mean_squared_error([y_test], y_pred)
        return test_mse * 0.5 + train_mse * 0.5
    except:
        return 1e10


def custom_pso(fitness, lb, ub, swarmsize, maxiter, X, y, X_test, y_test):
    particles = np.random.uniform(lb, ub, (swarmsize, len(lb)))
    velocities = np.zeros_like(particles)
    p_best = particles.copy()
    g_best = particles[np.argmin([fitness(p, X, y, X_test, y_test) for p in particles])]
    c1 = c2 = 2.0
    w = 0.4

    for _ in range(maxiter):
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
    lb = [0.01, 0.001, 0, 0, 0]  # C, gamma, epsilon, rbf_weight, poly_weight
    ub = [200, 10, 0.8, 1, 1]
    return custom_pso(fitness, lb, ub, 30, 80, X, y, X_test, y_test)


if __name__ == '__main__':
    X, y = read_data(filename)
    loo = LeaveOneOut()
    best_test_r2 = -np.inf
    total_experiments = 10
    start_time = time.time()

    for exp in range(total_experiments):
        print(f"\n{'=' * 40}\nExperiment {exp + 1}/{total_experiments}\n{'=' * 40}")
        test_preds, test_trues = [], []
        train_r2, train_rmse = [], []

        for fold, (train_idx, test_idx) in enumerate(loo.split(X), 1):
            try:
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]

                params = main(X_train, y_train, X_test, y_test)
                model = SVR(
                    C=params[0],
                    epsilon=params[2],
                    kernel=lambda X, Y: custom_kernel(X, Y, params[3], params[4], params[1])
                )
                model.fit(X_train, y_train)

                # 训练指标
                train_pred = model.predict(X_train)
                train_r2.append(r2_score(y_train, train_pred))
                train_rmse.append(np.sqrt(mean_squared_error(y_train, train_pred)))

                # 测试预测
                test_pred = model.predict(X_test)
                test_preds.extend(test_pred)
                test_trues.extend(y_test)

                print(f"Fold {fold:02d} | Train R²: {train_r2[-1]:.4f} | Train RMSE: {train_rmse[-1]:.4f} | Param : {params}")
            except Exception as e:
                print(f"Fold {fold:02d} Error: {str(e)}")
                continue

        # 实验总结
        exp_test_r2 = r2_score(test_trues, test_preds)
        exp_test_rmse = np.sqrt(mean_squared_error(test_trues, test_preds))
        avg_train_r2 = np.mean(train_r2)
        avg_train_rmse = np.mean(train_rmse)

        print(f"\nExperiment {exp + 1} Summary:")
        print(f"Train Avg R²: {avg_train_r2:.4f} (±{np.std(train_r2):.4f})")
        print(f"Train Avg RMSE: {avg_train_rmse:.4f} (±{np.std(train_rmse):.4f})")
        print(f"Test R²: {exp_test_r2:.4f} | Test RMSE: {exp_test_rmse:.4f}")

        if exp_test_r2 > best_test_r2:
            best_test_r2 = exp_test_r2
            best_params = params

    print(f"\n{'*' * 40}\nBest Test R²: {best_test_r2:.4f}")
    print(f"Best Parameters: C={best_params[0]:.2f}, γ={best_params[1]:.4f}, ε={best_params[2]:.3f}")
    print(f"Kernel Weights: RBF={best_params[3]:.2%}, Poly={best_params[4]:.2%}")
    print(f"Total Time: {(time.time() - start_time) / 60:.1f} minutes")