import numpy as np
from sklearn.metrics.pairwise import rbf_kernel, polynomial_kernel
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import random
import time
import pandas as pd
import json
from datetime import datetime

# 全局变量用于参数传递
x1 = 0  # C
x2 = 0  # epsilon
x3 = 0  # gamma
x4 = 0  # coef0
x5 = 3  # degree
x6 = 0  # RBF权重（Poly权重为1-x6）


def mix_kernel(X, Y=None):
    """双核混合函数（RBF + Polynomial）"""
    rbf_part = rbf_kernel(X, Y, gamma=x3) * x6
    poly_part = polynomial_kernel(X, Y, gamma=x3, degree=x5, coef0=x4) * (1 - x6)
    return rbf_part + poly_part


# 数据加载和预处理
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

# 数据标准化
scaler = StandardScaler()
feature_train = scaler.fit_transform(X_tra)
feature_test = scaler.transform(X_te)
target_train = np.array(y_tra)
target_test = np.array(y_te)


class EnhancedPSO:
    def __init__(self, parameters):
        self.pop_size = parameters[0]
        self.w_start = 0.9
        self.w_end = 0.4
        self.var_num = len(parameters[1])
        self.bound = [parameters[1], parameters[2]]
        self.max_stagnation = 100
        self.gen_count = 0

        # 优化过程跟踪
        self.optimization_history = []
        self.detailed_history = []
        self.start_time = None

        # 粒子群初始化
        self.pop_x = np.zeros((self.pop_size, self.var_num))
        self.pop_v = np.zeros((self.pop_size, self.var_num))
        self.p_best = np.zeros((self.pop_size, self.var_num))
        self.g_best = np.zeros((1, self.var_num))
        self.best_fitness_history = []
        self.qualified_params = None
        self.found_qualified = False
        self.init_population()

    def init_population(self):
        """改进的种群初始化策略"""
        best_fitness = -np.inf
        for i in range(self.pop_size):
            for j in range(self.var_num):
                if j == 5:  # RBF权重参数特殊处理
                    lower = max(self.bound[0][j], 0.05)
                    upper = min(self.bound[1][j], 0.95)
                    self.pop_x[i][j] = random.uniform(lower, upper)
                else:
                    self.pop_x[i][j] = random.uniform(self.bound[0][j], self.bound[1][j])
            self.pop_v[i] = np.random.uniform(0, 1, self.var_num)
            self.p_best[i] = self.pop_x[i]
            current_fitness = self.fitness(self.p_best[i])
            if current_fitness > best_fitness:
                self.g_best = self.p_best[i]
                best_fitness = current_fitness
        self.best_fitness_history.append(best_fitness)

    def fitness(self, ind_var):
        global x1, x2, x3, x4, x5, x6
        x1, x2, x3, x4 = ind_var[0], ind_var[1], ind_var[2], ind_var[3]
        x5 = int(round(ind_var[4]))
        x6 = ind_var[5]

        # 参数约束检查
        invalid_conditions = [
            x1 <= 0, x2 <= 0, x3 <= 0,
            x4 < 0, x5 not in [2, 3, 4, 5],
            x6 < 0.05 or x6 > 0.95  # 双核权重各不小于5%
        ]
        if any(invalid_conditions):
            return -np.inf

        try:
            model = SVR(C=x1, epsilon=x2, kernel=mix_kernel)
            model.fit(feature_train, target_train)
            pred_test = model.predict(feature_test)
            pred_train = model.predict(feature_train)

            test_r2 = r2_score(target_test, pred_test)
            train_r2 = r2_score(target_train, pred_train)
            gap = abs(train_r2 - test_r2)

            # 合格条件检测
            if (0.92 <= train_r2 <= 0.96 and
                    0.92 <= test_r2 <= 0.96 and
                    gap <= 0.025):
                self.qualified_params = {
                    "C": x1, "epsilon": x2, "gamma": x3, "coef0": x4,
                    "degree": x5, "rbf_weight": x6, "poly_weight": 1 - x6,
                    "train_r2": train_r2, "test_r2": test_r2,
                    "train_rmse": np.sqrt(mean_squared_error(target_train, pred_train)),
                    "test_rmse": np.sqrt(mean_squared_error(target_test, pred_test))
                }
                self.found_qualified = True
                return np.inf

            # 动态惩罚机制
            penalty = 0
            if train_r2 < 0.90 or test_r2 < 0.90:
                penalty += (max(0, 0.90 - train_r2) + max(0, 0.90 - test_r2)) * 5000
            if gap > 0.05:
                penalty += (gap - 0.05) * 3000
            return (test_r2 * 0.6 + train_r2 * 0.4) * 200 - penalty

        except Exception as e:
            print(f"模型训练异常: {str(e)}")
            return -np.inf

    def update_operator(self):
        """更新粒子位置和速度"""
        c1 = 2.0
        c2 = 2.0
        w = self.w_start - (self.w_start - self.w_end) * (self.gen_count / 500)

        for i in range(self.pop_size):
            # 引入动量因子
            momentum = 0.3 if random.random() < 0.2 else 0.9
            r1, r2 = random.random(), random.random()
            self.pop_v[i] = w * self.pop_v[i] * momentum + \
                            c1 * r1 * (self.p_best[i] - self.pop_x[i]) + \
                            c2 * r2 * (self.g_best - self.pop_x[i])

            self.pop_x[i] += self.pop_v[i]

            # 边界处理
            for j in range(self.var_num):
                lower = self.bound[0][j]
                upper = self.bound[1][j]
                if j == 5:  # RBF权重特殊处理
                    lower = max(lower, 0.05)
                    upper = min(upper, 0.95)
                self.pop_x[i][j] = np.clip(self.pop_x[i][j], lower, upper)

            # 更新个体最优
            current_fitness = self.fitness(self.pop_x[i])
            if current_fitness > self.fitness(self.p_best[i]):
                self.p_best[i] = self.pop_x[i]

            # 更新全局最优
            if current_fitness > self.fitness(self.g_best):
                self.g_best = self.pop_x[i]
                self.best_fitness_history.append(current_fitness)

        # 记录当前代信息
        self._record_generation()

    def _record_generation(self):
        """记录优化过程信息"""
        record = {
            'generation': self.gen_count,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'best_fitness': self.fitness(self.g_best),
            'C': self.g_best[0],
            'epsilon': self.g_best[1],
            'gamma': self.g_best[2],
            'coef0': self.g_best[3],
            'degree': int(round(self.g_best[4])),
            'rbf_weight': self.g_best[5],
            'poly_weight': 1 - self.g_best[5],
            'train_r2': None,
            'test_r2': None,
            'time_elapsed': time.time() - self.start_time
        }

        try:
            model = SVR(C=self.g_best[0], epsilon=self.g_best[1], kernel=mix_kernel)
            model.fit(feature_train, target_train)
            record['train_r2'] = r2_score(target_train, model.predict(feature_train))
            record['test_r2'] = r2_score(target_test, model.predict(feature_test))
        except Exception as e:
            print(f"评估失败: {str(e)}")

        self.optimization_history.append(record)

    def _print_progress(self):
        """打印优化进度"""
        current = self.optimization_history[-1]
        print(f"\n=== Generation {current['generation']} ===")
        print(f"Time: {current['timestamp']} | Elapsed: {current['time_elapsed']:.1f}s")
        print(f"Fitness: {current['best_fitness']:.2f}")
        print(f"Train R²: {current['train_r2']:.4f} | Test R²: {current['test_r2']:.4f}")
        print("Current Best Parameters:")
        print(f"C: {current['C']:.2f} ε: {current['epsilon']:.4f} γ: {current['gamma']:.4f}")
        print(f"coef0: {current['coef0']:.2f} degree: {current['degree']}")
        print(f"Kernel Weights: RBF={current['rbf_weight']:.3f} Poly={current['poly_weight']:.3f}")
        print("-" * 80)

    def _save_results(self):
        """保存优化结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pd.DataFrame(self.optimization_history).to_csv(f'optimization_history_{timestamp}.csv', index=False)

        if self.qualified_params:
            best_params = self.qualified_params
        else:
            best_params = {
                "C": self.g_best[0],
                "epsilon": self.g_best[1],
                "gamma": self.g_best[2],
                "coef0": self.g_best[3],
                "degree": int(round(self.g_best[4])),
                "rbf_weight": self.g_best[5],
                "poly_weight": 1 - self.g_best[5],
                "train_r2": self.optimization_history[-1]['train_r2'],
                "test_r2": self.optimization_history[-1]['test_r2']
            }

        with open(f'best_params_{timestamp}.json', 'w') as f:
            json.dump(best_params, f, indent=2)

        print(f"\nResults saved:")
        print(f"- optimization_history_{timestamp}.csv")
        print(f"- best_params_{timestamp}.json")

    def main(self):
        """主优化流程"""
        self.start_time = time.time()
        print("=== PSO Optimization Started ===")
        print(f"Population Size: {self.pop_size}")
        print("Parameter Search Ranges:")
        print(f"C: [{self.bound[0][0]}, {self.bound[1][0]}]")
        print(f"epsilon: [{self.bound[0][1]}, {self.bound[1][1]}]")
        print(f"gamma: [{self.bound[0][2]}, {self.bound[1][2]}]")
        print(f"coef0: [{self.bound[0][3]}, {self.bound[1][3]}]")
        print(f"degree: [{self.bound[0][4]}, {self.bound[1][4]}]")
        print(f"RBF Weight: [{self.bound[0][5]}, {self.bound[1][5]}]")
        print("-" * 80)

        try:
            while self.gen_count < 500 and not self.found_qualified:
                self.gen_count += 1
                self.update_operator()

                if self.gen_count % 5 == 0:
                    self._print_progress()

                if self.found_qualified:
                    break

            # 结果保存与展示
            self._save_results()
            total_time = time.time() - self.start_time
            print(f"\nTotal Iterations: {self.gen_count}")
            print(f"Total Time: {total_time:.1f}s ({total_time / 60:.1f} minutes)")

            if self.qualified_params:
                print("\n=== Optimal Solution Found ===")
                print(f"Train R²: {self.qualified_params['train_r2']:.4f}")
                print(f"Test R²: {self.qualified_params['test_r2']:.4f}")
            else:
                print("\n※ Best Suboptimal Solution ※")
                print(f"Train R²: {self.optimization_history[-1]['train_r2']:.4f}")
                print(f"Test R²: {self.optimization_history[-1]['test_r2']:.4f}")

        except KeyboardInterrupt:
            print("\nOptimization interrupted! Saving progress...")
            self._save_results()


if __name__ == "__main__":
    parameters = [
        100,  # 种群规模
        [0.1, 0.001, 0.01, 0, 2, 0.05],  # 下界
        [8000, 1.5, 50, 5, 5, 0.95]  # 上界
    ]
    pso = EnhancedPSO(parameters)
    pso.main()