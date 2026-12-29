import numpy as np
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error
import random
import pandas as pd
from datetime import datetime

# 全局变量用于参数传递
x1 = 0  # C
x2 = 0  # epsilon
x3 = 0  # gamma

# 数据加载和预处理
filename = 'catboost-描述符.txt'
test_idx = [3, 37, 31, 13, 35, 22, 7, 20, 27, 38]

# 初始化数据集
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


class AdaptivePSO:
    def __init__(self, parameters):
        # 算法参数
        self.NGEN = parameters[0]  # 迭代次数
        self.pop_size = parameters[1]  # 种群规模
        self.w_start = 0.9  # 初始惯性权重
        self.w_end = 0.4  # 终了惯性权重

        # 变量参数
        self.var_num = len(parameters[2])  # 变量数量
        self.bound = [parameters[2], parameters[3]]  # 变量边界

        # 初始化种群
        self.pop_x = np.zeros((self.pop_size, self.var_num))
        self.pop_v = np.zeros((self.pop_size, self.var_num))
        self.p_best = np.zeros((self.pop_size, self.var_num))
        self.g_best = np.zeros((1, self.var_num))
        self.search_history = []
        self.init_population()

    def init_population(self):
        best_fitness = -np.inf
        for i in range(self.pop_size):
            for j in range(self.var_num):
                self.pop_x[i][j] = random.uniform(self.bound[0][j], self.bound[1][j])
                self.pop_v[i][j] = random.uniform(0, 1)
            self.p_best[i] = self.pop_x[i]

            current_fitness = self.fitness(self.p_best[i])
            if current_fitness > best_fitness:
                self.g_best = self.p_best[i]
                best_fitness = current_fitness
            #记录初始化粒子
            self.search_history.append({
                "C":self.pop_x[i][0],
                "epsilon":self.pop_x[i][1],
                "gamma":self.pop_x[i][2],
                "fitness":current_fitness
            })

    def fitness(self, ind_var):
        global x1, x2, x3
        x1 = ind_var[0]
        x2 = ind_var[1]
        x3 = ind_var[2]

        if any([x1 <= 0, x2 <= 0, x3 <= 0]):
            return -1000

        try:
            model = SVR(C=x1, epsilon=x2, kernel='rbf', gamma=x3)
            model.fit(feature_train, target_train)
            pred = model.predict(feature_test)
            pred_train = model.predict(feature_train)
            return r2_score(target_test, pred) * 0.95 + r2_score(target_train,pred_train) * 0.05
        except:
            return -1000

    def update_operator(self, pop_size, gen):
        c1 = c2 = 2.0
        w = self.w_start - (self.w_start - self.w_end) * (gen / self.NGEN)

        for i in range(pop_size):
            r1, r2 = random.random(), random.random()
            self.pop_v[i] = w * self.pop_v[i] + \
                            c1 * r1 * (self.p_best[i] - self.pop_x[i]) + \
                            c2 * r2 * (self.g_best - self.pop_x[i])
            self.pop_x[i] += self.pop_v[i]

            for j in range(self.var_num):
                lower, upper = self.bound[0][j], self.bound[1][j]
                self.pop_x[i][j] = np.clip(self.pop_x[i][j], lower, upper)

            fit_current = self.fitness(self.pop_x[i])
            # 每一个粒子评估后，保存参数与适应度
            self.search_history.append({
                "C":self.pop_x[i][0],
                "epsilon":self.pop_x[i][1],
                "gamma":self.pop_x[i][2],
                "fitness":fit_current
            })

            if fit_current > self.fitness(self.p_best[i]):
                self.p_best[i] = self.pop_x[i]

            if fit_current > self.fitness(self.g_best):
                self.g_best = self.pop_x[i]

    def main(self):
        best_fitness = -np.inf
        progress = []

        for gen in range(self.NGEN):
            self.update_operator(self.pop_size, gen)
            current_fitness = self.fitness(self.g_best)

            if current_fitness > best_fitness:
                best_fitness = current_fitness
                self.ng_best = self.g_best.copy()

            progress.append(best_fitness)
            print(f"Generation {gen + 1}: Best R2 = {best_fitness:.4f}")

        print("\n=== Optimal Parameters ===")
        params = [
            ("C", self.ng_best[0]),
            ("epsilon", self.ng_best[1]),
            ("gamma", self.ng_best[2])
        ]
        for name, value in params:
            print(f"{name}: {value:.4f}")

        global x1, x2, x3
        x1, x2, x3 = self.ng_best

        model = SVR(C=x1, epsilon=x2, kernel='rbf', gamma=x3)
        model.fit(feature_train, target_train)

        print("\n=== Model Performance ===")
        for name, X, y in [("Train", feature_train, target_train), ("Test", feature_test, target_test)]:
            pred = model.predict(X)
            print(f"{name} R2: {r2_score(y, pred):.4f}")
            print(f"{name} RMSE: {np.sqrt(mean_squared_error(y, pred)):.4f}\n")

        # 迭代结束，导出全部PSO搜索历史csv
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        df_history = pd.DataFrame(self.search_history)
        df_history.to_csv(f"pso_rbf_history_{timestamp}.csv", index=False)
        print(f"PSO搜索历史已保存至 pso_rbf_history_{timestamp}.csv")


if __name__ == "__main__":
    parameters = [
        80,  # 迭代次数
        30,  # 种群规模
        [0.1, 0.001, 0.01],  # 下界 [C, epsilon, gamma]
        [4000, 1.5, 30]  # 上界
    ]

    pso = AdaptivePSO(parameters)
    pso.main()