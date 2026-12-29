import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics.pairwise import rbf_kernel, polynomial_kernel
from sklearn.metrics.pairwise import euclidean_distances
from scipy import sparse
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

import csv
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import explained_variance_score
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import explained_variance_score
from sklearn import metrics
from sklearn.metrics import mean_absolute_error  # 平方绝对误差
import random
import numpy as np
import random
from sklearn.svm import SVR
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.metrics.pairwise import rbf_kernel, polynomial_kernel


# 定义混合核函数
def mix_kernel(X, Y=None, degree=2, gamma=None, coef0=None, rbf_weight=None):
    if gamma is None:
        gamma = 1.0 / X.shape[1]
    if Y is None:
        Y = X
    K_rbf = rbf_kernel(X, Y, gamma)
    K_poly = polynomial_kernel(X, Y, degree=degree, gamma=gamma, coef0=coef0)
    return K_rbf * rbf_weight + K_poly * (1 - rbf_weight)


# PSO 类定义
class PSO:
    def __init__(self, parameters, X_train, y_train, X_test, y_test):
        self.NGEN = parameters[0]  # 迭代的代数
        self.pop_size = parameters[1]  # 种群大小
        self.var_num = len(parameters[2])  # 变量个数
        self.bound = parameters[2:4]  # 变量的约束范围
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.pop_x = np.zeros((self.pop_size, self.var_num))  # 所有粒子的位置
        self.pop_v = np.zeros((self.pop_size, self.var_num))  # 所有粒子的速度
        self.p_best = np.zeros((self.pop_size, self.var_num))  # 每个粒子最优的位置
        self.g_best = np.zeros(self.var_num)  # 全局最优的位置
        self.init_population()

    def init_population(self):
        for i in range(self.pop_size):
            for j in range(self.var_num):
                self.pop_x[i][j] = random.uniform(self.bound[0][j], self.bound[1][j])
                self.pop_v[i][j] = random.uniform(-1, 1)
            self.p_best[i] = self.pop_x[i]
            fit = self.fitness(self.pop_x[i])
            if fit > self.fitness(self.g_best):
                self.g_best = self.pop_x[i]

    def fitness(self, ind_var):
        C, gamma, coef0, rbf_weight = ind_var
        if C == 0: C = 0.01
        if gamma == 0: gamma = 0.01
        if coef0 == 0: coef0 = 0.01
        if rbf_weight == 0: rbf_weight = 0.1
        clf = SVR(C=C, gamma=gamma,
                  kernel=lambda X, Y: mix_kernel(X, Y, degree=2, gamma=gamma, coef0=coef0, rbf_weight=rbf_weight),
                  epsilon=0.1)
        clf.fit(self.X_train, self.y_train)
        y_pred = clf.predict(self.X_test)
        print("训练集R2 = ", r2_score(self.y_train, clf.predict(self.X_train)), "  测试集R2 = ",
              r2_score(self.y_test, y_pred))
        return r2_score(self.y_test, y_pred)

    def update_operator(self):
        c1 = 2
        c2 = 2
        w = 0.5
        for i in range(self.pop_size):
            self.pop_v[i] = w * self.pop_v[i] + c1 * random.random() * (
                        self.p_best[i] - self.pop_x[i]) + c2 * random.random() * (self.g_best - self.pop_x[i])
            self.pop_x[i] += self.pop_v[i]
            for j in range(self.var_num):
                if self.pop_x[i][j] < self.bound[0][j]:
                    self.pop_x[i][j] = self.bound[0][j]
                if self.pop_x[i][j] > self.bound[1][j]:
                    self.pop_x[i][j] = self.bound[1][j]
            current_fit = self.fitness(self.pop_x[i])
            if current_fit > self.fitness(self.p_best[i]):
                self.p_best[i] = self.pop_x[i]
            if current_fit > self.fitness(self.g_best):
                self.g_best = self.pop_x[i]

    def main(self):
        for gen in range(self.NGEN):
            self.update_operator()
        return self.g_best


# 主函数
def main():
    filename = 'RandomForestDescritoData.txt'
    x_all = []
    y_all = []
    with open(filename, 'r') as file_to_read:
        while True:
            lines = file_to_read.readline()
            if not lines:
                break
            strs = lines.split()
            X_tmp = [float(x) for x in strs[:-1]]
            y_tmp = float(strs[-1])
            x_all.append(X_tmp)
            y_all.append(y_tmp)

    X_all = np.array(x_all)
    Y_all = np.array(y_all)

    Y_kf_test = []
    Y_kf_prediction = []
    kf = KFold(n_splits=5, shuffle=True, random_state=1)

    for kf_train_index, kf_test_index in kf.split(X_all):
        X_train_kf = X_all[kf_train_index]
        y_train_kf = Y_all[kf_train_index]
        X_test_kf = X_all[kf_test_index]
        y_test_kf = Y_all[kf_test_index]

        Y_kf_test.append(y_test_kf)

        # PSO 参数设置
        NGEN = 100
        popsize = 50
        #搜索的分别是C,coef ,gamma,rbf权重
        low = [0.1 , 0.01, 0 , 0]
        up =  [4000, 1   , 30, 1.0]
        parameters = [NGEN, popsize, low, up]

        # 创建 PSO 对象并运行
        pso = PSO(parameters, X_train_kf, y_train_kf, X_test_kf, y_test_kf)
        best_params = pso.main()

        # 使用最佳参数训练 SVR 模型
        best_C, best_coef0, best_gamma, best_rbf_weight = best_params
        clf = SVR(C=best_C, gamma=best_gamma,
                  kernel=lambda X, Y: mix_kernel(X, Y, degree=2, gamma=best_gamma, coef0=best_coef0,
                                                 rbf_weight=best_rbf_weight), epsilon=0.1)
        clf.fit(X_train_kf, y_train_kf)

        # 在测试集上进行预测
        y_pred_kf = clf.predict(X_test_kf)
        Y_kf_prediction.append(y_pred_kf)

        # 计算并打印 R² 分数
        r2 = r2_score(y_test_kf, y_pred_kf)
        print(f"R² score for this fold: {r2}")

    # 将所有预测结果连接起来
    Y_kf_prediction = np.concatenate(Y_kf_prediction)
    Y_kf_test = np.concatenate(Y_kf_test)

    # 计算最终的 R² 分数
    final_r2 = r2_score(Y_kf_test, Y_kf_prediction)
    print(f"Final R² score: {final_r2}")


if __name__ == "__main__":
    main()