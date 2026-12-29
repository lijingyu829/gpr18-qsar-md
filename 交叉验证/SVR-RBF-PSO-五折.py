import random
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.svm import SVR


# 计算均方差
def get_rsme(realvalue, predictvalue):
     if (len(realvalue) == len(predictvalue)):
        sum = 0
        for real, pred in zip(realvalue, predictvalue):
            sum += (pred - real) ** 2
            return (sum / len(realvalue)) ** 0.5
        else:
            return None


# def fitness(params, X, y, X_test, y_test):
#     C, gamma, epsilon = params
#     model = SVR(C=C, gamma=gamma, epsilon=epsilon, kernel='rbf')
#     model.fit(X, y)
#     y_pred = model.predict(X_test)
#     mse = mean_squared_error(y_test, y_pred)
#     return mse

def fitness(params , X, y ,X_test , y_test):
    C,gamma,epsilon = params
    svr = SVR(C=C,gamma= gamma,epsilon=epsilon , kernel='rbf')
    svr.fit(X,y)
    y_pred = svr.predict(X_test)
    return r2_score(y_test,y_pred)

#实现PSO搜索
def PSO(fitness, iterations, swarmsize, lower, upper, x_test, y_test, x_train, y_train):
    particles = np.random.uniform(lower, upper, (swarmsize, len(lower)))  # 初始化粒子的位置
    velocities = np.zeros_like(particles)  # 初始化速度全为0

    p_best = np.copy(particles)  # 每个粒子的最优
    g_best = particles[np.argmin([fitness(p, x_test, y_test, x_train, y_train) for p in particles])]  # 初始化全局最优变量

    w = 0.3  # 惯性权重
    c1 = 2.0  # 学习因子
    c2 = 2.0

    no_improvement_count = 0  # 连续没有改善的次数
    no_improvement_threshold = 10  # 设置早停阈值

    for i in range(iterations):
        for j in range(swarmsize):
            velocities[j] = w * velocities[j] + random.random() * c1 * (p_best[j] - particles[j]) + random.random() * c2 * (g_best - particles[j])  # 更新速度
            particles[j] = particles[j] + velocities[j]  # 更新位置
            particles[j] = np.clip(particles[j], lower, upper)  # 约束位置在我们规定的上下界之间

            # if fitness(particles[j], x_test, y_test, x_train, y_train) < fitness(p_best[j], x_test, y_test, x_train, y_train):
            #     p_best[j] = particles[j]
            #
            # if fitness(particles[j], x_test, y_test, x_train, y_train) < fitness(g_best, x_test, y_test, x_train, y_train):
            #     g_best = particles[j]

            if fitness(particles[j], x_test, y_test, x_train, y_train) > fitness(p_best[j], x_test, y_test, x_train, y_train):
                p_best[j] = particles[j]

            if fitness(particles[j], x_test, y_test, x_train, y_train) > fitness(g_best, x_test, y_test, x_train, y_train):
                g_best = particles[j]

        # 检查是否有改善
        if i > 0 and fitness(g_best, x_test, y_test, x_train, y_train) <= best_fitness:
            no_improvement_count += 1
        else:
            no_improvement_count = 0
        best_fitness = fitness(g_best, x_test, y_test, x_train, y_train)

        # 早停条件
        if no_improvement_count >= no_improvement_threshold:
            print(f"Early stopping at iteration {i}.")
            break

        print(f"第{i}次迭代，最优位置为{g_best}，最优值为{best_fitness}")

    return g_best

def manual_kfold(X, y, n_splits=5):
    n_samples = len(X)
    indices = list(range(n_samples))
    random.shuffle(indices)
    fold_size = n_samples // n_splits
    for i in range(n_splits):
        test_indices = indices[i * fold_size: (i + 1) * fold_size]
        train_indices = [idx for idx in indices if idx not in test_indices]
        yield train_indices, test_indices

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
    # kf = KFold(n_splits=5, shuffle=True, random_state=1)
    #
    # for kf_train_index, kf_test_index in kf.split(X_all):
    for kf_train_index, kf_test_index in manual_kfold(X_all, Y_all, n_splits=5):
        X_train_kf = X_all[kf_train_index]
        y_train_kf = Y_all[kf_train_index]
        X_test_kf = X_all[kf_test_index]
        y_test_kf = Y_all[kf_test_index]

        Y_kf_test.append(y_test_kf)

        # PSO 参数设置
        NGEN = 100
        popsize = 50
        #搜索的分别是C,coef ,gamma
        lower = [0.1 , 0.01, 0]
        upper =  [5000, 1  , 30]

        best_param = PSO(fitness, 200, 50, lower, upper, X_test_kf, y_test_kf, X_train_kf, y_train_kf)

        best_c, best_gamma, best_epsilon = best_param

        svr = SVR(C=best_c, gamma=best_gamma, kernel='rbf', epsilon=best_epsilon)
        # plot(x1,y1,xlab = "是x轴啦",ylab = "是y轴啦",xlim = c(0,100),ylim = c(0,100),col = "red",pch = 19)
        svr.fit(X_train_kf,y_train_kf)
        # 在测试集上进行预测
        y_pred_kf = svr.predict(X_test_kf)
        Y_kf_prediction.append(y_pred_kf)

        # 计算并打印 R² 分数
        r2 = r2_score(y_test_kf, y_pred_kf)
        print("_______________________测试集如下_______________________")
        print(kf_test_index)
        print("_______________________训练集如下_______________________")
        print(kf_train_index)
        print(f"R² score for this fold: {r2}\n")

    # 将所有预测结果连接起来
    Y_kf_prediction = np.concatenate(Y_kf_prediction)
    Y_kf_test = np.concatenate(Y_kf_test)

    # 计算最终的 R² 分数
    final_r2 = r2_score(Y_kf_test, Y_kf_prediction)
    print(f"Final R² score: {final_r2}")


if __name__ == "__main__":
    main()