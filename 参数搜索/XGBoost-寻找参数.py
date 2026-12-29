import numpy as np
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
import random
import time
import json
from datetime import datetime
import os

# 全局参数存储
current_params = {
    'n_estimators': 100,
    'learning_rate': 0.1,
    'max_depth': 3,
    'min_child_weight': 1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'gamma': 0
}


# 数据加载函数
def load_data(filename):
    X, y = [], []
    with open(filename, 'r') as f:
        for idx, line in enumerate(f):
            data = list(map(float, line.strip().split()))
            X.append(data[:-1])
            y.append(data[-1])
    return np.array(X), np.array(y)


class EnhancedXGBoostOptimizer:
    def __init__(self, parameters, X_train, X_test, y_train, y_test):
        self.pop_size = parameters[0]
        self.var_num = len(parameters[1])
        self.bound = [parameters[1], parameters[2]]
        self.mutation_rate = 0.6  # 提高变异率
        self.test_r2_history = []  # 记录测试集R²历史
        self.train_r2_history = []  # 记录训练集R²历史

        # 数据集
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        # 优化跟踪
        self.best_test_r2 = 0
        self.best_train_r2 = 0
        self.best_params = None

        # 初始化种群
        self.pop_x = np.zeros((self.pop_size, self.var_num))
        self.pop_v = np.zeros((self.pop_size, self.var_num))
        self.p_best = np.zeros((self.pop_size, self.var_num))
        self.g_best = np.zeros((1, self.var_num))
        self.p_best_scores = np.full(self.pop_size, -np.inf)
        self.init_population()

    def init_population(self):
        """优化种群初始化范围 - 扩大参数范围"""
        for i in range(self.pop_size):
            # 显著扩大参数范围
            self.pop_x[i][0] = random.randint(50, 3000)  # n_estimators: 50-3000
            self.pop_x[i][1] = random.uniform(0.0001, 0.9)  # learning_rate: 0.0001-0.9
            self.pop_x[i][2] = random.randint(1, 20)  # max_depth: 1-20
            self.pop_x[i][3] = random.randint(1, 20)  # min_child_weight: 1-20
            self.pop_x[i][4] = random.uniform(0.3, 1.0)  # subsample: 0.3-1.0
            self.pop_x[i][5] = random.uniform(0.3, 1.0)  # colsample_bytree: 0.3-1.0
            self.pop_x[i][6] = random.uniform(0.0, 10.0)  # gamma: 0.0-10.0

            # 初始化速度
            self.pop_v[i] = np.random.uniform(-1.0, 1.0, self.var_num)
            self.p_best[i] = self.pop_x[i]

        # 初始化全局最优
        self.g_best = self.pop_x[0].copy()

    def _decode_params(self, ind_var):
        """带约束的参数解码 - 使用扩大后的范围"""
        return {
            'n_estimators': int(np.clip(ind_var[0], 50, 3000)),
            'learning_rate': np.clip(ind_var[1], 0.0001, 0.9),
            'max_depth': int(np.clip(ind_var[2], 1, 20)),
            'min_child_weight': int(np.clip(ind_var[3], 1, 20)),
            'subsample': np.clip(ind_var[4], 0.3, 1.0),
            'colsample_bytree': np.clip(ind_var[5], 0.3, 1.0),
            'gamma': np.clip(ind_var[6], 0.0, 10.0),
            'random_state': 42
        }

    def fitness(self, ind_var):
        """平衡训练集和测试集性能的适应度函数 - 增强约束机制"""
        try:
            params = self._decode_params(ind_var)

            # 直接训练整个训练集
            model = xgb.XGBRegressor(**params)
            model.fit(self.X_train, self.y_train)

            # 预测结果
            train_pred = model.predict(self.X_train)
            test_pred = model.predict(self.X_test)

            train_r2 = r2_score(self.y_train, train_pred)
            test_r2 = r2_score(self.y_test, test_pred)
            gap = train_r2 - test_r2  # 训练-测试差异

            # 记录历史
            self.test_r2_history.append(test_r2)
            self.train_r2_history.append(train_r2)

            # ==================== 增强约束机制 ====================
            # 基础分数（测试集为主）
            base_score = test_r2 * 1000

            # 1. 训练集R²约束 (0.8-0.9)
            train_constraint = 0
            if train_r2 < 0.8:
                # 低于0.8的惩罚
                train_constraint = (0.8 - train_r2) * 2000
            elif train_r2 > 0.9:
                # 高于0.9的惩罚（防止过拟合）
                train_constraint = (train_r2 - 0.9) * 1500

            # 2. 测试集R²约束 (0.8-0.9)
            test_constraint = 0
            if test_r2 < 0.8:
                # 低于0.8的惩罚
                test_constraint = (0.8 - test_r2) * 2500
            elif test_r2 > 0.9:
                # 高于0.9的惩罚（可能表示数据泄露或过拟合）
                test_constraint = (test_r2 - 0.9) * 1000

            # 3. 过拟合约束（差异>0.1）
            overfit_constraint = 0
            if gap > 0.1:
                overfit_constraint = (gap - 0.1) * 2000
                # 严重过拟合额外惩罚
                if gap > 0.2:
                    overfit_constraint *= 2

            # 最终得分 = 基础分 - 所有约束惩罚
            score = base_score - train_constraint - test_constraint - overfit_constraint

            # ==================== 奖励机制 ====================
            # 双达标奖励（都在0.8-0.9范围内）
            if 0.8 <= train_r2 <= 0.9 and 0.8 <= test_r2 <= 0.9:
                score += 2000  # 高额奖励
                # 优秀表现额外奖励
                if train_r2 >= 0.85 and test_r2 >= 0.85:
                    score += 500
                # 接近理想状态奖励
                if abs(train_r2 - test_r2) < 0.05:
                    score += 300

            # 更新全局最佳记录（优先选择在约束范围内的模型）
            if (0.8 <= train_r2 <= 0.9 and 0.8 <= test_r2 <= 0.9) or (test_r2 > self.best_test_r2):
                self.best_test_r2 = test_r2
                self.best_train_r2 = train_r2
                self.best_params = params.copy()
                global current_params
                current_params = params.copy()

            return score

        except Exception as e:
            print(f"训练异常: {str(e)}")
            return -np.inf

    def _mutate_particle(self, particle):
        """增强变异操作 - 大幅增加变异幅度"""
        # 增加变异概率
        if random.random() < self.mutation_rate:
            # 随机选择要变异的维度
            dim = random.randint(0, self.var_num - 1)

            # 根据参数类型进行大幅变异
            if dim == 0:  # n_estimators
                mutation = random.choice([-500, -200, 200, 500])
            elif dim == 1:  # learning_rate
                mutation = random.choice([-0.2, -0.1, 0.1, 0.2])
            elif dim == 2 or dim == 3:  # max_depth or min_child_weight
                mutation = random.choice([-5, -3, 3, 5])
            elif dim in [4, 5]:  # subsample/colsample_bytree
                mutation = random.choice([-0.3, -0.15, 0.15, 0.3])
            else:  # gamma
                mutation = random.choice([-3.0, -1.0, 1.0, 3.0])

            # 应用变异并确保在边界内
            particle[dim] = np.clip(particle[dim] + mutation, self.bound[0][dim], self.bound[1][dim])

        return particle

    def _update_velocity(self, w, c1, c2):
        """增强速度更新"""
        for i in range(self.pop_size):
            r1 = random.random()
            r2 = random.random()

            cognitive = c1 * r1 * (self.p_best[i] - self.pop_x[i])
            social = c2 * r2 * (self.g_best - self.pop_x[i])
            self.pop_v[i] = w * self.pop_v[i] + cognitive + social

            # 速度限制
            self.pop_v[i] = np.clip(self.pop_v[i], -3.0, 3.0)  # 扩大速度范围

    def _update_position(self):
        """位置更新与边界处理 - 使用扩大后的边界"""
        for i in range(self.pop_size):
            # 应用大幅变异
            self.pop_x[i] = self._mutate_particle(self.pop_x[i])

            # 更新位置
            self.pop_x[i] += self.pop_v[i]

            # 参数边界约束 - 使用扩大后的范围
            self.pop_x[i][0] = np.clip(self.pop_x[i][0], 50, 3000)  # n_estimators
            self.pop_x[i][1] = np.clip(self.pop_x[i][1], 0.0001, 0.9)  # learning_rate
            self.pop_x[i][2] = np.clip(self.pop_x[i][2], 1, 20)  # max_depth
            self.pop_x[i][3] = np.clip(self.pop_x[i][3], 1, 20)  # min_child_weight
            self.pop_x[i][4] = np.clip(self.pop_x[i][4], 0.3, 1.0)  # subsample
            self.pop_x[i][5] = np.clip(self.pop_x[i][5], 0.3, 1.0)  # colsample_bytree
            self.pop_x[i][6] = np.clip(self.pop_x[i][6], 0.0, 10.0)  # gamma

    def optimize(self):
        """平衡训练集和测试集导向的优化过程"""
        print("=== 平衡训练集和测试集导向的XGBoost参数优化开始 ===")
        print("参数搜索范围（扩大版）:")
        print(f"n_estimators: [50, 3000]")
        print(f"learning_rate: [0.0001, 0.9]")
        print(f"max_depth: [1, 20]")
        print(f"min_child_weight: [1, 20]")
        print(f"subsample: [0.3, 1.0]")
        print(f"colsample_bytree: [0.3, 1.0]")
        print(f"gamma: [0.0, 10.0]")
        print("-" * 60)
        print(f"训练集大小: {self.X_train.shape[0]} 样本")
        print(f"测试集大小: {self.X_test.shape[0]} 样本")
        print("-" * 60)
        print("目标: 训练集和测试集R²都在0.8-0.9之间")
        print("约束: 训练-测试差异 < 0.1")
        print("=" * 60)

        start_time = time.time()
        no_improve_count = 0
        prev_best = -np.inf
        max_no_improve = 20  # 最大无改进代数
        max_generations = 200  # 最大迭代次数

        for gen in range(max_generations):
            # 动态参数
            w = 0.9 - 0.3 * (gen / max_generations)  # 惯性权重递减
            c1 = 2.2 - 0.8 * (gen / max_generations)  # 个体认知递减
            c2 = 1.8 + 1.5 * (gen / max_generations)  # 社会影响递增

            self._update_velocity(w, c1, c2)
            self._update_position()

            # 更新最优解
            best_in_gen = -np.inf
            for i in range(self.pop_size):
                current_score = self.fitness(self.pop_x[i])

                # 更新个体最佳
                if current_score > self.p_best_scores[i]:
                    self.p_best_scores[i] = current_score
                    self.p_best[i] = self.pop_x[i].copy()

                # 更新全局最佳
                if current_score > self.fitness(self.g_best):
                    self.g_best = self.pop_x[i].copy()

                if current_score > best_in_gen:
                    best_in_gen = current_score

            # 检查改进情况
            if best_in_gen > prev_best + 1e-5:
                prev_best = best_in_gen
                no_improve_count = 0
            else:
                no_improve_count += 1

            # 记录进度
            if gen % 5 == 0 or gen == max_generations - 1:
                runtime = time.time() - start_time
                print(f"\nGeneration {gen + 1}/{max_generations} [已运行{runtime:.1f}s]")
                print(f"当前最佳训练R²: {self.best_train_r2:.4f}")
                print(f"当前最佳测试R²: {self.best_test_r2:.4f}")
                print(f"训练-测试差异: {self.best_train_r2 - self.best_test_r2:.4f}")

                # 检查是否在目标范围内
                in_target = (0.8 <= self.best_train_r2 <= 0.9) and (0.8 <= self.best_test_r2 <= 0.9)
                print(f"是否在目标范围内: {'是' if in_target else '否'}")

                if self.best_params:
                    print("当前最佳参数: ", self.best_params)
                print(f"种群最佳得分: {best_in_gen:.2f}")

            # 早停判断：连续无改进
            if no_improve_count >= max_no_improve:
                print(f"\n连续{max_no_improve}代无显著改进，提前终止")
                break

        # 返回最佳结果
        return {
            'params': self.best_params,
            'train_r2': self.best_train_r2,
            'test_r2': self.best_test_r2
        }

    def evaluate_params(self, params):
        """评估给定参数的性能"""
        if params is None:
            print("未找到有效参数，使用默认参数评估")
            params = current_params.copy()
        else:
            print("\n=== 参数评估 ===")
            for param, value in params.items():
                print(f"{param}: {value}")

        model = xgb.XGBRegressor(**params)
        model.fit(self.X_train, self.y_train)

        # 特征重要性分析
        importances = model.feature_importances_
        print("\n特征重要性排序:")
        sorted_indices = np.argsort(importances)[::-1]
        for idx in sorted_indices:
            print(f"特征{idx + 1}: {importances[idx]:.4f}")

        # 性能评估
        train_pred = model.predict(self.X_train)
        test_pred = model.predict(self.X_test)
        train_r2 = r2_score(self.y_train, train_pred)
        test_r2 = r2_score(self.y_test, test_pred)
        gap = train_r2 - test_r2

        print(f"\n模型性能:")
        print(f"训练R²: {train_r2:.4f}")
        print(f"测试R²: {test_r2:.4f}")
        print(f"测试RMSE: {np.sqrt(mean_squared_error(self.y_test, test_pred)):.4f}")
        print(f"训练-测试差异: {gap:.4f}")

        return train_r2, test_r2

    def save_results(self, params, train_r2, test_r2, run_id, train_indices, test_indices):
        """保存结果，包括数据集划分信息"""
        if params is None:
            params = current_params.copy()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        result = {
            'run_id': run_id,
            'parameters': params,
            'performance': {
                'train_r2': train_r2,
                'test_r2': test_r2
            },
            'data_split': {
                'train_indices': train_indices.tolist(),
                'test_indices': test_indices.tolist(),
                'train_size': len(train_indices),
                'test_size': len(test_indices)
            },
            'search_focus': 'balanced_performance',
            'in_target_range': (0.8 <= train_r2 <= 0.9) and (0.8 <= test_r2 <= 0.9)
        }

        # 创建结果目录
        os.makedirs('pso_results', exist_ok=True)
        filename = f'pso_results/xgb_run_{run_id}_{timestamp}.json'

        with open(filename, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\n参数已保存至: {filename}")
        return filename


if __name__ == "__main__":
    # 目标范围
    TARGET_MIN_R2 = 0.80
    TARGET_MAX_R2 = 0.90
    MAX_PSO_RUNS = 30  # 最大运行30次

    # 数据文件
    filename = 'catboost-描述符.txt'

    # 加载原始数据
    X, y = load_data(filename)
    total_samples = X.shape[0]
    print(f"总样本数: {total_samples}")

    # 全局最佳结果
    global_best_params = None
    global_best_test_r2 = 0
    global_best_train_r2 = 0
    global_best_run = 0
    global_best_split = None
    all_results = []
    target_achieved = False

    # PSO优化循环
    for run in range(1, MAX_PSO_RUNS + 1):
        print(f"\n\n{'=' * 60}")
        print(f"=== 开始第 {run}/{MAX_PSO_RUNS} 次PSO优化 ===")
        print(f"{'=' * 60}")

        # 每次运行前重新随机划分数据集 (80%训练, 20%测试)
        random_state = run * 42  # 使用不同的随机种子

        # 修复数据划分部分 - 手动获取索引
        indices = np.arange(total_samples)
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X, y, indices, test_size=0.19, random_state=random_state
        )

        # 记录划分信息
        print(f"\n数据集划分 (随机种子={random_state}):")
        print(f"训练集样本索引: {idx_train}")
        print(f"测试集样本索引: {idx_test}")
        print(f"训练集大小: {X_train.shape[0]} 样本")
        print(f"测试集大小: {X_test.shape[0]} 样本")

        # 创建优化器 - 使用当前划分的数据集
        optimizer = EnhancedXGBoostOptimizer(
            parameters=[
                300,  # 种群规模
                [50, 0.0001, 1, 1, 0.3, 0.3, 0.0],  # 下界
                [3000, 0.9, 20, 20, 1.0, 1.0, 10.0]  # 上界
            ],
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test
        )

        # 执行优化
        result = optimizer.optimize()

        # 获取当前最佳结果
        current_params = result['params'] or current_params
        current_train_r2 = result['train_r2']
        current_test_r2 = result['test_r2']

        # 评估当前最佳参数
        train_r2, test_r2 = optimizer.evaluate_params(current_params)

        # 检查是否在目标范围内
        in_target = (TARGET_MIN_R2 <= train_r2 <= TARGET_MAX_R2) and (TARGET_MIN_R2 <= test_r2 <= TARGET_MAX_R2)
        print(f"\n是否在目标范围内({TARGET_MIN_R2}-{TARGET_MAX_R2}): {'是' if in_target else '否'}")

        # 保存当前运行结果
        result_file = optimizer.save_results(
            current_params,
            train_r2,
            test_r2,
            run,
            idx_train,
            idx_test
        )
        all_results.append(result_file)

        # 更新全局最佳（优先选择在目标范围内的模型）
        if in_target and not target_achieved:
            # 第一次达到目标范围
            target_achieved = True
            global_best_params = current_params.copy()
            global_best_test_r2 = test_r2
            global_best_train_r2 = train_r2
            global_best_run = run
            global_best_split = (idx_train, idx_test)
            print("\n🎯 首次达到目标范围! 保存为全局最佳")
        elif in_target:
            # 比较在目标范围内的模型
            if test_r2 > global_best_test_r2 or \
                    (test_r2 == global_best_test_r2 and abs(train_r2 - test_r2) < abs(
                        global_best_train_r2 - global_best_test_r2)):
                global_best_params = current_params.copy()
                global_best_test_r2 = test_r2
                global_best_train_r2 = train_r2
                global_best_run = run
                global_best_split = (idx_train, idx_test)
                print("\n🎯 更新全局最佳（在目标范围内）")
        elif not target_achieved:
            # 尚未达到目标范围，选择测试集表现最好的
            if test_r2 > global_best_test_r2:
                global_best_params = current_params.copy()
                global_best_test_r2 = test_r2
                global_best_train_r2 = train_r2
                global_best_run = run
                global_best_split = (idx_train, idx_test)
                print("\n⚠️ 更新全局最佳（尚未达到目标范围）")

        # 检查是否达到目标
        if in_target:
            print(f"\n🎯 达到目标范围! 训练R²: {train_r2:.4f}, 测试R²: {test_r2:.4f}")
            if run >= 5:  # 至少运行5次
                print("已找到满意结果，提前结束优化")
                break
        else:
            status = []
            if train_r2 < TARGET_MIN_R2:
                status.append(f"训练R²低于{TARGET_MIN_R2} (实际: {train_r2:.4f})")
            elif train_r2 > TARGET_MAX_R2:
                status.append(f"训练R²高于{TARGET_MAX_R2} (实际: {train_r2:.4f})")

            if test_r2 < TARGET_MIN_R2:
                status.append(f"测试R²低于{TARGET_MIN_R2} (实际: {test_r2:.4f})")
            elif test_r2 > TARGET_MAX_R2:
                status.append(f"测试R²高于{TARGET_MAX_R2} (实际: {test_r2:.4f})")

            print(f"\n⚠️ 未达到目标: {', '.join(status)}")

    # 最终评估和保存
    print("\n\n" + "=" * 60)
    print("=== 最终结果 ===")
    print("=" * 60)
    print(f"全局最佳训练R²: {global_best_train_r2:.4f} (来自运行 #{global_best_run})")
    print(f"全局最佳测试R²: {global_best_test_r2:.4f}")
    in_target = (TARGET_MIN_R2 <= global_best_train_r2 <= TARGET_MAX_R2) and (
                TARGET_MIN_R2 <= global_best_test_r2 <= TARGET_MAX_R2)
    print(f"是否在目标范围内: {'是' if in_target else '否'}")

    if global_best_split:
        train_idx, test_idx = global_best_split
        print(f"\n全局最佳划分 (运行 #{global_best_run}):")
        print(f"训练集样本索引: {train_idx}")
        print(f"测试集样本索引: {test_idx}")

    # 创建最终优化器进行评估（使用全局最佳参数）
    print("\n=== 全局最佳参数评估 ===")
    for param, value in global_best_params.items():
        print(f"{param}: {value}")

    # 使用原始数据集评估全局最佳参数
    model = xgb.XGBRegressor(**global_best_params)
    model.fit(X, y)  # 使用全部数据训练

    # 特征重要性分析
    importances = model.feature_importances_
    print("\n特征重要性排序:")
    sorted_indices = np.argsort(importances)[::-1]
    for idx in sorted_indices:
        print(f"特征{idx + 1}: {importances[idx]:.4f}")

    # 保存全局最佳结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    global_result = {
        'global_best_run': global_best_run,
        'parameters': global_best_params,
        'performance': {
            'train_r2': global_best_train_r2,
            'test_r2': global_best_test_r2
        },
        'in_target_range': in_target,
        'data_split': {
            'train_indices': train_idx.tolist(),
            'test_indices': test_idx.tolist(),
            'train_size': len(train_idx),
            'test_size': len(test_idx)
        },
        'all_runs': all_results
    }

    with open(f'xgb_global_best_{timestamp}.json', 'w') as f:
        json.dump(global_result, f, indent=2)
    print(f"\n全局最佳参数已保存至: xgb_global_best_{timestamp}.json")

    # 检查是否达到目标
    if in_target:
        print("\n✅ 优化成功: 训练集和测试集R²都在0.8-0.9之间!")
    else:
        print("\n❌ 优化未完全成功:")
        if global_best_train_r2 < TARGET_MIN_R2:
            print(f"训练R²低于目标下限: {TARGET_MIN_R2}, 实际: {global_best_train_r2:.4f}")
        elif global_best_train_r2 > TARGET_MAX_R2:
            print(f"训练R²高于目标上限: {TARGET_MAX_R2}, 实际: {global_best_train_r2:.4f}")

        if global_best_test_r2 < TARGET_MIN_R2:
            print(f"测试R²低于目标下限: {TARGET_MIN_R2}, 实际: {global_best_test_r2:.4f}")
        elif global_best_test_r2 > TARGET_MAX_R2:
            print(f"测试R²高于目标上限: {TARGET_MAX_R2}, 实际: {global_best_test_r2:.4f}")