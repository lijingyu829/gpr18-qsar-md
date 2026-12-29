"""Read-only rebuild of the 2026-09-29 to 2026-10-02 SVR results.

Run with the project's Python 3.10 environment. The original parameter files are
not changed. Outputs are written under 模型优化与适用域.
"""
from pathlib import Path
import csv
import json
import sys

ROOT = Path(__file__).resolve().parent.parent
# Use packages from the active Python environment.

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics.pairwise import rbf_kernel, polynomial_kernel, sigmoid_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

OUT = ROOT / '模型优化与适用域'
OUT.mkdir(exist_ok=True)
DATA = np.loadtxt(ROOT / '参数搜索' / 'catboost-描述符.txt')
X, y = DATA[:, :-1], DATA[:, -1]
TEST_1BASED = [3, 37, 31, 13, 35, 22, 7, 20, 27, 38]
test_idx = np.array([i - 1 for i in TEST_1BASED])
train_mask = np.ones(len(y), dtype=bool)
train_mask[test_idx] = False
train_idx = np.flatnonzero(train_mask)
assert len(y) == 51 and X.shape[1] == 5 and len(train_idx) == 41

def kernel_function(kind, p):
    def kernel(A, B):
        rbf = rbf_kernel(A, B, gamma=p['gamma'])
        if kind == 'RBF':
            return rbf
        poly = polynomial_kernel(A, B, gamma=p['gamma'], degree=int(p['degree']), coef0=p['coef0'])
        if kind == 'RBF+Poly':
            return p['rbf_weight'] * rbf + p['poly_weight'] * poly
        sig = sigmoid_kernel(A, B, gamma=p['gamma'], coef0=p['coef0'])
        return p['rbf_weight'] * rbf + p['poly_weight'] * poly + p['sigmoid_weight'] * sig
    return kernel

params = {
    'RBF': dict(C=4000.0, epsilon=0.001, gamma=0.2027146443333995),
    'RBF+Poly': dict(C=3022.7018357388943, epsilon=0.2002495475884594, gamma=50.0,
                     coef0=5.0, degree=5, rbf_weight=0.95, poly_weight=0.05),
    'RBF+Poly+Sigmoid': dict(C=8000.0, epsilon=0.001, gamma=0.7136902894591393,
                            coef0=3.345947600034735, degree=5,
                            rbf_weight=0.5808471247929158, poly_weight=0.05,
                            sigmoid_weight=0.36915287520708423),
}

summary = {'samples': 51, 'descriptors': 5, 'train': 41, 'test': 10,
           'test_indices_1based': TEST_1BASED, 'models': {}}
for kind, p in params.items():
    if kind == 'RBF':
        Xt, Xv = X[train_idx], X[test_idx]
    else:
        scaler = StandardScaler().fit(X[train_idx])
        Xt, Xv = scaler.transform(X[train_idx]), scaler.transform(X[test_idx])
    kfun = kernel_function(kind, p)
    model = SVR(kernel=kfun, C=p['C'], epsilon=p['epsilon'])
    model.fit(Xt, y[train_idx])
    yt = model.predict(Xt)
    yv = model.predict(Xv)
    train_rmse = float(np.sqrt(mean_squared_error(y[train_idx], yt)))
    test_rmse = float(np.sqrt(mean_squared_error(y[test_idx], yv)))
    # Include an intercept; the source Williams plot omitted this term in its
    # leverage calculation despite using p+1 in the h* threshold.
    Zt = np.column_stack([np.ones(len(Xt)), Xt])
    Zv = np.column_stack([np.ones(len(Xv)), Xv])
    pinv = np.linalg.pinv(Zt.T @ Zt)
    ht = np.einsum('ij,jk,ik->i', Zt, pinv, Zt)
    hv = np.einsum('ij,jk,ik->i', Zv, pinv, Zv)
    hstar = 3 * (X.shape[1] + 1) / len(Xt)
    # Preserve the earlier plot's residual normalization for a direct audit.
    rt = (y[train_idx] - yt) / train_rmse
    rv = (y[test_idx] - yv) / train_rmse
    inside_t = (ht <= hstar) & (np.abs(rt) <= 3)
    inside_v = (hv <= hstar) & (np.abs(rv) <= 3)
    gram = kfun(Xt, Xt)
    min_eig = float(np.linalg.eigvalsh((gram + gram.T) / 2).min())
    result = dict(parameters=p, train_R2=float(r2_score(y[train_idx], yt)),
                  test_R2=float(r2_score(y[test_idx], yv)), train_RMSE=train_rmse,
                  test_RMSE=test_rmse, warning_leverage=hstar,
                  inside_train=int(inside_t.sum()), inside_test=int(inside_v.sum()),
                  max_abs_normalized_test_residual=float(np.abs(rv).max()),
                  max_test_leverage=float(hv.max()), min_train_kernel_eigenvalue=min_eig)
    summary['models'][kind] = result
    with (OUT / f'AD_recomputed_{kind.replace("+", "_")}.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['source_row_1based', 'split', 'h', 'residual_div_train_RMSE', 'inside_AD'])
        for idx, h, r, inside in zip(train_idx, ht, rt, inside_t):
            w.writerow([int(idx+1), 'train', float(h), float(r), bool(inside)])
        for idx, h, r, inside in zip(test_idx, hv, rv, inside_v):
            w.writerow([int(idx+1), 'test', float(h), float(r), bool(inside)])

(OUT / '复核汇总.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, indent=2))
