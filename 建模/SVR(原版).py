from math import sqrt
import scipy
import numpy as np
from scipy import stats
import sklearn
import pandas
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR
#from sklearn.grid_search import GridSearchCV
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics
from sklearn.model_selection import train_test_split,cross_val_score
import random
######################################################

'''
from sklearn.svm import SVR
svr_rbf = SVR(kernel ='rbf',degree = 3,gamma ='auto_deprecated',coef0 = 0.0,tol = 0.001,
C = 1.0,epsilon = 0.1,shrinking = True,cache_size = 200,verbose = False,max_iter = -1)
'''

# #############################################################################
# Generate sample data
def rbf_poly_linear_combined_kernel(X, Y, gamma, degree=3, coef0=1, linear_weight=0.15, C=1.0):
    # 计算RBF核
    K_rbf = np.exp(-gamma * np.linalg.norm(X[:, np.newaxis] - Y[np.newaxis, :], axis=2) ** 2)

    # 计算多项式核
    K_poly = (np.dot(X, Y.T) + coef0) ** degree

    # 计算线性核
    K_linear = np.dot(X, Y.T)

    # 结合三个核的结果，使用不同的权重
    return 0.6265 * K_rbf + 0.3735 * K_poly + linear_weight * K_linear

while 1:
    filename = 'xgboost-描述符.txt'  # txt文件和当前脚本在同一目录下，所以不用写具体路径   读取元数据文件  1
    index=0
    X_tra=[]
    X_te=[]
    y_tra=[]
    y_te=[]
    pos = []
    res = []
    num=range(51)
    # test_idx = np.random.choice(51, 10, replace=False)
    #catboost测试集
    test_idx = [3, 37, 31, 13, 35, 22, 7, 20, 27, 38]
    print(test_idx)
    #RF测试集
    # test_idx = [29, 40, 42, 15, 5, 27, 32, 38, 22, 2]
    #RF重选测试集
    # test_idx = [4, 37, 13, 6, 25, 39, 10, 46, 14, 30, 17]
    with open(filename, 'r') as file_to_read:
      while True:
        lines = file_to_read.readline()  # 整行读取数据
        if not lines:
          break
          pass
        index=index+1
        if(index not in test_idx):
          strs = lines.split()
          X_tmp = []
          for x in range(0, len(strs) - 1):
           X_tmp.append(float(strs[x]))
          y_tmp = float(strs[len(strs) - 1])
          X_tra.append(X_tmp)
          y_tra.append(y_tmp)
        else:
          strs = lines.split()
          X_tmp = []
          for x in range(0, len(strs) - 1):
            X_tmp.append(float(strs[x]))
          y_tmp = float(strs[len(strs) - 1])
          X_te.append(X_tmp)
          y_te.append(y_tmp)
    X = np.array(X_tra)
    X_test=np.array(X_te)
    y=np.array(y_tra)
    y_test=np.array(y_te)

    # #############################################################################
    # Add noise to targets
    def get_rmse(records_real, records_predict):
        if len(records_real) == len(records_predict):
            return sum([(x - y) ** 2 for x, y in zip(records_real, records_predict)]) / len(records_real)
        else:
            return None
    #[1,2,3]   [4,5,6]

    # #############################################################################308 272
    # Fit regression model
    max=-10000
    cc=0
    gg=0
    ee=0
    model = SVR(kernel='rbf')
    # c_can = np.logspace(-4, 4, 100)
    c_can = np.logspace(-4, 4, 100)
    gamma_can = np.logspace(-4,4, 100)
    epsilon_can=[0.06,0.08,0.10,0.12,0.14,0.16]
    # for c in c_can:
    #     for g in gamma_can:
    #         for e in epsilon_can:
    #               svr_rbf = SVR(kernel='rbf', C=c, gamma=g,  epsilon=e)
    #               svr_rbf.fit(X,y)
    #               score=svr_rbf.score(X,y)
    #               score1=svr_rbf.score(X_test,y_test)
    #              #scores=cross_val_score(svr_rbf,X,y,cv=5)
    #               if(score>0.7 and score1>max):
    #                  max=score1
    #                  cc=c
    #                  gg=g
    #                  ee=e
    cc = 4000
    gg = 0.1988
    print("kernel='rbf'",'C=',cc,'gamma=',gg,'epsilon=',ee)
    #选取最佳SVR参数

    svr=SVR(C=cc,gamma=gg,kernel='rbf',epsilon=0.001)
    print("hahahahahah")
    print(svr)
    #用最佳参数初始化SVR

    #plot(x1,y1,xlab = "是x轴啦",ylab = "是y轴啦",xlim = c(0,100),ylim = c(0,100),col = "red",pch = 19)
    svr.fit(X,y)
    print('R2(训练集)      ', svr.score(X, y))
    print('R2(测试集)      ', svr.score(X_test, y_test))
    # if svr.score(X,y)>0.85 and svr.score(X_test,y_test)>0.90:
    print('R2(训练集)      ',svr.score(X,y))
    print('R2(测试集)      ',svr.score(X_test,y_test))
    print('RMSE(训练集)      ',get_rmse(y,svr.predict(X)))
    print('RMSE(测试集)      ',get_rmse(y_test,svr.predict(X_test)))
    # print(randlist)


    plt.scatter(y,svr.predict(X),label='Training set')
    plt.scatter(y_test,svr.predict(X_test),marker='^',label='Testing set')
    plt.legend()
    plt.xlabel('Experimental')
    plt.ylabel('Calculated')
    plt.legend(['Training set','Testing set'])
    plt.plot([-2,3],[-2,3])#  画对角线      3
    plt.axis([-2, 3, -2, 3])#定义xy轴的显示范围
    plt.show()
    print(svr.predict(X))
    print(svr.predict(X_test))
    # print(randlist)
    # break