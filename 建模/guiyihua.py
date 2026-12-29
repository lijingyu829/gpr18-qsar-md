from sklearn import preprocessing
import pandas as pd
import numpy as np

data = pd.read_csv('全部描述符不带名字.csv',header=None)
X = pd.DataFrame(data)
Y = np.array(X)
T = np.array([[1., -1., 2.],

              [2., 0., 0.],

              [0., 1., -1.]])

min_max_scaler = preprocessing.MinMaxScaler()

X_minMax = min_max_scaler.fit_transform(Y)

'''
利用pands 写入csv文件
'''
import pandas as pd
import os


path_csv =  r'result_guiyihua.csv'
# 数据初始化成为DataFrame对象
df = pd.DataFrame(X_minMax)
# 将数据写入
df.to_csv(path_csv,index=False,header=None)

print(df)