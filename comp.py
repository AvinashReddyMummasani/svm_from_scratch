import numpy as np
import  matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from svm import SVM

from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

#dataset creation

df=pd.read_csv('diabetes.csv')
X=df.iloc[:,:-1].values
y=df.iloc[:,-1].values

sc=StandardScaler()
X=sc.fit_transform(X)

X_train,X_test,y_train,y_test=train_test_split(X,y,train_size=0.8,random_state=42)

#model
svm=SVM(max_iter=20000,learning_rate=0.0001,c=10)
svm.fit(X_train,y_train)
y_pred=svm.predict(X_test).ravel()
y_pred=np.where(y_pred>=0.5,1,0)
print("accuracy :",accuracy_score(y_test,y_pred))

#boundary
# xx=np.linspace(X.min()-1,X.max()+1,100)
# yy=(-b[0][0]-m[0][0]*xx)/(m[0][1])
# yy1=(1-b[0][0]-m[0][0]*xx)/(m[0][1])
# yy2=(-1-b[0][0]-m[0][0]*xx)/(m[0][1])
# plt.plot(xx,yy,c='red')
# plt.plot(xx,yy1,c='green')
# plt.plot(xx,yy2,c='green')
# plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k")
# plt.title("SVM")
# plt.xlabel("x1")
# plt.ylabel("x2")
# plt.show()
