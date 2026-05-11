#m1*x1+m2*x2+b=0

import numpy as np
class SVM:
    def __init__(self,max_iter=500,c=1,learning_rate=0.1):
        self.max_iter=max_iter
        self.c=c
        self.learning_rate=learning_rate
        self.w=None
        self.b=None
    
    def fit(self,x,y1):
        y=np.where(y1==0,-1,1)
        m=np.random.randn(1,x.shape[1])*0.01
        b=np.zeros((1,1))

        for i in range(self.max_iter):
            p=np.random.randint(0,x.shape[0])
            xp=x[p].reshape(1,-1)
            yp=y[p]
            mar=yp*(np.dot(m,xp.T)+b)[0,0]
            if mar<1:
                m=m-self.learning_rate*(m-self.c*yp*xp)
                b[0,0]=b[0,0]+self.learning_rate*(self.c*yp)
            else:
                m=m-self.learning_rate*m
        self.w=m
        self.b=b
    
    def predict(self,x):
        y_pred=(np.dot(self.w,x.T)+self.b).ravel()
        Y_pred=np.where(y_pred>=0,1,0)
        return y_pred



        


