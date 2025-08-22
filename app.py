import numpy as np 
import pandas as pd
pd.reset_option('display.max_rows')
import tensorflow as tf
tf.__version__
dataset = pd.read_csv('train.csv')
dataset = dataset.dropna()
X = dataset.iloc[:,1:-1]
Y = dataset.iloc[:,-1]
print(X)

print(Y)
from sklearn.preprocessing import LabelEncoder
cols_to_encode = ['Gender','Married','Education', 'Self_Employed']
for col in cols_to_encode:
  le = LabelEncoder()
  X[col] = le.fit_transform(X[col])
print(X)
from  sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
Y = le.fit_transform(Y)
print(Y)
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
ct = ColumnTransformer(transformers = [('encoder', OneHotEncoder(),[10])],remainder ='passthrough')
X = np.array(ct.fit_transform(X))
print(X)
from  sklearn.model_selection import train_test_split
X_train, X_test , Y_train, Y_test = train_test_split(X,Y, test_size=0.2,random_state = 0)

print(X_train)
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

import tensorflow as tf

ann = tf.keras.models.Sequential()
ann.add(tf.keras.layers.Dense(units=16 ,activation='relu', input_dim=X_train.shape[1]))
ann.add(tf.keras.layers.Dense(units=8 ,activation='relu'))
ann.add(tf.keras.layers.Dense(units=1 ,activation='sigmoid'))

ann.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

ann.fit(X_train, Y_train, batch_size=32, epochs=100)

#Testing 
print(ann.predict(sc.transform([[1,1,1,0,0,4583,1508,128,360,1,1,0,0]])) > 0.5)

Y_pred = ann.predict(X_test)
Y_pred = (Y_pred > 0.5)
print(np.concatenate((Y_pred.reshape(len(Y_pred),1), Y_test.reshape(len(Y_test),1)),1))

from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(Y_test, Y_pred)
print(cm)
accuracy_score(Y_test, Y_pred)
