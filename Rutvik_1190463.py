#!/usr/bin/env python
# coding: utf-8

# In[1]:


from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from sklearn import model_selection
from sklearn import preprocessing
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense,LSTM
from tensorflow.keras import Sequential,Model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn import metrics
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split


# In[2]:


base_dir = "C:\\Users\\rutvi\\Downloads\\ZBH.csv"


# In[3]:


df = pd.read_csv(base_dir)
df.head(10)


# In[4]:


data = df.filter(['Close'])
dataset = np.array(data)

# Get total rows to train
train_length = int(np.ceil( len(dataset) * .80 ))
train_length


# In[5]:


df['Close'].plot(figsize=(10, 7))
plt.title("Stock Price", fontsize=17)
plt.ylabel('Price', fontsize=14)
plt.xlabel('Time', fontsize=14)
plt.grid(which="major", color='k', linestyle='-.', linewidth=0.5)
plt.show()


# In[6]:


#Apply normalization on dataset (compare both standardscaler and minmaxscaler and select efficiet method according to dataset.)
scaler = StandardScaler()
scaled_data = scaler.fit_transform(dataset)
scaled_data


# In[7]:


train_data = scaled_data[0:int(train_length), :]

# Split the data into train_X and train_Y data sets
train_X = []
train_Y = []

for i in range(250, len(train_data)):
    train_X.append(train_data[i-250:i, 0])
    train_Y.append(train_data[i, 0])
        
# Convert the train_X and train_Y to numpy arrays 
train_X, train_Y = np.array(train_X), np.array(train_Y)
a,b = train_X.shape
train_X = np.reshape(train_X, (a, b, 1))


# In[8]:


# Create the LSTM model
a,b,c = train_X.shape

model = Sequential()
model.add(LSTM(128, return_sequences=True, input_shape= (b, 1)))
model.add(LSTM(32, return_sequences=False))
model.add(Dense(15))
model.add(Dense(1))

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')

# Train the model
model.fit(train_X, train_Y, batch_size=1, epochs=10)


# In[9]:


model.summary()


# In[10]:


test_data = scaled_data[train_length - 250: , :]
test_X = []
test_Y = dataset[train_length:, :]
for i in range(250, len(test_data)):
    test_X.append(test_data[i-250:i, 0])
    
# Convert the data to a numpy array
test_X = np.array(test_X)
a,b = test_X.shape
# Reshape the data
test_X = np.reshape(test_X, (a, b, 1 ))

# predictions
predictions = model.predict(test_X)
predictions = scaler.inverse_transform(predictions)

# Get the root mean squared error
rmse = np.sqrt(np.mean(((predictions - test_Y) ** 2)))
rmse


# In[11]:


train = data[:train_length]
get_it = data[train_length:]
get_it['Predictions'] = predictions
# Visualize the data
plt.figure(figsize=(16,6))
plt.title('Model')
plt.xlabel('Date', fontsize=18)
plt.ylabel('Close Price', fontsize=18)
plt.plot(train['Close'])
plt.plot(get_it[['Close', 'Predictions']])
plt.legend(['Train', 'Val', 'Predictions'], loc='lower right')
plt.show()


# In[12]:


get_it

