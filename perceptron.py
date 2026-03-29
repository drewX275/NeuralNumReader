#-------------------------------------------------------------------------
# AUTHOR: Andrew Mazmanian
# FILENAME: perceptron.py
# SPECIFICATION: A program that trains a Perceptron and a Neural Network classifier on the Optical Recognition of Handwritten Digits dataset and finds the highest accuracy for each classifier by varying the learning rate and shuffle parameters.
# FOR: CS 4210- Assignment #3
# TIME SPENT: 4 hours
# SOURCE: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Perceptron.html
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#importing some Python libraries
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier #pip install scikit-learn==0.18.rc2 if needed
import numpy as np
import pandas as pd

n = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
r = [True, False]

df = pd.read_csv('optdigits.tra', sep=',', header=None) #reading the data by using Pandas library

X_training = np.array(df.values)[:,:64] #getting the first 64 fields to form the feature data for training
y_training = np.array(df.values)[:,-1]  #getting the last field to form the class label for training

df = pd.read_csv('optdigits.tes', sep=',', header=None) #reading the data by using Pandas library

X_test = np.array(df.values)[:,:64]    #getting the first 64 fields to form the feature data for test
y_test = np.array(df.values)[:,-1]     #getting the last field to form the class label for test

top_accuracy_perceptron = 0.0
top_accuracy_mlp = 0.0

for i in n: #iterates over n
    for j in r: #iterates over r

        #iterates over both algorithms
        algorithms = ['Perceptron', 'MLP']

        for algorithm in algorithms: #iterates over the algorithms

            #Create a Neural Network classifier
            #if Perceptron then
            #   clf = Perceptron()    #use those hyperparameters: eta0 = learning rate, shuffle = shuffle the training data, max_iter=1000
            #else:
            #   clf = MLPClassifier() #use those hyperparameters: activation='logistic', learning_rate_init = learning rate,
            #                          hidden_layer_sizes = number of neurons in the ith hidden layer - use 1 hidden layer with 25 neurons,
            #                          shuffle = shuffle the training data, max_iter=1000
            if algorithm == 'Perceptron':
                clf = Perceptron(eta0=i, shuffle=j, max_iter=1000)
            else:
                clf = MLPClassifier(activation='logistic', learning_rate_init=i, hidden_layer_sizes=(25,), shuffle=j, max_iter=1000)

            #Fit the Neural Network to the training data
            clf.fit(X_training, y_training)

            #make the classifier prediction for each test sample and start computing its accuracy
            #hint: to iterate over two collections simultaneously with zip() Example:
            #for (x_testSample, y_testSample) in zip(X_test, y_test):
            #to make a prediction do: clf.predict([x_testSample])
            correct_predictions = 0
            for (x_testSample, y_testSample) in zip(X_test, y_test):
                prediction = clf.predict([x_testSample])
                if prediction == y_testSample:
                    correct_predictions += 1
            
            accuracy = clf.score(X_test, y_test) # Calculates accuracy using the Scikit .score() method

            #check if the calculated accuracy is higher than the previously one calculated for each classifier. If so, update the highest accuracy
            #and print it together with the network hyperparameters
            #Example: "Highest Perceptron accuracy so far: 0.88, Parameters: learning rate=0.01, shuffle=True"
            #Example: "Highest MLP accuracy so far: 0.90, Parameters: learning rate=0.02, shuffle=False"
            if algorithm == 'Perceptron':
                if accuracy > top_accuracy_perceptron:
                    top_accuracy_perceptron = accuracy
                    print(f"Highest Perceptron accuracy so far: {top_accuracy_perceptron:.2f}, Parameters: learning rate={i}, shuffle={j}")

            else:
                if accuracy > top_accuracy_mlp:
                    top_accuracy_mlp = accuracy
                    print(f"Highest MLP accuracy so far: {top_accuracy_mlp:.2f}, Parameters: learning rate={i}, shuffle={j}")
