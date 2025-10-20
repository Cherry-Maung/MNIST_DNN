import numpy as np
from matplotlib import pyplot as plt
# matplotlib inline
import time

# Train file into train list
train_file = open("train.csv", "r")
train_list = train_file.readlines()
train_file.close()
print(len(train_list))
print(train_list[100])

# Separate label & image of train data
values = train_list[100].split(",")
image_array = np.asarray(values[1:]).reshape((28, 28))
image_array = image_array.astype(float)

print(image_array)
plt.figure(figsize=(5,5))
plt.imshow(image_array, cmap="gray", interpolation="none")
plt.show()

# Test file into test list
test_file = open("test.csv", "r")
test_list = test_file.readlines()
test_file.close()
print(len(test_list))

#3
#Dense Neural Network
#Dense Neural Network
#Dense Neural Network
class DNN:
    def __init__(self, sizes=[784, 128, 64, 10], epochs=3, lr=0.001):
        self.sizes = sizes
        self.epochs = epochs
        self.lr = lr

        #Creating Neurons/ Nodes
        input_layer = sizes[0]
        hidden_1 = sizes[1]
        hidden_2 = sizes[2]
        output_layer = sizes[3]

        self.params = {
            'W1':np.random.randn(hidden_1, input_layer) * np.sqrt(1./ hidden_1), # 128x784
            'W2': np.random.randn(hidden_2, hidden_1) * np.sqrt(1./ hidden_2), #64x128
            'W3': np.random.randn(output_layer, hidden_2) * np.sqrt(1./ output_layer) #10x64
        }

    def sigmoid(self, x, derivative=False):
        if derivative:
            return (np.exp(-x))/((np.exp(-x)+1)**2)
        return 1/(1+np.exp(-x))

    def softmax(self, x, derivative=False):
        exps = np.exp(x-x.max())
        if derivative:
            return exps/np.sum(exps, axis=0) * (1-exps/np.sum(exps,axis=0))
        return exps/np.sum(exps,axis=0)


    def forward_pass(self, x_train):
        params = self.params

        params['A0'] = x_train #784x1

        #input layer to hidden_1
        params['Z1'] = np.dot(params['W1'], params['A0']) #128x1
        params['A1'] = self.sigmoid(params['Z1']) #Activation Function (sigmoid function or time series) without AF, network lenear combination, not working

        # hidden_1 to hidden_2
        params['Z2'] = np.dot(params['W2'], params['A1'])  # 128x1
        params['A2'] = self.sigmoid(params['Z2']) #Sigmoid Function

        # hidden_2 to output_layer
        params['Z3'] = np.dot(params['W3'], params['A2'])  # 128x1
        params['A3'] = self.softmax(params['Z3'])  # Sigmoid Function

        return params['Z3']


    def backward_pass(self, y_train, output):
        params = self.params

        change_w = {}

        #calculate W3 update
        error = 2*(output-y_train)/output.shape[0] * self.softmax(params['Z3'], derivative=True)
        change_w['W3'] = np.outer(error, params['A2'])

        # calculate W2 update
        error = np.dot(params['W3'].T, error) * self.sigmoid(params['Z2'], derivative=True)
        change_w['W2'] = np.outer(error, params['A1'])

        # calculate W1 update
        error = np.dot(params['W2'].T, error) * self.sigmoid(params['Z1'], derivative=True)
        change_w['W1'] = np.outer(error, params['A0'])

        return change_w

    def update_weights(self, change_w):
        for key, val in change_w.items():
            self.params[key] -= self.lr * val # W_t+1 = W_t - lr*Delta_W_t

    def compute_accuracy(self, test_data):
        predictions = []
        for x in test_data:
            values = x.split(",")
            inputs = np.asarray(values[1:])
            inputs = ((inputs.astype(float))/255.0 * 0.99) + 0.01
            targets = np.zeros(10) + 0.01
            targets[int(values[0])] = 0.99
            output = self.forward_pass(inputs)
            pred = np.argmax(output)
            predictions.append(pred==np.argmax(targets))

        return np.mean(predictions)

    def predict(self, img):
        prediction = []
        for x in img:
            val = x.split(",")
            ipt = (np.asfarray(val[1:]) / 255.0 * 0.99) + 0.01
            tg = np.zeros(10) + 0.01
            tg[int(val[0])] = 0.99
            otpt = self.forward_pass(ipt)
            pred1 = np.argmax(otpt)
            prediction.append(pred1 == np.argmax(tg))
        return prediction

#Training & Labeling
    def train(self, train_list, test_list):

        for i in range(self.epochs):
            start_time = time.time()
            for x in train_list:
                values = x.split(",")
                inputs = np.asarray(values[1:])
                inputs = (inputs.astype(float)/255.0 * 0.99)+ 0.01
                targets = np.zeros(10) + 0.01
                targets[int(values[0])] = 0.99
                output = self.forward_pass(inputs)
                change_w = self.backward_pass(targets,output)
                self.update_weights(change_w)

            accuracy = self.compute_accuracy(test_list)
            print('Epoch: {0}, Time Spent: {1:.02f}s, Accuracy: {2:.2f}%'.format(i+1,time.time()-start_time, accuracy*100))

dnn = DNN(sizes=[784,128,64,10], epochs=6, lr=0.001)
dnn.train(train_list, test_list)
print("Done")


