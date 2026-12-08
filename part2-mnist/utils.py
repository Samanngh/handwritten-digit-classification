from pathlib import Path


##### 1 utils.py:

import pickle, gzip, numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import math
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import math
import os
import pickle
import gzip





def plot_images(X):
    X = np.asarray(X)
    if X.ndim == 1:
        X = np.array([X])
    num_images = X.shape[0]
    num_rows = math.floor(math.sqrt(num_images))
    num_cols = math.ceil(num_images / num_rows)
    for i in range(num_images):
        reshaped_image = X[i, :].reshape(28, 28)
        plt.subplot(num_rows, num_cols, i + 1)
        plt.imshow(reshaped_image, cmap=cm.Greys_r)
        plt.axis('off')
    plt.show()

def pick_examples_of(X, Y, labels, total_count):
    bool_arr = None
    for label in labels:
        bool_arr_for_label = (Y == label)
        if bool_arr is None:
            bool_arr = bool_arr_for_label
        else:
            bool_arr |= bool_arr_for_label
    filtered_x = X[bool_arr]
    filtered_y = Y[bool_arr]
    return (filtered_x[:total_count], filtered_y[:total_count])

def extract_training_and_test_examples_with_labels(train_x, train_y, test_x, test_y, labels, training_count, test_count):
    filtered_train_x, filtered_train_y = pick_examples_of(train_x, train_y, labels, training_count)
    filtered_test_x, filtered_test_y = pick_examples_of(test_x, test_y, labels, test_count)
    return (filtered_train_x, filtered_train_y, filtered_test_x, filtered_test_y)

def write_pickle_data(data, file_name):
    with gzip.open(file_name, 'wb') as f:
        pickle.dump(data, f)

def read_pickle_data(file_name):
    if not os.path.exists(file_name):
        raise FileNotFoundError(f"Dataset file not found: {file_name}")
    
    with gzip.open(file_name, 'rb') as f:
        data = pickle.load(f, encoding='latin1')  # If errors occur, try encoding='bytes'
    
    return data



def get_MNIST_data():
    file_path = Path(__file__).resolve().parents[1] / "Datasets" / "mnist.pkl.gz"
    train_set, valid_set, test_set = read_pickle_data(file_path)

    print("📊 Merging training and validation sets...")
    train_x, train_y = train_set
    valid_x, valid_y = valid_set
    train_x = np.vstack((train_x, valid_x))
    train_y = np.append(train_y, valid_y)
    
    test_x, test_y = test_set
    print("✅ MNIST data loaded successfully!")
    
    return (train_x, train_y, test_x, test_y)

def load_train_and_test_pickle(file_name):
    return read_pickle_data(file_name)

# Returns the feature set in a numpy ndarray
def load_CSV(filename):
    return np.asarray(np.loadtxt(open(filename, 'rb'), delimiter=','))






