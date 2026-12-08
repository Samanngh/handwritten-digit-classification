

##### 4 softmax.py:

import sys
sys.path.append("..")
import utils
from utils import *
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sparse


def augment_feature_vector(X):
    """
    Adds the x[i][0] = 1 feature for each data point x[i].

    Args:
        X - a NumPy matrix of n data points, each with d - 1 features

    Returns: X_augment, an (n, d) NumPy array with the added feature for each datapoint
    """
    column_of_ones = np.zeros([len(X), 1]) + 1
    return np.hstack((column_of_ones, X))

def compute_probabilities(X, theta, temp_parameter):
    """
    Computes, for each datapoint X[i], the probability that X[i] is labeled as j
    for j = 0, 1, ..., k-1

    Args:
        X - (n, d) NumPy array (n datapoints each with d features)
        theta - (k, d) NumPy array, where row j represents the parameters of our model for label j
        temp_parameter - the temperature parameter of softmax function (scalar)
    Returns:
        H - (k, n) NumPy array, where each entry H[j][i] is the probability that X[i] is labeled as j
    """
    #YOUR CODE HERE

    # Compute the class scores: θX / T
    scores = np.dot(theta, X.T) / temp_parameter  # Shape: (k, n)

    # Apply numerical stability trick: subtract max value from each column
    scores -= np.max(scores, axis=0)  # Prevents overflow issues

    # Compute exponentials of the adjusted scores
    exp_scores = np.exp(scores)  # Shape: (k, n)

    # Compute the sum of exponentials for each example
    sum_exp_scores = np.sum(exp_scores, axis=0)  # Shape: (n,)

    # Compute softmax probabilities (normalize across classes)
    H = exp_scores / sum_exp_scores  # Broadcasting: (k, n) / (n,)

    return H


def compute_cost_function(X, Y, theta, lambda_factor, temp_parameter):

    """
    Computes the total cost over every datapoint.

    Args:
        X - (n, d) NumPy array (n datapoints each with d features)
        Y - (n, ) NumPy array containing the labels (a number from 0-9) for each
            data point
        theta - (k, d) NumPy array, where row j represents the parameters of our
                model for label j
        lambda_factor - the regularization constant (scalar)
        temp_parameter - the temperature parameter of softmax function (scalar)

    Returns
        c - the cost value (scalar)
    """
    #YOUR CODE HERE

    # Number of samples
    n = X.shape[0]

    # Compute probability matrix using softmax function
    probabilities = compute_probabilities(X, theta, temp_parameter)  # Shape: (k, n)

    # Extract probabilities assigned to correct class (P(Y = y_i | X))
    correct_class_probs = probabilities[Y, np.arange(n)]  # Picks the correct class probability for each example

    # Avoid log(0) by ensuring correct_class_probs are strictly positive
    correct_class_probs = np.clip(correct_class_probs, 1e-15, 1.0)

    # Compute cross-entropy loss
    log_likelihoods = -np.log(correct_class_probs)
    cross_entropy_loss = np.sum(log_likelihoods) / n  # Average loss

    # Compute L2 regularization term
    regularization_term = (lambda_factor / 2) * np.sum(np.square(theta))

    # Compute total cost
    cost = cross_entropy_loss + regularization_term

    return cost


def run_gradient_descent_iteration(X, Y, theta, alpha, lambda_factor, temp_parameter):
    """
    Runs one step of batch gradient descent

    Args:
        X - (n, d) NumPy array (n datapoints each with d features)
        Y - (n, ) NumPy array containing the labels (a number from 0-9) for each
            data point
        theta - (k, d) NumPy array, where row j represents the parameters of our
                model for label j
        alpha - the learning rate (scalar)
        lambda_factor - the regularization constant (scalar)
        temp_parameter - the temperature parameter of softmax function (scalar)

    Returns:
        theta - (k, d) NumPy array that is the final value of parameters theta
    """
    #YOUR CODE HERE

    # Number of training samples (n) and number of classes (k)
    n, d = X.shape
    k = theta.shape[0]

    # Compute softmax probabilities (k, n) matrix
    probabilities = compute_probabilities(X, theta, temp_parameter)

    # Create sparse matrix M using one-hot encoding
    M = sparse.coo_matrix(([1] * n, (Y, np.arange(n))), shape=(k, n)).toarray()

    # Compute gradient: (-1 / (n * temp_parameter)) * (M - probabilities) @ X + lambda * theta
    gradient = (-1 / (n * temp_parameter)) * np.dot((M - probabilities), X) + lambda_factor * theta

    # Update theta using gradient descent
    theta -= alpha * gradient

    return theta


def update_y(train_y, test_y):
    """
    Changes the old digit labels for the training and test set for the new (mod 3)
    labels.

    Args:
        train_y - (n, ) NumPy array containing the labels (a number between 0-9)
                 for each datapoint in the training set
        test_y - (n, ) NumPy array containing the labels (a number between 0-9)
                for each datapoint in the test set

    Returns:
        train_y_mod3 - (n, ) NumPy array containing the new labels (a number between 0-2)
                     for each datapoint in the training set
        test_y_mod3 - (n, ) NumPy array containing the new labels (a number between 0-2)
                    for each datapoint in the test set
    """
    #YOUR CODE HERE


    # Apply mod 3 to all labels
    train_y_mod3 = train_y % 3
    test_y_mod3 = test_y % 3
    
    return train_y_mod3, test_y_mod3


def compute_test_error_mod3(X, Y, theta, temp_parameter):
    """
    Returns the error of these new labels when the classifier predicts the digit. (mod 3)

    Args:
        X - (n, d - 1) NumPy array (n datapoints each with d - 1 features)
        Y - (n, ) NumPy array containing the labels (a number from 0-2) for each
            data point
        theta - (k, d) NumPy array, where row j represents the parameters of our
                model for label j
        temp_parameter - the temperature parameter of softmax function (scalar)

    Returns:
        test_error - the error rate of the classifier (scalar)
    """
    #YOUR CODE HERE



    # Compute softmax probabilities and get predicted labels (digits 0-9)
    predicted_labels = get_classification(X, theta, temp_parameter)

    # Convert predictions and true labels to mod 3
    predicted_labels_mod3 = predicted_labels % 3
    Y_mod3 = Y  # Already in mod 3 format

    # Compute classification error (fraction of incorrect predictions)
    test_error = 1 - np.mean(predicted_labels_mod3 == Y_mod3)

    return test_error






def softmax_regression(X, Y, temp_parameter, alpha, lambda_factor, k, num_iterations):
    """
    Runs batch gradient descent for a specified number of iterations on a dataset
    with theta initialized to the all-zeros array. Here, theta is a k by d NumPy array
    where row j represents the parameters of our model for label j for
    j = 0, 1, ..., k-1

    Args:
        X - (n, d - 1) NumPy array (n data points, each with d-1 features)
        Y - (n, ) NumPy array containing the labels (a number from 0-9) for each
            data point
        temp_parameter - the temperature parameter of softmax function (scalar)
        alpha - the learning rate (scalar)
        lambda_factor - the regularization constant (scalar)
        k - the number of labels (scalar)
        num_iterations - the number of iterations to run gradient descent (scalar)

    Returns:
        theta - (k, d) NumPy array that is the final value of parameters theta
        cost_function_progression - a Python list containing the cost calculated at each step of gradient descent
    """
    X = augment_feature_vector(X)
    theta = np.zeros([k, X.shape[1]])
    cost_function_progression = []
    for i in range(num_iterations):
        cost_function_progression.append(compute_cost_function(X, Y, theta, lambda_factor, temp_parameter))
        theta = run_gradient_descent_iteration(X, Y, theta, alpha, lambda_factor, temp_parameter)
    return theta, cost_function_progression

def get_classification(X, theta, temp_parameter):
    """
    Makes predictions by classifying a given dataset

    Args:
        X - (n, d - 1) NumPy array (n data points, each with d - 1 features)
        theta - (k, d) NumPy array where row j represents the parameters of our model for
                label j
        temp_parameter - the temperature parameter of softmax function (scalar)

    Returns:
        Y - (n, ) NumPy array, containing the predicted label (a number between 0-9) for
            each data point
    """
    X = augment_feature_vector(X)
    probabilities = compute_probabilities(X, theta, temp_parameter)
    return np.argmax(probabilities, axis = 0)

def plot_cost_function_over_time(cost_function_history):
    plt.plot(range(len(cost_function_history)), cost_function_history)
    plt.ylabel('Cost Function')
    plt.xlabel('Iteration number')
    plt.show()

def compute_test_error(X, Y, theta, temp_parameter):
    error_count = 0.
    assigned_labels = get_classification(X, theta, temp_parameter)
    return 1 - np.mean(assigned_labels == Y)
