import sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.append("..")
from utils import *
from linear_regression import *
from svm import *
from softmax import *
from features import *
from kernel import *

#######################################################################
# 1. Introduction
#######################################################################
# Load MNIST data and plot the first 20 images of the training set.
train_x, train_y, test_x, test_y = get_MNIST_data()
plot_images(train_x[0:20, :])

#######################################################################
# 2. Linear Regression with Closed Form Solution
#######################################################################
# NOTE: Ensure that all functions in linear_regression.py are implemented before running this section.

def run_linear_regression_on_MNIST(lambda_factor=1):
    """
    Trains linear regression on the MNIST dataset, classifies test data, and computes the test error.

    Args:
        lambda_factor (float): Regularization parameter.

    Returns:
        float: The final test error after running linear regression.
    """
    # Reload the data to ensure variables are not altered externally.
    train_x, train_y, test_x, test_y = get_MNIST_data()

    # Add a bias term to the feature set.
    train_x_bias = np.hstack([np.ones([train_x.shape[0], 1]), train_x])
    test_x_bias = np.hstack([np.ones([test_x.shape[0], 1]), test_x])

    # Compute the model parameters using the closed form solution.
    theta = closed_form(train_x_bias, train_y, lambda_factor)

    # Calculate the test error using the computed parameters.
    test_error = compute_test_error_linear(test_x_bias, test_y, theta)

    return test_error

# Example usage: Print the test error for linear regression with a small regularization factor.
print('Linear Regression test_error =', run_linear_regression_on_MNIST(lambda_factor=0.01))


#######################################################################
# 3. Support Vector Machine
#######################################################################
# Ensure that all functions in svm.py are correctly implemented before running this section.

def run_svm_one_vs_rest_on_MNIST():
    """
    Trains a one-vs-rest SVM on the MNIST dataset, classifies test data, and computes the test error.
    
    Returns:
        float: The test error for the binary SVM.
    """
    # Reload the data to ensure variables are not altered externally.
    train_x, train_y, test_x, test_y = get_MNIST_data()

    # Convert labels: non-zero digits are classified as 1, zero remains 0.
    train_y[train_y != 0] = 1
    test_y[test_y != 0] = 1

    # Train SVM and predict test labels.
    pred_test_y = one_vs_rest_svm(train_x, train_y, test_x)
    test_error = compute_test_error_svm(test_y, pred_test_y)
    return test_error

print('SVM one vs. rest test_error:', run_svm_one_vs_rest_on_MNIST())

def run_multiclass_svm_on_MNIST():
    """
    Trains a multiclass SVM on the MNIST dataset, classifies test data, and computes the test error.
    
    Returns:
        float: The test error for the multiclass SVM.
    """
    # Reload the data to ensure variables are not altered externally.
    train_x, train_y, test_x, test_y = get_MNIST_data()

    # Train multiclass SVM and predict test labels.
    pred_test_y = multi_class_svm(train_x, train_y, test_x)
    test_error = compute_test_error_svm(test_y, pred_test_y)
    return test_error

print('Multiclass SVM test_error:', run_multiclass_svm_on_MNIST())


#######################################################################
# 4. Multinomial (Softmax) Regression and Gradient Descent
#######################################################################
# Ensure the softmax.py module is fully implemented before running this section.

def run_softmax_on_MNIST(temp_parameter=1):
    """
    Trains softmax regression on the MNIST dataset, classifies test data, computes test error, 
    plots the cost function over iterations, and saves the model parameters.

    Args:
        temp_parameter (float): The temperature parameter for softmax regression.

    Returns:
        float: The test error after training.
    """
    # Load the MNIST dataset.
    train_x, train_y, test_x, test_y = get_MNIST_data()

    # Train the softmax regression model.
    theta, cost_function_history = softmax_regression(
        train_x, train_y, temp_parameter, alpha=0.3, lambda_factor=1e-4, k=10, num_iterations=150
    )

    # Plot the cost function history to visualize convergence.
    plot_cost_function_over_time(cost_function_history)

    # Compute the test error using the trained model.
    test_error = compute_test_error(test_x, test_y, theta, temp_parameter)

    # Save the trained model parameters to a file.
    write_pickle_data(theta, "./theta.pkl.gz")

    return test_error

# Print test error for default temperature parameter.
print('softmax test_error=', run_softmax_on_MNIST(temp_parameter=1))

# Evaluate the model with different temperature parameters and print the results.
temp_parameters = [0.5, 1.0, 2.0]
for temp in temp_parameters:
    print(f'softmax test_error at temp={temp}:', run_softmax_on_MNIST(temp_parameter=temp))
