import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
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


#######################################################################
# 6. Changing Labels
#######################################################################
# Function to run Softmax regression on MNIST data where labels are transformed to their modulo 3 value.

def run_softmax_on_MNIST_mod3(temp_parameter=1):
    """
    Trains Softmax regression on the MNIST dataset with digit labels transformed to modulo 3. 
    This function visualizes the cost function over iterations and calculates the test error on the transformed labels.

    Args:
        temp_parameter (float): The temperature parameter for softmax regression.

    Returns:
        float: The test error for mod-3 classification.
    """
    # Load the MNIST dataset.
    train_x, train_y, test_x, test_y = get_MNIST_data()

    # Convert original labels to their mod-3 counterparts.
    train_y_mod3, test_y_mod3 = update_y(train_y, test_y)

    # Train the softmax regression model using mod 3 labels.
    theta, cost_function_history = softmax_regression(
        train_x, train_y_mod3, temp_parameter, alpha=0.3, lambda_factor=1e-4, k=3, num_iterations=150
    )

    # Plot the cost function over time to monitor training progress.
    plot_cost_function_over_time(cost_function_history)

    # Calculate and print the test error for the mod-3 classification.
    test_error_mod3 = compute_test_error(test_x, test_y_mod3, theta, temp_parameter)
    print("Softmax Test Error (mod 3):", test_error_mod3)

    return test_error_mod3

# Example usage: Print the mod 3 test error.
print('softmax test_error (mod 3)=', run_softmax_on_MNIST_mod3(temp_parameter=1))



#######################################################################
# 7. Classification Using Manually Crafted Features
#######################################################################

# Ensure that PCA-related functions in features.py are correctly implemented.

## Dimensionality reduction via PCA for 18 components ##
n_components = 18
train_x, train_y, test_x, test_y = get_MNIST_data()
train_x_centered, feature_means = center_data(train_x)
pcs = principal_components(train_x_centered)
train_pca = project_onto_PC(train_x, pcs, n_components, feature_means)
test_pca = project_onto_PC(test_x, pcs, n_components, feature_means)

# Train softmax regression on PCA-reduced data
theta, cost_function_history = softmax_regression(
    train_pca, train_y, temp_parameter=1, alpha=0.3, lambda_factor=1e-4, k=10, num_iterations=150
)
test_error = compute_test_error(test_pca, test_y, theta, temp_parameter=1)
print('Test error using PCA features:', test_error)


# Visualizations for PCA
plot_PC(train_x[0:100], pcs, train_y[0:100], feature_means)
firstimage_reconstructed = reconstruct_PC(train_pca[0], pcs, n_components, feature_means)
plot_images([firstimage_reconstructed, train_x[0]])

secondimage_reconstructed = reconstruct_PC(train_pca[1], pcs, n_components, feature_means)
plot_images([secondimage_reconstructed, train_x[1]])



## Dimensionality reduction via PCA for cubic features ##
n_components_cubic = 10
train_x_centered_cubic, feature_means_cubic = center_data(train_x)
pcs_cubic = principal_components(train_x_centered_cubic)
train_pca_cubic = project_onto_PC(train_x, pcs_cubic, n_components_cubic, feature_means_cubic)
test_pca_cubic = project_onto_PC(test_x, pcs_cubic, n_components_cubic, feature_means_cubic)

# Apply cubic transformation
train_cubic = cubic_features(train_pca_cubic)
test_cubic = cubic_features(test_pca_cubic)

# Train softmax regression on cubic-transformed PCA data
theta_cubic, cost_function_history_cubic = softmax_regression(
    train_cubic, train_y, temp_parameter=1, alpha=0.3, lambda_factor=1e-4, k=10, num_iterations=150
)
test_error_cubic = compute_test_error(test_cubic, test_y, theta_cubic, temp_parameter=1)
print('Test error using cubic PCA features:', test_error_cubic)

# SVMs using sklearn for comparison on PCA-transformed data
pca = PCA(n_components=10)
train_pca_svm = pca.fit_transform(train_x)
test_pca_svm = pca.transform(test_x)

# Train and evaluate a cubic polynomial SVM
svm_cubic = SVC(kernel='poly', degree=3, random_state=0)
svm_cubic.fit(train_pca_svm, train_y)
predicted_test_y_cubic = svm_cubic.predict(test_pca_svm)
error_rate_cubic = 1 - accuracy_score(test_y, predicted_test_y_cubic)
print("Error rate for cubic polynomial SVM:", error_rate_cubic)

# Train and evaluate an RBF SVM
svm_rbf = SVC(kernel='rbf', random_state=0)
svm_rbf.fit(train_pca_svm, train_y)
predicted_test_y_rbf = svm_rbf.predict(test_pca_svm)
error_rate_rbf = 1 - accuracy_score(test_y, predicted_test_y_rbf)
print("Error rate for RBF SVM:", error_rate_rbf)



