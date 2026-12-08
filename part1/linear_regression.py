import numpy as np

def closed_form(X, Y, lambda_factor):
    """
    Compute the closed-form solution to linear regression with L2 regularization.

    Args:
        X (numpy.ndarray): The input features, with shape (n_samples, n_features).
        Y (numpy.ndarray): The target vector, with shape (n_samples,).
        lambda_factor (float): The regularization parameter.

    Returns:
        numpy.ndarray: The weight vector (theta) calculated using the normal equation.
    """
    # Compute the regularized normal equation components
    XT_X = np.dot(X.T, X)
    lambda_I = lambda_factor * np.eye(X.shape[1])
    XT_X_reg_inv = np.linalg.inv(XT_X + lambda_I)
    XT_Y = np.dot(X.T, Y)

    # Calculate theta using the normal equation
    theta = np.dot(XT_X_reg_inv, XT_Y)
    return theta

def compute_test_error_linear(test_x, Y, theta):
    """
    Calculate the test error for linear regression output.

    Args:
        test_x (numpy.ndarray): Test dataset input features.
        Y (numpy.ndarray): True labels for the test dataset.
        theta (numpy.ndarray): The weight vector from linear regression.

    Returns:
        float: The proportion of incorrectly predicted labels.
    """
    # Predict test labels using the learned weight vector
    test_y_predict = np.round(np.dot(test_x, theta))
    # Ensure predicted labels are within the valid range
    test_y_predict = np.clip(test_y_predict, 0, 9)
    # Calculate the proportion of incorrect predictions
    error_rate = 1 - np.mean(test_y_predict == Y)
    return error_rate
