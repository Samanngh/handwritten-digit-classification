import numpy as np

def polynomial_kernel(X, Y, c, p):
    """
    Compute the polynomial kernel between two matrices X and Y:
        K(x, y) = (<x, y> + c)^p
    for each pair of rows x in X and y in Y.

    Args:
        X (numpy.ndarray): Data matrix X (n_samples, n_features).
        Y (numpy.ndarray): Data matrix Y (m_samples, n_features).
        c (float): Coefficient for the polynomial kernel.
        p (int): Degree of the polynomial.

    Returns:
        numpy.ndarray: Kernel matrix (n_samples, m_samples).
    """
    dot_product = np.dot(X, Y.T)
    kernel_matrix = (dot_product + c) ** p
    return kernel_matrix

def rbf_kernel(X, Y, gamma):
    """
    Compute the Gaussian RBF (Radial Basis Function) kernel between two matrices X and Y:
        K(x, y) = exp(-gamma * ||x - y||^2)
    for each pair of rows x in X and y in Y.

    Args:
        X (numpy.ndarray): Data matrix X (n_samples, n_features).
        Y (numpy.ndarray): Data matrix Y (m_samples, n_features).
        gamma (float): Gamma parameter of the RBF kernel.

    Returns:
        numpy.ndarray: Kernel matrix (n_samples, m_samples).
    """
    # Calculate the squared Euclidean distance between each pair of rows in X and Y
    # Using the identity ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a.b
    X_norm = np.sum(X**2, axis=1).reshape(-1, 1)
    Y_norm = np.sum(Y**2, axis=1).reshape(1, -1)
    squared_distances = X_norm + Y_norm - 2 * np.dot(X, Y.T)

    # Apply the Gaussian RBF formula
    kernel_matrix = np.exp(-gamma * squared_distances)
    return kernel_matrix
