import numpy as np
import matplotlib.pyplot as plt

def center_data(X):
    """
    Centers the data by subtracting the mean of each feature from all data points.

    Args:
        X (numpy.ndarray): Data matrix (n_samples, n_features).

    Returns:
        numpy.ndarray: Centered data matrix.
        numpy.ndarray: Feature means.
    """
    feature_means = X.mean(axis=0)
    X_centered = X - feature_means
    return X_centered, feature_means

def principal_components(X_centered):
    """
    Computes principal components from centered data.

    Args:
        X_centered (numpy.ndarray): Centered data matrix (n_samples, n_features).

    Returns:
        numpy.ndarray: Matrix of principal components (n_features, n_features).
    """
    scatter_matrix = np.dot(X_centered.T, X_centered)
    _, eigen_vectors = np.linalg.eigh(scatter_matrix)
    components = eigen_vectors[:, ::-1]
    pivots = np.argmax(np.abs(components), axis=0)
    signs = np.sign(components[pivots, np.arange(components.shape[1])])
    return components * signs

def project_onto_PC(X, pcs, n_components, feature_means):
    """
    Projects data onto the first n principal components.

    Args:
        X (numpy.ndarray): Original data matrix (n_samples, n_features).
        pcs (numpy.ndarray): Principal component matrix (n_features, n_features).
        n_components (int): Number of principal components to project onto.
        feature_means (numpy.ndarray): Means of the features (n_features,).

    Returns:
        numpy.ndarray: Data projected onto the first n principal components (n_samples, n_components).
    """
    X_centered = X - feature_means
    return np.dot(X_centered, pcs[:, :n_components])

def reconstruct_PC(x_pca, pcs, n_components, feature_means):
    """
    Reconstructs data from its principal component scores.

    Args:
        x_pca (numpy.ndarray): Data in principal component space (n_samples, n_components).
        pcs (numpy.ndarray): Principal component matrix (n_features, n_features).
        n_components (int): Number of components used.
        feature_means (numpy.ndarray): Means of the features (n_features,).

    Returns:
        numpy.ndarray: Reconstructed data matrix (n_samples, n_features).
    """
    return np.dot(x_pca, pcs[:, :n_components].T) + feature_means

def cubic_features(X):
    """
    Expands a feature set into a cubic polynomial feature space.

    Args:
        X (numpy.ndarray): Original data matrix (n_samples, n_features).

    Returns:
        numpy.ndarray: Data in the cubic feature space.
    """
    n, d = X.shape
    new_d = int((d + 1) * (d + 2) * (d + 3) / 6)
    X_augmented = np.hstack([np.ones((n, 1)), X])
    new_data = np.zeros((n, new_d))
    
    index = 0
    for i in range(d + 1):
        for j in range(i, d + 1):
            for k in range(j, d + 1):
                term = X_augmented[:, i] * X_augmented[:, j] * X_augmented[:, k]
                if i == j == k:
                    new_data[:, index] = term
                elif i == j or j == k or i == k:
                    new_data[:, index] = np.sqrt(3) * term
                else:
                    new_data[:, index] = np.sqrt(6) * term
                index += 1

    return new_data

def plot_PC(X, pcs, labels, feature_means):
    """
    Plots data projected onto the first two principal components and annotates points with labels.

    Args:
        X (numpy.ndarray): Original data matrix (n_samples, n_features).
        pcs (numpy.ndarray): Principal component matrix (n_features, n_features).
        labels (numpy.ndarray): Labels corresponding to each data point (n_samples,).
        feature_means (numpy.ndarray): Means of the features (n_features,).
    """
    pc_data = project_onto_PC(X, pcs, 2, feature_means)
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(pc_data[:, 0], pc_data[:, 1], c=labels, cmap='viridis', edgecolor='k', alpha=0.7)
    plt.colorbar(scatter)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('Data Projected onto First Two Principal Components')
    plt.grid(True)
    plt.show()
