import numpy as np
from sklearn.svm import LinearSVC

def one_vs_rest_svm(train_x, train_y, test_x):
    """
    Trains a linear SVM for binary classification using a one-vs-rest strategy.

    Args:
        train_x (numpy.ndarray): Training data features, shape (n_samples, n_features).
        train_y (numpy.ndarray): Training data labels, binary (0 or 1), shape (n_samples,).
        test_x (numpy.ndarray): Test data features, shape (m_samples, n_features).

    Returns:
        numpy.ndarray: Predicted labels for the test data, shape (m_samples,).
    """
    # Create an instance of the LinearSVC with specified regularization parameter and random state
    clf = LinearSVC(C=0.1, random_state=0, max_iter=1000)

    # Fit the model on the training data
    clf.fit(train_x, train_y)

    # Predict the labels on the test data
    pred_test_y = clf.predict(test_x)
    
    return pred_test_y

def multi_class_svm(train_x, train_y, test_x):
    """
    Trains a multiclass SVM using a one-vs-rest strategy for linear classification.

    Args:
        train_x (numpy.ndarray): Training data features, shape (n_samples, n_features).
        train_y (numpy.ndarray): Training data labels, integers representing classes, shape (n_samples,).
        test_x (numpy.ndarray): Test data features, shape (m_samples, n_features).

    Returns:
        numpy.ndarray: Predicted labels for the test data, shape (m_samples,).
    """
    # Initialize the LinearSVC with a regularization parameter, ensuring consistency with one_vs_rest
    clf = LinearSVC(C=0.1, random_state=0, max_iter=1000)

    # Fit the classifier on the training data
    clf.fit(train_x, train_y)

    # Predict labels for the test data
    pred_test_y = clf.predict(test_x)

    return pred_test_y

def compute_test_error_svm(test_y, pred_test_y):
    """
    Computes the error rate for SVM predictions.

    Args:
        test_y (numpy.ndarray): True labels for the test data, shape (m_samples,).
        pred_test_y (numpy.ndarray): Predicted labels for the test data, shape (m_samples,).

    Returns:
        float: Proportion of incorrect predictions.
    """
    return 1 - np.mean(pred_test_y == test_y)
