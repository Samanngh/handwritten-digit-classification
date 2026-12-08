"""Train a small ReLU network using explicit NumPy gradients."""

import numpy as np


def rectified_linear_unit(x):
    return np.maximum(x, 0.0)


def rectified_linear_unit_derivative(x):
    return np.asarray(x) > 0.0


def output_layer_activation(x):
    return x


def output_layer_activation_derivative(x):
    return np.ones_like(x)


class NeuralNetwork:
    def __init__(self):
        self.input_to_hidden_weights = np.ones((3, 2))
        self.hidden_to_output_weights = np.ones((1, 3))
        self.biases = np.zeros(3)
        self.learning_rate = 0.001
        self.epochs_to_train = 10
        self.training_points = [((2, 1), 10), ((3, 3), 21), ((4, 5), 32), ((6, 6), 42)]
        self.testing_points = [(1, 1), (2, 2), (3, 3), (5, 5), (10, 10)]

    def _forward(self, inputs):
        pre_activation = self.input_to_hidden_weights @ inputs + self.biases
        hidden = rectified_linear_unit(pre_activation)
        output = (self.hidden_to_output_weights @ hidden).item()
        return pre_activation, hidden, output_layer_activation(output)

    def train(self, x1, x2, y):
        inputs = np.array([x1, x2], dtype=float)
        pre_activation, hidden, prediction = self._forward(inputs)
        output_error = (prediction - y) * output_layer_activation_derivative(prediction)
        hidden_error = (self.hidden_to_output_weights.ravel() * output_error
                        * rectified_linear_unit_derivative(pre_activation))
        output_gradients = (output_error * hidden)[None, :]
        input_gradients = np.outer(hidden_error, inputs)
        self.biases -= self.learning_rate * hidden_error
        self.hidden_to_output_weights -= self.learning_rate * output_gradients
        self.input_to_hidden_weights -= self.learning_rate * input_gradients

    def predict(self, x1, x2):
        return self._forward(np.array([x1, x2], dtype=float))[2]

    def train_neural_network(self):
        for _ in range(self.epochs_to_train):
            for (x1, x2), y in self.training_points:
                self.train(x1, x2, y)

    def test_neural_network(self):
        for x1, x2 in self.testing_points:
            prediction = self.predict(x1, x2)
            print(f"Point {(x1, x2)}  prediction={prediction:.3f}  error={prediction - 7 * x1:+.3f}")


if __name__ == "__main__":
    network = NeuralNetwork()
    network.train_neural_network()
    network.test_neural_network()
