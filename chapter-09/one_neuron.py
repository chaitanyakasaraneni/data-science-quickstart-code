"""Chapter 9: accompanies the "one neuron" worked example."""

import numpy as np


def relu(z):
    return np.maximum(0, z)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def tanh(z):
    return np.tanh(z)


x = np.array([2.0, 1.0, 3.0])   # inputs
w = np.array([0.5, -1.0, 0.2])  # weights
b = 0.1                         # bias

# Weighted sum: multiply each input by its weight, add them up, add the bias
z = np.dot(w, x) + b

print(f"z       = {z:.3f}")
print(f"ReLU    = {relu(z):.3f}")
print(f"sigmoid = {sigmoid(z):.3f}")
print(f"tanh    = {tanh(z):.3f}")
