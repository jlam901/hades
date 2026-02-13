import numpy as np
from torchvision import datasets, transforms

# Choose dataset: MNIST or FashionMNIST
dataset = datasets.MNIST(root="data", download=True, train=True, transform=transforms.ToTensor())

N = 10000  # how many samples to export
X = dataset.data[:N].reshape(N, -1).numpy().astype(np.float32) / 255.0

np.savetxt("data/mnist_flat.txt", X)
print("Saved data/mnist_flat.txt", X.shape)

# Choose dataset: MNIST or FashionMNIST
dataset = datasets.FashionMNIST(root="data", download=True, train=True, transform=transforms.ToTensor())

N = 10000  # how many samples to export
X = dataset.data[:N].reshape(N, -1).numpy().astype(np.float32) / 255.0

np.savetxt("data/fashion_mnist_flat.txt", X)
print("Saved data/fashion_mnist_flat.txt", X.shape)
