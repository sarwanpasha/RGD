import torchvision, numpy as np, os, sys
D = sys.argv[1]; os.makedirs(D, exist_ok=True)
torchvision.datasets.CIFAR10(D, train=True, download=True); torchvision.datasets.CIFAR10(D, train=False, download=True)
m = torchvision.datasets.MNIST(D, train=True, download=True)
X = m.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0; y = m.targets.numpy()
rng = np.random.default_rng(0); idx = rng.choice(len(y), 3000, replace=False)
Xs = X[idx]; Xs = Xs - Xs.mean(0); np.savez(f"{D}/mnist_small.npz", X=Xs.astype(np.float32), y=y[idx]); print("ok", Xs.shape)
