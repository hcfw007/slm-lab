import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x = torch.arange(0, 12, dtype=torch.float32, device=device).reshape(3, 4)
assert x[0:2, :].shape == (2, 4)
assert x[:, -1].shape == (3,)
assert x[:, -1:].shape == (3, 1)
assert x[1:3, 1:3].shape == (2, 2)

assert x.reshape(2, 6).shape == (2, 6)
assert x.reshape(4, -1).shape == (4, 3)

v = torch.tensor([10, 20, 30], dtype=torch.float32, device=device)
assert v.unsqueeze(0).shape == (1, 3)
assert v.unsqueeze(1).shape == (3, 1)
assert v.unsqueeze(0).squeeze().shape == (3,)

assert x.T.shape == (4, 3)

a = torch.arange(0, 6, dtype=torch.float32, device=device).reshape(2, 3)
b = torch.arange(0, 6, dtype=torch.float32, device=device).reshape(2, 3)
assert (a * b).shape == (2, 3)
assert (a @ b.T).shape == (2, 2)
assert (a.T @ b).shape == (3, 3)

bias = torch.tensor([100., 200., 300., 400.], device=device)
print(x + bias)

y_pred = torch.tensor([[10.], [20.], [30.], [40.]], device=device)
y_true = torch.tensor([10., 20., 30., 40.], device=device)
diff = y_pred - y_true
print(diff)
diff2 = y_pred.squeeze() - y_true
print(diff2)
diff3 = y_pred - y_true.unsqueeze(1)
print(diff3)
