import torch

print(f"version: {torch.__version__}")
print(f"cuda available: {torch.cuda.is_available()}")
print(f"cuda version: {torch.version.cuda}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

burger_price = 5.99
chip_price = 2.49
ice_cream_price = 3.99

combos = torch.tensor(
  [
    [1, 1, 1],
    [2, 2, 0],
    [2, 2, 2]
  ],
  dtype=torch.float32,
  device=device,
)

price = torch.tensor([burger_price, chip_price, ice_cream_price], dtype=torch.float32, device=device)

combo_prices = combos @ price

print(f"comboPrices: {combo_prices}")
print(combos.shape, price.shape, combo_prices.shape)