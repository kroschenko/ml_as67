import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, root_mean_squared_error, r2_score

A, B, C, D = 0.1, 0.5, 0.09, 0.5
W, H = 8, 3
EPOCHS = 300
LR = 0.01
TRAIN_SHARE = 0.7


def make_data():
    x = np.arange(0, 60, 0.5)
    y = A * np.cos(B * x) + C * np.sin(D * x)
    X = np.array([y[i:i + W] for i in range(len(y) - W)])
    T = y[W:]
    n_train = int(len(X) * TRAIN_SHARE)
    return x, y, X, T, n_train


class Jordan(nn.Module):
    def __init__(self, n_in, n_hidden):
        super().__init__()
        self.hidden = nn.Linear(n_in + 1, n_hidden)
        self.act = nn.Sigmoid()
        self.out = nn.Linear(n_hidden, 1)

    def step(self, x, ctx):
        h = self.act(self.hidden(torch.cat([x, ctx], dim=1)))
        return self.out(h)

    def forward(self, X, ctx=None):
        if ctx is None:
            ctx = torch.zeros(1, 1)
        outs = []
        for t in range(X.shape[0]):
            ctx = self.step(X[t:t + 1], ctx)
            outs.append(ctx)
        return torch.cat(outs, dim=0), ctx

def train_model(Xtr, Ttr):
    torch.manual_seed(42)
    model = Jordan(W, H)
    loss_fn = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    Tt = torch.tensor(Ttr, dtype=torch.float32).view(-1, 1)
    losses = []
    for _ in range(EPOCHS):
        pred, _ = model(Xt)
        loss = loss_fn(pred, Tt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, losses

x, y, X, T, n_train = make_data()

model, losses = train_model(X[:n_train], T[:n_train])
losses = np.array(losses)

with torch.no_grad():
    pred, ctx = model(torch.tensor(X[:n_train], dtype=torch.float32))
train_pred = pred.numpy().ravel()
train_ref = T[:n_train]

n_test = len(T) - n_train
window = torch.tensor(X[n_train], dtype=torch.float32).view(1, -1)
test_pred = []
with torch.no_grad():
    for _ in range(n_test):
        ctx = model.step(window, ctx)
        p = ctx.item()
        test_pred.append(p)
        window = torch.cat([window[:, 1:], torch.tensor([[p]], dtype=torch.float32)], dim=1)
test_pred = np.array(test_pred)
test_ref = T[n_train:]

mse_train = mean_squared_error(train_ref, train_pred)
rmse_train = root_mean_squared_error(train_ref, train_pred)
r2_train = r2_score(train_ref, train_pred)

mse_test = mean_squared_error(test_ref, test_pred)
rmse_test = root_mean_squared_error(test_ref, test_pred)
r2_test = r2_score(test_ref, test_pred)

print()
print("Оценка модели по тренировочным данным:")
print("=" * 30)
print(f"MSE : {mse_train:.6e}")
print(f"RMSE: {rmse_train:.6f}")
print(f"R2  : {r2_train:.6f}")
print()
print("Оценка модели по тестовым данным:")
print("=" * 30)
print(f"MSE : {mse_test:.6e}")
print(f"RMSE: {rmse_test:.6f}")
print(f"R2 : {r2_test:.6f}")

tab_train = pd.DataFrame({
    "Эталонное значение": train_ref,
    "Полученное значение": train_pred,
})
tab_train["Отклонение"] = tab_train["Эталонное значение"] - tab_train["Полученное значение"]

tab_test = pd.DataFrame({
    "Эталонное значение": test_ref,
    "Полученное значение": test_pred,
})
tab_test["Отклонение"] = tab_test["Эталонное значение"] - tab_test["Полученное значение"]

print("\nТаблица обучения:\n", tab_train.to_string())
print("\nТаблица прогноза:\n", tab_test.to_string())

plt.figure(figsize=(9, 4))
plt.plot(x[:n_train + W], y[:n_train + W], label="y = a·cos(bx) + c·sin(dx)")
plt.title("Прогнозируемая функция на участке обучения (вариант 5)")
plt.xlabel("x"); plt.ylabel("y"); plt.grid(True); plt.legend()
plt.show()

plt.figure(figsize=(9, 4))
plt.plot(losses)
plt.yscale("log")
plt.title("Изменение ошибки (MSE) в зависимости от итерации")
plt.xlabel("Итерация (эпоха)"); plt.ylabel("MSE"); plt.grid(True)
plt.show()

plt.figure(figsize=(9, 4))
xt = x[W:W + n_train]
xp = x[W + n_train:]
plt.plot(xt, train_ref, label="эталон (обучение)")
plt.plot(xt, train_pred, "--", label="РНС Джордана (обучение)")
plt.plot(xp, test_ref, label="эталон (прогноз)")
plt.plot(xp, test_pred, "--", label="РНС Джордана (прогноз)")
plt.title("Результаты обучения и прогнозирования (РНС Джордана)")
plt.xlabel("x"); plt.ylabel("y"); plt.grid(True); plt.legend()
plt.show()