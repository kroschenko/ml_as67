
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import random

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

a = 0.1
b = 0.1
c = 0.05
d = 0.1

n_inputs = 6
n_hidden = 2

epochs = 2000
learning_rates = [0.001, 0.005, 0.01, 0.05, 0.1]

x = np.linspace(0, 20, 200)
y = a * np.cos(b * x) + c * np.sin(d * x)

X = []
Y = []

for i in range(n_inputs, len(y)):
    X.append(y[i - n_inputs:i])
    Y.append(y[i])

X = np.array(X)
Y = np.array(Y)

split = int(len(X) * 0.7)

X_train = X[:split]
Y_train = Y[:split]

X_test = X[split:]
Y_test = Y[split:]

scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

Y_train_scaled = scaler_Y.fit_transform(
    Y_train.reshape(-1, 1)
).ravel()

X_train_tensor = torch.FloatTensor(X_train_scaled)
X_test_tensor = torch.FloatTensor(X_test_scaled)

Y_train_tensor = torch.FloatTensor(
    Y_train_scaled.reshape(-1, 1)
)


class ElmanRNN(nn.Module):
    def __init__(self):
        super(ElmanRNN, self).__init__()

        self.input_layer = nn.Linear(n_inputs, n_hidden)
        self.recurrent_layer = nn.Linear(
            n_hidden, n_hidden, bias=False
        )
        self.output_layer = nn.Linear(n_hidden, 1)

    def forward(self, x, hidden=None):
        if hidden is None:
            hidden = torch.zeros(
                n_hidden,
                dtype=x.dtype,
                device=x.device
            )

        outputs = []

        for i in range(len(x)):
            hidden = torch.sigmoid(
                self.input_layer(x[i])
                + self.recurrent_layer(hidden)
            )

            output = self.output_layer(hidden)
            outputs.append(output)

        return torch.stack(outputs), hidden


def train_model(learning_rate):
    torch.manual_seed(42)

    model = ElmanRNN()
    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    loss_history = []

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        predictions, _ = model(X_train_tensor)
        loss = criterion(predictions, Y_train_tensor)

        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())

    return model, loss_history


best_rate = learning_rates[0]
best_error = float("inf")
best_model = None
best_loss_history = None

for rate in learning_rates:
    model, loss_history = train_model(rate)

    if loss_history[-1] < best_error:
        best_error = loss_history[-1]
        best_rate = rate
        best_model = model
        best_loss_history = loss_history

model = best_model
loss_history = best_loss_history

model.eval()

with torch.no_grad():
    train_pred_scaled, hidden = model(X_train_tensor)
    test_pred_scaled, hidden = model(X_test_tensor, hidden)

train_pred_scaled = train_pred_scaled.numpy().ravel()
test_pred_scaled = test_pred_scaled.numpy().ravel()

train_pred = scaler_Y.inverse_transform(
    train_pred_scaled.reshape(-1, 1)
).ravel()

test_pred = scaler_Y.inverse_transform(
    test_pred_scaled.reshape(-1, 1)
).ravel()

train_error = np.abs(Y_train - train_pred)
test_error = np.abs(Y_test - test_pred)

training_results = pd.DataFrame({
    "Эталонное значение": Y_train,
    "Полученное значение": train_pred,
    "Отклонение": train_error
})

forecast_results = pd.DataFrame({
    "Эталонное значение": Y_test,
    "Полученное значение": test_pred,
    "Отклонение": test_error
})

print("РЕЗУЛЬТАТЫ ОБУЧЕНИЯ")
print(training_results.to_string(
    index=False,
    float_format=lambda v: f"{v:.6f}"
))

print("\nРЕЗУЛЬТАТЫ ПРОГНОЗИРОВАНИЯ")
print(forecast_results.to_string(
    index=False,
    float_format=lambda v: f"{v:.6f}"
))

print("Количество исходных точек:", len(y))
print("Количество входов:", n_inputs)
print("Количество скрытых нейронов:", n_hidden)
print("Количество эпох:", epochs)
print("Оптимальная скорость обучения:", best_rate)

print("\nСРЕДНЕКВАДРАТИЧНАЯ ОШИБКА")
print("Обучение:", mean_squared_error(Y_train, train_pred))
print("Прогнозирование:", mean_squared_error(Y_test, test_pred))

training_results.to_csv(
    "training_results.csv",
    index=False,
    sep=";",
    decimal=","
)

forecast_results.to_csv(
    "forecast_results.csv",
    index=False,
    sep=";",
    decimal=","
)

plt.figure(figsize=(10, 5))
plt.plot(Y_train, label="Эталонная функция")
plt.plot(train_pred, label="Прогноз ИНС")
plt.title("Прогнозируемая функция на участке обучения")
plt.xlabel("Номер наблюдения")
plt.ylabel("Значение функции")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("training_graph.png")
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(best_loss_history)
plt.title("Изменение ошибки в процессе обучения")
plt.xlabel("Итерация")
plt.ylabel("Ошибка")
plt.grid()
plt.tight_layout()
plt.savefig("error_graph.png")
plt.show()
