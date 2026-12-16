
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import random

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

a = 0.1
b = 0.3
c = 0.08
d = 0.3

n_inputs = 10
n_hidden = 4

epochs = 140
learning_rates = [0.001, 0.005, 0.01, 0.05, 0.1]

x = np.arange(0, 40.1, 0.1)
y = a * np.cos(b * x) + c * np.sin(d * x)

X = np.array([
    y[i - n_inputs:i]
    for i in range(n_inputs, len(y))
])

Y = y[n_inputs:]

split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

Y_train = Y[:split]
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


class MultiRecurrentRNN(nn.Module):
    def __init__(self):
        super(MultiRecurrentRNN, self).__init__()

        self.input_layer = nn.Linear(n_inputs, n_hidden)
        self.hidden_recurrent = nn.Linear(
            n_hidden, n_hidden, bias=False
        )
        self.output_recurrent = nn.Linear(
            1, n_hidden, bias=False
        )
        self.output_layer = nn.Linear(n_hidden, 1)

    def forward(self, x, hidden_context=None, output_context=None):
        if hidden_context is None:
            hidden_context = torch.zeros(
                n_hidden,
                dtype=x.dtype,
                device=x.device
            )

        if output_context is None:
            output_context = torch.zeros(
                1,
                dtype=x.dtype,
                device=x.device
            )

        outputs = []

        for i in range(len(x)):
            hidden = torch.sigmoid(
                self.input_layer(x[i])
                + self.hidden_recurrent(hidden_context)
                + self.output_recurrent(output_context)
            )

            output = self.output_layer(hidden)
            outputs.append(output)

            hidden_context = hidden
            output_context = output.reshape(1)

        return torch.stack(outputs), hidden_context, output_context


def train_model(learning_rate):
    torch.manual_seed(42)

    model = MultiRecurrentRNN()
    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    loss_history = []

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        predictions, _, _ = model(X_train_tensor)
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
    train_pred_scaled, hidden_context, output_context = model(
        X_train_tensor
    )

    test_pred_scaled, _, _ = model(
        X_test_tensor,
        hidden_context,
        output_context
    )

train_pred_scaled = train_pred_scaled.numpy().ravel()
test_pred_scaled = test_pred_scaled.numpy().ravel()

train_pred = scaler_Y.inverse_transform(
    train_pred_scaled.reshape(-1, 1)
).ravel()

test_pred = scaler_Y.inverse_transform(
    test_pred_scaled.reshape(-1, 1)
).ravel()

train_deviation = np.abs(Y_train - train_pred)
test_deviation = np.abs(Y_test - test_pred)

train_results = pd.DataFrame({
    "Эталонное значение": Y_train,
    "Полученное значение": train_pred,
    "Отклонение": train_deviation
})

test_results = pd.DataFrame({
    "Эталонное значение": Y_test,
    "Полученное значение": test_pred,
    "Отклонение": test_deviation
})

print("РЕЗУЛЬТАТЫ ОБУЧЕНИЯ")
print(train_results.head(50).round(6).to_string(index=False))

print("\nРЕЗУЛЬТАТЫ ПРОГНОЗИРОВАНИЯ")
print(test_results.head(50).round(6).to_string(index=False))

train_mse = mean_squared_error(Y_train, train_pred)
test_mse = mean_squared_error(Y_test, test_pred)

train_rmse = np.sqrt(train_mse)
test_rmse = np.sqrt(test_mse)

train_mae = mean_absolute_error(Y_train, train_pred)
test_mae = mean_absolute_error(Y_test, test_pred)

print("\nПАРАМЕТРЫ ОБУЧЕНИЯ")
print("Тип сети: Мультирекуррентная")
print("Количество исходных точек:", len(y))
print("Количество входов:", n_inputs)
print("Количество скрытых нейронов:", n_hidden)
print("Количество эпох:", epochs)
print("Оптимальная скорость обучения:", best_rate)

print("\nПОКАЗАТЕЛИ КАЧЕСТВА ОБУЧЕНИЯ")
print("MSE:", train_mse)
print("RMSE:", train_rmse)
print("MAE:", train_mae)

print("\nПОКАЗАТЕЛИ КАЧЕСТВА ПРОГНОЗИРОВАНИЯ")
print("MSE:", test_mse)
print("RMSE:", test_rmse)
print("MAE:", test_mae)

train_results.to_csv(
    "training_results.csv",
    index=False,
    sep=";",
    decimal=","
)

test_results.to_csv(
    "forecast_results.csv",
    index=False,
    sep=";",
    decimal=","
)

plt.figure(figsize=(10, 5))
plt.plot(
    range(len(Y_train)),
    Y_train,
    label="Эталонные значения"
)
plt.plot(
    range(len(train_pred)),
    train_pred,
    "--",
    label="Прогноз ИНС"
)
plt.title("График прогнозируемой функции на участке обучения")
plt.xlabel("Шаг времени")
plt.ylabel("Значение y")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(
    range(1, len(best_loss_history) + 1),
    best_loss_history
)
plt.title("Изменение ошибки в зависимости от итерации")
plt.xlabel("Итерация")
plt.ylabel("Ошибка обучения")
plt.grid()
plt.tight_layout()
plt.show()
