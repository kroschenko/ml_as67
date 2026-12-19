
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

a = 0.2
b = 0.2
c = 0.06
d = 0.2

n_inputs = 8
n_hidden = 3
epochs = 200

learning_rates = [0.001, 0.005, 0.01, 0.05, 0.1]

x = np.arange(0, 100.1, 0.1)
y = a * np.cos(b * x) + c * np.sin(d * x)

X = np.array([
    y[i - n_inputs:i]
    for i in range(n_inputs, len(y))
])

Y = y[n_inputs:]

split = int(len(X) * 0.7)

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

class JordanRNN(nn.Module):
    def __init__(self):
        super(JordanRNN, self).__init__()

        self.input_layer = nn.Linear(n_inputs, n_hidden)
        self.context_layer = nn.Linear(1, n_hidden, bias=False)
        self.output_layer = nn.Linear(n_hidden, 1)

    def forward(self, x, context=None):
        if context is None:
            context = torch.zeros(
                1,
                dtype=x.dtype,
                device=x.device
            )

        outputs = []

        for i in range(len(x)):
            hidden = torch.sigmoid(
                self.input_layer(x[i])
                + self.context_layer(context)
            )

            output = self.output_layer(hidden)
            outputs.append(output)

            context = output.reshape(1)

        return torch.stack(outputs), context


def train_model(learning_rate):
    torch.manual_seed(42)

    model = JordanRNN()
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
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )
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
    train_pred_scaled, context = model(X_train_tensor)
    test_pred_scaled, _ = model(X_test_tensor, context)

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
print(training_results.head(100).round(6).to_string(index=False))

print("\nРЕЗУЛЬТАТЫ ПРОГНОЗИРОВАНИЯ")
print(forecast_results.head(100).round(6).to_string(index=False))

print("\nПАРАМЕТРЫ ОБУЧЕНИЯ")
print("Тип сети: Джордана")
print("Количество исходных точек:", len(y))
print("Количество входов:", n_inputs)
print("Количество скрытых нейронов:", n_hidden)
print("Количество эпох:", epochs)
print("Оптимальная скорость обучения:", best_rate)

print("\nПОКАЗАТЕЛИ КАЧЕСТВА ОБУЧЕНИЯ")
print("MSE:", mean_squared_error(Y_train, train_pred))
print("RMSE:", np.sqrt(mean_squared_error(Y_train, train_pred)))
print("MAE:", mean_absolute_error(Y_train, train_pred))

print("\nПОКАЗАТЕЛИ КАЧЕСТВА ПРОГНОЗИРОВАНИЯ")
print("MSE:", mean_squared_error(Y_test, test_pred))
print("RMSE:", np.sqrt(mean_squared_error(Y_test, test_pred)))
print("MAE:", mean_absolute_error(Y_test, test_pred))

train_x = x[n_inputs:n_inputs + split]

plt.figure(figsize=(12, 5))
plt.plot(train_x, Y_train, label="Эталонные значения")
plt.plot(train_x, train_pred, label="Прогноз ИНС")
plt.title("Сравнение эталонных и прогнозируемых значений на обучающем участке")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid()
plt.tight_layout()

plt.figure(figsize=(12, 5))
plt.plot(range(1, len(loss_history) + 1), loss_history)
plt.title("Изменение ошибки в процессе обучения")
plt.xlabel("Эпоха")
plt.ylabel("Ошибка")
plt.grid()
plt.tight_layout()

plt.show()
