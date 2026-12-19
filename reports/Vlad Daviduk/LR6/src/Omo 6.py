
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

a = 0.3
b = 0.3
c = 0.07
d = 0.3

n_inputs = 10
n_hidden = 4
epochs = 150

torch.manual_seed(42)
np.random.seed(42)

x = np.arange(0, 40.1, 0.1)
y = a * np.cos(b * x) + c * np.sin(d * x)

X = np.array([
    y[i-n_inputs:i]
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
)

X_train_tensor = torch.tensor(
    X_train_scaled, dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test_scaled, dtype=torch.float32
)

Y_train_tensor = torch.tensor(
    Y_train_scaled, dtype=torch.float32
)


class MultiRecurrentRNN(nn.Module):
    def __init__(self, n_inputs, n_hidden):
        super().__init__()

        self.input_weights = nn.Linear(
            n_inputs, n_hidden, bias=False
        )

        self.hidden_weights = nn.Linear(
            n_hidden, n_hidden, bias=False
        )

        self.output_feedback = nn.Linear(
            1, n_hidden, bias=False
        )

        self.hidden_bias = nn.Parameter(
            torch.zeros(n_hidden)
        )

        self.output_layer = nn.Linear(
            n_hidden, 1
        )

        self.activation = nn.Sigmoid()

    def forward(self, X, hidden=None, previous_output=None):

        if hidden is None:
            hidden = torch.zeros(
                1, n_hidden
            )

        if previous_output is None:
            previous_output = torch.zeros(1, 1)

        predictions = []

        for i in range(len(X)):

            current_input = X[i:i+1]

            hidden = self.activation(
                self.input_weights(current_input)
                + self.hidden_weights(hidden)
                + self.output_feedback(previous_output)
                + self.hidden_bias
            )

            previous_output = self.output_layer(hidden)

            predictions.append(previous_output)

        return torch.cat(predictions), hidden, previous_output


model = MultiRecurrentRNN(
    n_inputs, n_hidden
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

criterion = nn.MSELoss()

loss_curve = []

for epoch in range(epochs):

    optimizer.zero_grad()

    predictions, _, _ = model(X_train_tensor)

    loss = criterion(
        predictions, Y_train_tensor
    )

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0
    )

    optimizer.step()

    loss_curve.append(loss.item())


with torch.no_grad():

    Y_train_pred_scaled, hidden, previous_output = model(
        X_train_tensor
    )

    Y_test_pred_scaled, _, _ = model(
        X_test_tensor,
        hidden,
        previous_output
    )

Y_train_pred = scaler_Y.inverse_transform(
    Y_train_pred_scaled.numpy()
).ravel()

Y_test_pred = scaler_Y.inverse_transform(
    Y_test_pred_scaled.numpy()
).ravel()

train_deviation = np.abs(
    Y_train - Y_train_pred
)

test_deviation = np.abs(
    Y_test - Y_test_pred
)

train_results = pd.DataFrame({
    'Эталонное значение': Y_train,
    'Полученное значение': Y_train_pred,
    'Отклонение': train_deviation
})

test_results = pd.DataFrame({
    'Эталонное значение': Y_test,
    'Полученное значение': Y_test_pred,
    'Отклонение': test_deviation
})

print("РЕЗУЛЬТАТЫ ОБУЧЕНИЯ")
print(train_results.round(6).to_string(index=False))

print("\nРЕЗУЛЬТАТЫ ПРОГНОЗИРОВАНИЯ")
print(test_results.round(6).to_string(index=False))

train_rmse = np.sqrt(
    mean_squared_error(Y_train, Y_train_pred)
)

test_rmse = np.sqrt(
    mean_squared_error(Y_test, Y_test_pred)
)

test_mae = mean_absolute_error(
    Y_test, Y_test_pred
)

print("\nПОКАЗАТЕЛИ КАЧЕСТВА")
print("RMSE обучения:", round(train_rmse, 6))
print("RMSE прогнозирования:", round(test_rmse, 6))
print("MAE прогнозирования:", round(test_mae, 6))

plt.figure(figsize=(10, 5))

plt.plot(
    range(len(Y_train)),
    Y_train,
    label='Эталонные значения',
    color='blue'
)

plt.plot(
    range(len(Y_train_pred)),
    Y_train_pred,
    '--',
    label='Прогноз РНС',
    color='red'
)

plt.title(
    'График прогнозируемой функции на участке обучения'
)

plt.xlabel('Шаг времени')
plt.ylabel('Значение y')
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, len(loss_curve) + 1),
    loss_curve
)

plt.title(
    'Изменение ошибки в зависимости от итерации'
)

plt.xlabel('Итерация')
plt.ylabel('Ошибка обучения')
plt.grid()
plt.tight_layout()
plt.show()
