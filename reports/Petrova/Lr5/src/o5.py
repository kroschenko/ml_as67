
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")

a = 0.3
b = 0.1
c = 0.06
d = 0.1

n_inputs = 6
n_hidden = 2

x = np.linspace(0, 20, 150)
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

Y_train_scaled = scaler_Y.fit_transform(Y_train.reshape(-1, 1)).ravel()

learning_rates = [0.001, 0.005, 0.01, 0.05, 0.1]
best_rate = learning_rates[0]
best_error = float("inf")

for rate in learning_rates:
    model = MLPRegressor(
        hidden_layer_sizes=(n_hidden,),
        activation="logistic",
        solver="adam",
        learning_rate_init=rate,
        max_iter=2000,
        random_state=42
    )

    model.fit(X_train_scaled, Y_train_scaled)

    predictions = model.predict(X_train_scaled)
    error = mean_squared_error(Y_train_scaled, predictions)

    if error < best_error:
        best_error = error
        best_rate = rate

model = MLPRegressor(
    hidden_layer_sizes=(n_hidden,),
    activation="logistic",
    solver="adam",
    learning_rate_init=best_rate,
    max_iter=2000,
    random_state=42
)

model.fit(X_train_scaled, Y_train_scaled)

train_pred_scaled = model.predict(X_train_scaled)
test_pred_scaled = model.predict(X_test_scaled)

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

print("Результаты обучения:")
print(training_results.to_string(index=False))

print("\nРезультаты прогнозирования:")
print(forecast_results.to_string(index=False))

print("\nЛучшее значение скорости обучения:", best_rate)
print("Среднеквадратичная ошибка обучения:", mean_squared_error(Y_train, train_pred))
print("Среднеквадратичная ошибка прогнозирования:", mean_squared_error(Y_test, test_pred))

training_results.to_csv("training_results.csv", index=False, sep=";", decimal=",")
forecast_results.to_csv("forecast_results.csv", index=False, sep=";", decimal=",")

plt.figure(figsize=(10, 5))
plt.plot(Y_train, label="Эталонная функция")
plt.plot(train_pred, label="Прогноз ИНС")
plt.title("Прогнозируемая функция на участке обучения")
plt.xlabel("Номер наблюдения")
plt.ylabel("Значение функции")
plt.legend()
plt.grid()
plt.savefig("training_graph.png")
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(model.loss_curve_)
plt.title("Изменение ошибки в процессе обучения")
plt.xlabel("Итерация")
plt.ylabel("Ошибка")
plt.grid()
plt.savefig("error_graph.png")
plt.show()
