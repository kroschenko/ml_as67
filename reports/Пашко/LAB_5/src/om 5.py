
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

a = 0.1
b = 0.3
c = 0.08
d = 0.3

n_inputs = 10
n_hidden = 4
epochs = 150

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
).ravel()

model = MLPRegressor(
    hidden_layer_sizes=(n_hidden,),
    activation='logistic',
    solver='adam',
    learning_rate_init=0.01,
    max_iter=epochs,
    n_iter_no_change=epochs + 1,
    tol=1e-8,
    random_state=42
)

model.fit(X_train_scaled, Y_train_scaled)

Y_train_pred_scaled = model.predict(X_train_scaled)

Y_train_pred = scaler_Y.inverse_transform(
    Y_train_pred_scaled.reshape(-1, 1)
).ravel()

Y_test_pred_scaled = model.predict(X_test_scaled)

Y_test_pred = scaler_Y.inverse_transform(
    Y_test_pred_scaled.reshape(-1, 1)
).ravel()

train_deviation = np.abs(Y_train - Y_train_pred)
test_deviation = np.abs(Y_test - Y_test_pred)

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
print(train_results.head(50).round(6).to_string(index=False))

print("\nРЕЗУЛЬТАТЫ ПРОГНОЗИРОВАНИЯ")
print(test_results.head(50).round(6).to_string(index=False))

train_rmse = np.sqrt(
    mean_squared_error(Y_train, Y_train_pred)
)

test_rmse = np.sqrt(
    mean_squared_error(Y_test, Y_test_pred)
)

test_mae = mean_absolute_error(Y_test, Y_test_pred)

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
    label='Прогноз ИНС',
    color='red'
)
plt.title('График прогнозируемой функции на участке обучения')
plt.xlabel('Шаг времени')
plt.ylabel('Значение y')
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(
    range(1, len(model.loss_curve_) + 1),
    model.loss_curve_
)
plt.title('Изменение ошибки в зависимости от итерации')
plt.xlabel('Итерация')
plt.ylabel('Ошибка обучения')
plt.grid()
plt.tight_layout()
plt.show()
