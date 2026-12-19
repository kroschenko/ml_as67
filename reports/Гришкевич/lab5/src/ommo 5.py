
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

a = 0.2
b = 0.2
c = 0.06
d = 0.2

n_inputs = 8
n_hidden = 3
epochs = 200

x = np.arange(0, 100.1, 0.1)
y = a * np.cos(b * x) + c * np.sin(d * x)

X = np.array([y[i - n_inputs:i] for i in range(n_inputs, len(y))])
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

Y_train_scaled = scaler_Y.fit_transform(Y_train.reshape(-1, 1)).ravel()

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
Y_test_pred_scaled = model.predict(X_test_scaled)

Y_train_pred = scaler_Y.inverse_transform(
    Y_train_pred_scaled.reshape(-1, 1)
).ravel()

Y_test_pred = scaler_Y.inverse_transform(
    Y_test_pred_scaled.reshape(-1, 1)
).ravel()

train_results = pd.DataFrame({
    'Эталонное значение': Y_train,
    'Полученное значение': Y_train_pred,
    'Отклонение': np.abs(Y_train - Y_train_pred)
})

test_results = pd.DataFrame({
    'Эталонное значение': Y_test,
    'Полученное значение': Y_test_pred,
    'Отклонение': np.abs(Y_test - Y_test_pred)
})

print('Результаты обучения:')
print(train_results.head(50).round(6).to_string(index=False))

print('\nРезультаты прогнозирования:')
print(test_results.head(50).round(6).to_string(index=False))

print('\nПоказатели качества обучения:')
print('MSE:', mean_squared_error(Y_train, Y_train_pred))
print('RMSE:', np.sqrt(mean_squared_error(Y_train, Y_train_pred)))
print('MAE:', mean_absolute_error(Y_train, Y_train_pred))

print('\nПоказатели качества прогнозирования:')
print('MSE:', mean_squared_error(Y_test, Y_test_pred))
print('RMSE:', np.sqrt(mean_squared_error(Y_test, Y_test_pred)))
print('MAE:', mean_absolute_error(Y_test, Y_test_pred))

train_x = x[n_inputs:n_inputs + split]
test_x = x[n_inputs + split:]

plt.figure(figsize=(12, 5))
plt.plot(train_x, Y_train, label='Эталонные значения')
plt.plot(train_x, Y_train_pred, label='Предсказанные значения')
plt.title('Сравнение эталонных и предсказанных значений на обучающем участке')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid()
plt.tight_layout()

plt.figure(figsize=(12, 5))
plt.plot(range(1, len(model.loss_curve_) + 1), model.loss_curve_)
plt.title('Изменение ошибки в процессе обучения')
plt.xlabel('Итерация')
plt.ylabel('Ошибка')
plt.grid()
plt.tight_layout()

plt.show()
