import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore') 

a_val = 0.3
b_val = 0.3
c_val = 0.07
d_val = 0.3
n_inputs = 10     # Кол-во входов ИНС
n_hidden = 4      # Кол-во НЭ в скрытом слое

# Генерируем x и y
x = np.linspace(0, 100, 1000)
y = a_val * np.cos(b_val * x) + c_val * np.sin(d_val * x)

# Формируем выборку со скользящим окном 
X, Y = [], []
for i in range(len(y) - n_inputs):
    X.append(y[i:i + n_inputs])
    Y.append(y[i + n_inputs])

X = np.array(X)
Y = np.array(Y)

# Разделение на train и test 
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
Y_train, Y_test = Y[:split_idx], Y[split_idx:]

# Нормализация данных 
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

y_scaler = MinMaxScaler()
Y_train_scaled = y_scaler.fit_transform(Y_train.reshape(-1, 1)).ravel()
Y_test_scaled = y_scaler.transform(Y_test.reshape(-1, 1)).ravel()

# Список скоростей обучения для проверки
alphas = [0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5]
results = []

print("Исследование зависимости ошибки от скорости обучения (alpha) для Варианта 3:")
print("-" * 65)

for alpha in alphas:
    mlp = MLPRegressor(
        hidden_layer_sizes=(n_hidden,),
        activation='logistic',
        solver='adam', 
        learning_rate_init=alpha,
        max_iter=5000, 
        random_state=42
    )
    
    mlp.fit(X_train_scaled, Y_train_scaled)
    
    Y_pred_scaled = mlp.predict(X_test_scaled)
    Y_pred = y_scaler.inverse_transform(Y_pred_scaled.reshape(-1, 1)).ravel()
    
    mse = mean_squared_error(Y_test, Y_pred)
    results.append((alpha, mse, mlp, Y_pred))
    
    print(f"Alpha: {alpha:<8} | Ошибка MSE: {mse:.6f}")

# Находим лучшую модель 
best_result = min(results, key=lambda x: x[1])
best_alpha = best_result[0]
best_mse = best_result[1]
best_model = best_result[2]
best_predictions_test = best_result[3]

# Предсказания на тренировочной выборке
Y_train_pred_scaled = best_model.predict(X_train_scaled)
Y_train_pred = y_scaler.inverse_transform(Y_train_pred_scaled.reshape(-1, 1)).ravel()

# Расчет метрик для Train
mse_train = mean_squared_error(Y_train, Y_train_pred)
rmse_train = np.sqrt(mse_train)
r2_train = r2_score(Y_train, Y_train_pred)

# Расчет метрик для Test
rmse_test = np.sqrt(best_mse)
r2_test = r2_score(Y_test, best_predictions_test)

print("\n" + "="*30)
print(f"ОЦЕНКА ЛУЧШЕЙ МОДЕЛИ (alpha={best_alpha})")
print("="*30)
print("Метрики на тренировочной выборке:")
print(f"MSE : {mse_train:.6e}")
print(f"RMSE: {rmse_train:.6f}")
print(f"R2  : {r2_train:.6f}")
print("\nМетрики на тестовой выборке:")
print(f"MSE : {best_mse:.6e}")
print(f"RMSE: {rmse_test:.6f}")
print(f"R2  : {r2_test:.6f}")

# Формирование таблиц Pandas
tab_train = pd.DataFrame({
    "Эталонное значение": Y_train,
    "Полученное значение": Y_train_pred,
})
tab_train["Отклонение"] = tab_train["Эталонное значение"] - tab_train["Полученное значение"]

tab_test = pd.DataFrame({
    "Эталонное значение": Y_test,
    "Полученное значение": best_predictions_test,
})
tab_test["Отклонение"] = tab_test["Эталонное значение"] - tab_test["Полученное значение"]

print("\nТаблица обучения (первые 10 строк):\n", tab_train.head(10).to_string())
print("\nТаблица прогноза (первые 10 строк):\n", tab_test.head(10).to_string())

# График 1: Исходная функция
plt.figure(figsize=(10, 4))
plt.plot(x, y, label=f'Исходная функция y = {a_val}cos({b_val}x) + {c_val}sin({d_val}x)', color='blue')
plt.title('Сгенерированный ряд данных')
plt.xlabel('x')
plt.ylabel('y')
plt.grid(True)
plt.legend()
plt.show()

# График 2: Кривая обучения (Loss curve)
plt.figure(figsize=(10, 4))
plt.plot(best_model.loss_curve_)
plt.yscale('log') # Логарифмическая шкала для наглядности
plt.title(f'Изменение ошибки (MSE) в зависимости от итерации (alpha={best_alpha})')
plt.xlabel('Итерация (эпоха)')
plt.ylabel('MSE (log scale)')
plt.grid(True)
plt.show()

# График 3: Сравнение на тестовой выборке
plt.figure(figsize=(10, 4))
test_x_axis = np.arange(len(Y_test))
plt.plot(test_x_axis, Y_test, label='Реальные значения (Test)', color='green', alpha=0.7)
plt.plot(test_x_axis, best_predictions_test, label=f'Прогноз ИНС (alpha={best_alpha})', color='red', linestyle='dashed')
plt.title('Реальные значения vs Прогноз ИНС (Тестовая выборка)')
plt.xlabel('Шаг времени')
plt.ylabel('y')
plt.grid(True)
plt.legend()
plt.show()

# График 4: Общий график Train + Test
plt.figure(figsize=(12, 5))
train_x_axis = np.arange(len(Y_train))
test_x_axis_shifted = np.arange(len(Y_train), len(Y_train) + len(Y_test))

plt.plot(train_x_axis, Y_train, label='Эталон (Обучение)', color='blue', alpha=0.6)
plt.plot(train_x_axis, Y_train_pred, '--', label='Прогноз ИНС (Обучение)', color='cyan')

plt.plot(test_x_axis_shifted, Y_test, label='Эталон (Прогноз)', color='green')
plt.plot(test_x_axis_shifted, best_predictions_test, '--', label='Прогноз ИНС (Тест)', color='red')

plt.title('Результаты обучения и прогнозирования (MLPRegressor)')
plt.xlabel('Шаг времени')
plt.ylabel('y')
plt.grid(True)
plt.legend()
plt.show()

print("\n--- Анализ для выводов ---")
print(f"Архитектура ИНС: 1 скрытый слой ({n_hidden} нейрона, активация - сигмоида), выходной слой - линейный.")
print(f"Входов: {n_inputs}.")
print(f"Лучшая скорость обучения alpha = {best_alpha}.")