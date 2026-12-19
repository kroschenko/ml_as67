import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

np.random.seed(42)

b, c, d = 0.4, 0.09, 0.4          # фиксированные параметры
A_VALUES = [0.1, 0.2, 0.3, 0.4, 0.5]  # перебор параметра a
N_INPUTS = 6      # количество входов ИНС
N_HIDDEN = 2      # нейронов в скрытом слое


def generate_data(a, n=300):
    t = np.arange(n)
    y = (a * np.sin(b * t * 0.1) +
         c * np.cos(d * t * 0.15) +
         0.05 * np.sin(t * 0.5) * np.cos(t * 0.3))
    y += 0.01 * np.random.randn(n)
    return y


def make_windows(series, n_inputs):
    X, Y = [], []
    for i in range(len(series) - n_inputs):
        X.append(series[i:i + n_inputs])
        Y.append(series[i + n_inputs])
    return np.array(X), np.array(Y)


def init_weights(n_in, n_hid):
    W1 = np.random.randn(n_in, n_hid) * 0.5
    b1 = np.zeros(n_hid)
    W2 = np.random.randn(n_hid, 1) * 0.5
    b2 = np.zeros(1)
    return W1, b1, W2, b2

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(x):
    s = sigmoid(x)
    return s * (1 - s)


def train_network(X_train_n, Y_train_n, lr=0.05, epochs=2000, verbose=False):
    W1, b1, W2, b2 = init_weights(N_INPUTS, N_HIDDEN)
    losses = []
    for epoch in range(epochs):
        z1 = X_train_n @ W1 + b1
        a1 = sigmoid(z1)
        z2 = a1 @ W2 + b2
        y_pred = z2

        err = y_pred.ravel() - Y_train_n
        loss = np.mean(err ** 2)
        losses.append(loss)

        d_out = (2 / len(X_train_n)) * err.reshape(-1, 1)
        dW2 = a1.T @ d_out
        db2 = np.sum(d_out, axis=0)

        d_hidden = (d_out @ W2.T) * sigmoid_deriv(z1)
        dW1 = X_train_n.T @ d_hidden
        db1 = np.sum(d_hidden, axis=0)

        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

        if verbose and epoch % 200 == 0:
            print(f"  Epoch {epoch:4d} | MSE = {loss:.6f}")
    return W1, b1, W2, b2, losses

def predict(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    return z2.ravel()


print("=" * 60)
print("ПЕРЕБОР ПАРАМЕТРА a")
print("=" * 60)

results = {}  

for a_val in A_VALUES:
    np.random.seed(42)  # воспроизводимость для каждого a
    data = generate_data(a_val, 300)
    X_all, Y_all = make_windows(data, N_INPUTS)

    split = int(0.7 * len(X_all))
    X_train, Y_train = X_all[:split], Y_all[:split]
    X_test, Y_test   = X_all[split:], Y_all[split:]

    scaler_X = MinMaxScaler()
    scaler_Y = MinMaxScaler()
    X_train_n = scaler_X.fit_transform(X_train)
    X_test_n  = scaler_X.transform(X_test)
    Y_train_n = scaler_Y.fit_transform(Y_train.reshape(-1, 1)).ravel()
    Y_test_n  = scaler_Y.transform(Y_test.reshape(-1, 1)).ravel()

    W1, b1, W2, b2, losses = train_network(X_train_n, Y_train_n, lr=0.05, epochs=2000)

    # предсказания
    Y_pred_train = scaler_Y.inverse_transform(
        predict(X_train_n, W1, b1, W2, b2).reshape(-1, 1)).ravel()
    Y_pred_test = scaler_Y.inverse_transform(
        predict(X_test_n, W1, b1, W2, b2).reshape(-1, 1)).ravel()

    mse_train = np.mean((Y_pred_train - Y_train) ** 2)
    mse_test  = np.mean((Y_pred_test  - Y_test ) ** 2)

    results[a_val] = dict(
        mse_train=mse_train, mse_test=mse_test,
        W1=W1, b1=b1, W2=W2, b2=b2, losses=losses,
        scaler_Y=scaler_Y,
        X_train_n=X_train_n, X_test_n=X_test_n,
        Y_train=Y_train, Y_test=Y_test,
        Y_pred_train=Y_pred_train, Y_pred_test=Y_pred_test
    )
    print(f"a = {a_val:.2f} | MSE train = {mse_train:.6f} | MSE test = {mse_test:.6f}")

# выбор лучшего a по MSE на тесте
best_a = min(results, key=lambda k: results[k]['mse_test'])
print("\n" + "=" * 60)
print(f"ЛУЧШЕЕ a = {best_a}  (MSE test = {results[best_a]['mse_test']:.6f})")
print("=" * 60)

R = results[best_a]
losses         = R['losses']
Y_train        = R['Y_train']
Y_test         = R['Y_test']
Y_pred_train   = R['Y_pred_train']
Y_pred_test    = R['Y_pred_test']
X_train_n      = R['X_train_n']
X_test_n       = R['X_test_n']
W1, b1, W2, b2 = R['W1'], R['b1'], R['W2'], R['b2']
scaler_Y       = R['scaler_Y']

def print_table(y_true, y_pred, title, step=10):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    print(f"{'№':>4} | {'Эталон':>12} | {'Получено':>12} | {'Отклонение':>12}")
    print("-" * 70)
    for i in range(0, len(y_true), step):
        dev = y_pred[i] - y_true[i]
        print(f"{i:>4} | {y_true[i]:>12.6f} | {y_pred[i]:>12.6f} | {dev:>+12.6f}")

print(f"\n[Таблицы приведены для лучшего a = {best_a}]")
print_table(Y_train, Y_pred_train, f"РЕЗУЛЬТАТЫ ОБУЧЕНИЯ (a={best_a})", step=10)
print_table(Y_test,  Y_pred_test,  f"РЕЗУЛЬТАТЫ ПРОГНОЗИРОВАНИЯ (a={best_a})", step=5)

print(f"\nMSE обучение: {np.mean((Y_pred_train - Y_train)**2):.6f}")
print(f"MSE тест:     {np.mean((Y_pred_test  - Y_test )**2):.6f}")

 #Отчетики
fig, axes = plt.subplots(3, 1, figsize=(11, 12))

# 1. Прогнозируемая функция на участке обучения
t_train = np.arange(len(Y_train))
axes[0].plot(t_train, Y_train, 'b-', label='Эталон (обучение)', linewidth=1.5)
axes[0].plot(t_train, Y_pred_train, 'r--', label='ИНС (обучение)', linewidth=1.2)
axes[0].set_title(f'Прогнозируемая функция на участке обучения (a={best_a})')
axes[0].set_xlabel('Отсчёт'); axes[0].set_ylabel('y')
axes[0].legend(); axes[0].grid(True)

# 2. Изменение ошибки по итерациям
axes[1].plot(losses, 'g-', linewidth=1.5)
axes[1].set_title(f'Изменение ошибки (MSE) в зависимости от итерации (a={best_a})')
axes[1].set_xlabel('Итерация'); axes[1].set_ylabel('MSE')
axes[1].set_yscale('log')
axes[1].grid(True)

# 3. Прогноз на тестовом участке
t_test = np.arange(len(Y_test))
axes[2].plot(t_test, Y_test, 'b-', label='Эталон (тест)', linewidth=1.5)
axes[2].plot(t_test, Y_pred_test, 'r--', label='ИНС (прогноз)', linewidth=1.2)
axes[2].set_title(f'Результаты прогнозирования на тестовом участке (a={best_a})')
axes[2].set_xlabel('Отсчёт'); axes[2].set_ylabel('y')
axes[2].legend(); axes[2].grid(True)

plt.tight_layout()
plt.savefig(f'lab5_variant10_best_a_{best_a}.png', dpi=130)
plt.show()


fig2, ax = plt.subplots(figsize=(8, 5))
a_list = list(results.keys())
train_mse = [results[a]['mse_train'] for a in a_list]
test_mse  = [results[a]['mse_test']  for a in a_list]
ax.plot(a_list, train_mse, 'bo-', label='MSE (обучение)')
ax.plot(a_list, test_mse,  'rs-', label='MSE (тест)')
ax.axvline(best_a, color='g', linestyle='--', label=f'Лучшее a = {best_a}')
ax.set_xlabel('a'); ax.set_ylabel('MSE')
ax.set_title('Зависимость ошибки от параметра a')
ax.set_yscale('log'); ax.legend(); ax.grid(True)
plt.tight_layout()
plt.savefig('lab5_variant10_mse_vs_a.png', dpi=130)
plt.show()