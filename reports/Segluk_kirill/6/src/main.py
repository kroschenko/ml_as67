import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

np.random.seed(42)

a, b, c, d = 0.2, 0.4, 0.09, 0.4         
N_INPUTS = 6      # длина окна = число временных шагов развёртки
N_HIDDEN = 2      # нейронов в скрытом слое

# Перебираем alpha = скорость обучения (LR)
ALPHA_VALUES = [0.01, 0.05, 0.1, 0.2, 0.5]
EPOCHS = 300      # одинаково для MLP и Элмана

def generate_data(n=300):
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

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def init_elman(n_hid):
    Wx = np.random.randn(1, n_hid) * 0.5
    Wc = np.random.randn(n_hid, n_hid) * 0.5
    bh = np.zeros(n_hid)
    Wy = np.random.randn(n_hid, 1) * 0.5
    by = np.zeros(1)
    return Wx, Wc, bh, Wy, by

def forward_sequence(x_seq, Wx, Wc, bh, Wy, by):
    T = len(x_seq)
    hs = [np.zeros((1, Wx.shape[1]))]
    zs = []
    for t in range(T):
        x_t = np.array([[x_seq[t]]])
        z_t = x_t @ Wx + hs[-1] @ Wc + bh
        h_t = sigmoid(z_t)
        zs.append(z_t)
        hs.append(h_t)
    y_pred = (hs[-1] @ Wy + by).ravel()[0]
    cache = dict(x_seq=x_seq, hs=hs, zs=zs)
    return y_pred, cache

def backward_sequence(y_pred, y_true, cache, Wx, Wc, bh, Wy):
    x_seq = cache['x_seq']; hs = cache['hs']; T = len(x_seq)
    err = y_pred - y_true
    d_y = 2 * err
    gWx = np.zeros_like(Wx); gWc = np.zeros_like(Wc); gbh = np.zeros_like(bh)
    gWy = hs[-1].T * d_y
    gby = np.array([d_y])
    dh_next = (d_y * Wy).ravel()
    for t in reversed(range(T)):
        h_t = hs[t + 1]; h_prev = hs[t]
        d_z = dh_next * h_t.ravel() * (1 - h_t.ravel())
        d_z = d_z.reshape(1, -1)
        x_t = np.array([[x_seq[t]]])
        gWx += x_t.T @ d_z
        gWc += h_prev.T @ d_z
        gbh += d_z.ravel()
        dh_next = (d_z @ Wc.T).ravel()
    return gWx, gWc, gbh, gWy, gby

def train_elman(X_train, Y_train, n_hid, lr, epochs=EPOCHS):
    np.random.seed(42)                  # одинаковая инициализация для честного сравнения
    Wx, Wc, bh, Wy, by = init_elman(n_hid)
    losses = []
    N = len(X_train)
    for epoch in range(epochs):
        gWx = np.zeros_like(Wx); gWc = np.zeros_like(Wc); gbh = np.zeros_like(bh)
        gWy = np.zeros_like(Wy); gby = np.zeros_like(by)
        total = 0.0
        for i in range(N):
            x_seq = X_train[i]; y_true = Y_train[i]
            y_pred, cache = forward_sequence(x_seq, Wx, Wc, bh, Wy, by)
            total += (y_pred - y_true) ** 2
            gx, gc, gb, gy, gby_i = backward_sequence(
                y_pred, y_true, cache, Wx, Wc, bh, Wy)
            gWx += gx; gWc += gc; gbh += gb
            gWy += gy; gby += gby_i
        Wx -= lr * gWx / N; Wc -= lr * gWc / N; bh -= lr * gbh / N
        Wy -= lr * gWy / N; by -= lr * gby / N
        losses.append(total / N)
    return Wx, Wc, bh, Wy, by, losses

def predict_elman(X, Wx, Wc, bh, Wy, by):
    return np.array([forward_sequence(x, Wx, Wc, bh, Wy, by)[0] for x in X])


def init_mlp(n_in, n_hid):
    W1 = np.random.randn(n_in, n_hid) * 0.5
    b1 = np.zeros(n_hid)
    W2 = np.random.randn(n_hid, 1) * 0.5
    b2 = np.zeros(1)
    return W1, b1, W2, b2

def train_mlp(X_train_n, Y_train_n, n_in, n_hid, lr, epochs=EPOCHS):
    np.random.seed(42)                  # та же инициализация
    W1, b1, W2, b2 = init_mlp(n_in, n_hid)
    losses = []
    for _ in range(epochs):
        z1 = X_train_n @ W1 + b1
        a1 = sigmoid(z1)
        z2 = a1 @ W2 + b2
        y_pred = z2.ravel()
        err = y_pred - Y_train_n
        losses.append(np.mean(err ** 2))
        d_out = (2 / len(X_train_n)) * err.reshape(-1, 1)
        dW2 = a1.T @ d_out; db2 = np.sum(d_out, axis=0)
        d_hidden = (d_out @ W2.T) * a1 * (1 - a1)
        dW1 = X_train_n.T @ d_hidden; db1 = np.sum(d_hidden, axis=0)
        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2
    return W1, b1, W2, b2, losses

def predict_mlp(X, W1, b1, W2, b2):
    return (sigmoid(X @ W1 + b1) @ W2 + b2).ravel()

np.random.seed(42)
data = generate_data(300)
X_all, Y_all = make_windows(data, N_INPUTS)
split = int(0.7 * len(X_all))
X_train, Y_train = X_all[:split], Y_all[:split]
X_test, Y_test   = X_all[split:], Y_all[split:]

scaler_X = MinMaxScaler(); scaler_Y = MinMaxScaler()
X_train_n = scaler_X.fit_transform(X_train)
X_test_n  = scaler_X.transform(X_test)
Y_train_n = scaler_Y.fit_transform(Y_train.reshape(-1, 1)).ravel()
Y_test_n  = scaler_Y.transform(Y_test.reshape(-1, 1)).ravel()


print("=" * 70)
print(f"ПЕРЕБОР alpha (скорость обучения), a = {a} фиксировано")
print("=" * 70)

results = {}
for alpha in ALPHA_VALUES:
    # --- Элман ---
    We_x, We_c, be_h, We_y, be_y, losses_e = train_elman(
        X_train_n, Y_train_n, N_HIDDEN, lr=alpha, epochs=EPOCHS)
    Yp_tr_e = scaler_Y.inverse_transform(
        predict_elman(X_train_n, We_x, We_c, be_h, We_y, be_y).reshape(-1, 1)).ravel()
    Yp_te_e = scaler_Y.inverse_transform(
        predict_elman(X_test_n, We_x, We_c, be_h, We_y, be_y).reshape(-1, 1)).ravel()
    mse_tr_e = np.mean((Yp_tr_e - Y_train) ** 2)
    mse_te_e = np.mean((Yp_te_e - Y_test) ** 2)

    # --- MLP ---
    Wm1, bm1, Wm2, bm2, losses_m = train_mlp(
        X_train_n, Y_train_n, N_INPUTS, N_HIDDEN, lr=alpha, epochs=EPOCHS)
    Yp_tr_m = scaler_Y.inverse_transform(
        predict_mlp(X_train_n, Wm1, bm1, Wm2, bm2).reshape(-1, 1)).ravel()
    Yp_te_m = scaler_Y.inverse_transform(
        predict_mlp(X_test_n, Wm1, bm1, Wm2, bm2).reshape(-1, 1)).ravel()
    mse_tr_m = np.mean((Yp_tr_m - Y_train) ** 2)
    mse_te_m = np.mean((Yp_te_m - Y_test) ** 2)

    results[alpha] = dict(
        mse_tr_e=mse_tr_e, mse_te_e=mse_te_e,
        mse_tr_m=mse_tr_m, mse_te_m=mse_te_m,
        Yp_tr_e=Yp_tr_e, Yp_te_e=Yp_te_e,
        Yp_tr_m=Yp_tr_m, Yp_te_m=Yp_te_m,
        losses_e=losses_e, losses_m=losses_m,
    )
    print(f"alpha={alpha:.3f} | Элман: tr={mse_tr_e:.6f} te={mse_te_e:.6f} "
          f"| MLP: tr={mse_tr_m:.6f} te={mse_te_m:.6f}")

best_alpha = min(results, key=lambda k: results[k]['mse_te_e'])
print("\n" + "=" * 70)
print(f"ЛУЧШЕЕ alpha = {best_alpha}  (MSE test Элмана = {results[best_alpha]['mse_te_e']:.6f})")
print("=" * 70)

R = results[best_alpha]

print(f"\nСРАВНЕНИЕ MLP (ЛР5) и ЭЛМАНА (ЛР6) при alpha = {best_alpha}")
print("-" * 70)
print(f"{'Показатель':<25} | {'MLP (ЛР5)':>15} | {'Элман (ЛР6)':>15}")
print("-" * 70)
print(f"{'MSE обучение':<25} | {R['mse_tr_m']:>15.6f} | {R['mse_tr_e']:>15.6f}")
print(f"{'MSE тест':<25} | {R['mse_te_m']:>15.6f} | {R['mse_te_e']:>15.6f}")
print("-" * 70)

# таблицы 
def print_table(y_true, y_pred, title):
    print("\n" + "=" * 70); print(title); print("=" * 70)
    print(f"{'№':>4} | {'Эталон':>12} | {'Получено':>12} | {'Отклонение':>12}")
    print("-" * 70)
    for i in range(len(y_true)):
        dev = y_pred[i] - y_true[i]
        print(f"{i:>4} | {y_true[i]:>12.6f} | {y_pred[i]:>12.6f} | {dev:>+12.6f}")

print_table(Y_train, R['Yp_tr_e'], f"ЭЛМАН: РЕЗУЛЬТАТЫ ОБУЧЕНИЯ (alpha={best_alpha})")
print_table(Y_test,  R['Yp_te_e'], f"ЭЛМАН: РЕЗУЛЬТАТЫ ПРОГНОЗИРОВАНИЯ (alpha={best_alpha})")

# Графики
fig, axes = plt.subplots(3, 1, figsize=(11, 13))

t_tr = np.arange(len(Y_train))
axes[0].plot(t_tr, Y_train, 'b-', label='Эталон (обучение)', lw=1.5)
axes[0].plot(t_tr, R['Yp_tr_e'], 'r--', label='Элман', lw=1.2)
axes[0].plot(t_tr, R['Yp_tr_m'], 'm:', label='MLP (ЛР5)', lw=1.2)
axes[0].set_title(f'Прогнозируемая функция на участке обучения (alpha={best_alpha})')
axes[0].set_xlabel('Отсчёт'); axes[0].set_ylabel('y')
axes[0].legend(); axes[0].grid(True)

axes[1].plot(R['losses_e'], 'g-', label='Элман', lw=1.5)
axes[1].plot(R['losses_m'], 'm--', label='MLP (ЛР5)', lw=1.2)
axes[1].set_title('Изменение ошибки (MSE) по итерациям')
axes[1].set_xlabel('Итерация'); axes[1].set_ylabel('MSE')
axes[1].set_yscale('log'); axes[1].legend(); axes[1].grid(True)

t_te = np.arange(len(Y_test))
axes[2].plot(t_te, Y_test, 'b-', label='Эталон (тест)', lw=1.5)
axes[2].plot(t_te, R['Yp_te_e'], 'r--', label='Элман', lw=1.2)
axes[2].plot(t_te, R['Yp_te_m'], 'm:', label='MLP (ЛР5)', lw=1.2)
axes[2].set_title(f'Результаты прогнозирования на тестовом участке (alpha={best_alpha})')
axes[2].set_xlabel('Отсчёт'); axes[2].set_ylabel('y')
axes[2].legend(); axes[2].grid(True)

plt.tight_layout()
plt.savefig(f'lab6_compare_alpha{best_alpha}.png', dpi=130)
plt.show()

fig2, ax = plt.subplots(figsize=(8, 5))
alphas = list(results.keys())
ax.plot(alphas, [results[x]['mse_te_e'] for x in alphas], 'ro-', label='Элман (тест)')
ax.plot(alphas, [results[x]['mse_te_m'] for x in alphas], 'bs--', label='MLP (тест)')
ax.axvline(best_alpha, color='g', ls='--', label=f'Лучшее alpha = {best_alpha}')
ax.set_xlabel('alpha (скорость обучения)'); ax.set_ylabel('MSE (тест)')
ax.set_title('Зависимость MSE от скорости обучения')
ax.set_yscale('log'); ax.legend(); ax.grid(True)
plt.tight_layout()
plt.savefig('lab6_mse_vs_alpha.png', dpi=130)
plt.show()