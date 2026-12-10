import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
# Для взятия лучшей эпохи (проба)
import copy

# Всё почти то же самое
# Фиксируем сиды
torch.manual_seed(42)
np.random.seed(42)


# - 1. ГЕНЕРАЦИЯ ДАННЫХ -
def generate_data(x):
    return 0.1 * np.cos(0.1 * x) + 0.05 * np.sin(0.1 * x)

# Длина последовательности (окно)
n_inputs = 6
# Кол-во НЭ в скрытом слое
# Тут как и в прошлый раз, если добавить больше нейронов, то модель уже справиться с регрессией
n_hidden = 2
x = np.linspace(0, 500, 2000)
y = generate_data(x)

# -- 2. ПОДГОТОВКА ДАННЫХ (СКОЛЬЗЯЩЕЕ ОКНО И РАЗБИЕНИЕ) --
x_data = []
y_data = []
x_target = []

for i in range(len(y) - n_inputs):
    x_data.append(y[i:i + n_inputs])
    y_data.append(y[i + n_inputs])
    x_target.append(x[i + n_inputs])

x_data = np.array(x_data)
y_data = np.array(y_data).reshape(-1, 1)
x_target = np.array(x_target)

# Разбиваем на три выборки
X_train_val, X_test, Y_train_val, Y_test, x_train_val, x_test = train_test_split(
    x_data, y_data, x_target, test_size=0.15, random_state=42, shuffle=False
)
X_train, X_val, Y_train, Y_val, x_train, x_val = train_test_split(
    X_train_val, Y_train_val, x_train_val, test_size=0.176, random_state=42, shuffle=False
)

# Стандартизация
scaler_X = StandardScaler()
scaler_Y = StandardScaler()

# ВАЖНО: StandardScaler ожидает 2D массив. Наши данные (N, 6) подходят.
X_train_scaled = scaler_X.fit_transform(X_train)
Y_train_scaled = scaler_Y.fit_transform(Y_train)

X_val_scaled = scaler_X.transform(X_val)
Y_val_scaled = scaler_Y.transform(Y_val)

X_test_scaled = scaler_X.transform(X_test)
Y_test_scaled = scaler_Y.transform(Y_test)

# Перевод в тензоры PyTorch
# ВАЖНО ДЛЯ РНС: мы добавляем третью размерность .unsqueeze(-1)
# Теперь форма тензора: (batch, sequence_length, input_features) -> (N, 6, 1)
X_train_t = torch.FloatTensor(X_train_scaled).unsqueeze(-1)
Y_train_t = torch.FloatTensor(Y_train_scaled)

X_val_t = torch.FloatTensor(X_val_scaled).unsqueeze(-1)
Y_val_t = torch.FloatTensor(Y_val_scaled)

X_test_t = torch.FloatTensor(X_test_scaled).unsqueeze(-1)
Y_test_t = torch.FloatTensor(Y_test_scaled)

train_dataset = TensorDataset(X_train_t, Y_train_t)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)


# --- 3. АРХИТЕКТУРА РЕКУРРЕНТНОЙ СЕТИ (ЭЛМАНА) ---
class ElmanRNN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ElmanRNN, self).__init__()
        self.hidden_size = hidden_size

        # Слой для входа (x_t -> h_t)
        self.i2h = nn.Linear(input_size, hidden_size)
        # Слой для скрытого состояния (h_{t-1} -> h_t)
        self.h2h = nn.Linear(hidden_size, hidden_size)

        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(p=0.1)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x приходит размера (batch, seq_len, input_size)
        batch_size = x.size(0)

        # Инициализируем начальное скрытое состояние нулями
        h = torch.zeros(batch_size, self.hidden_size).to(x.device)

        # Проходим по всем шагам времени (наше "окно" из 6 чисел)
        for t in range(x.size(1)):
            # Берем текущий шаг: размер (batch, input_size)
            x_t = x[:, t, :]

            # Формула Элмана: h_t = Sigmoid(W_in * x_t + W_hh * h_{t-1})
            # Если бы я брал готовое решение пайторч, то там был бы tanh, а не сигмоида
            h = self.sigmoid(self.i2h(x_t) + self.h2h(h))
            h = self.dropout(h)

        # На выход берем последнее скрытое состояние (после 6-го шага)
        out = self.output(h)
        return out

# На вход подаем по 1 числу за раз
model = ElmanRNN(input_size=1, hidden_size=n_hidden)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ---- 4. ОБУЧЕНИЕ С ВЫБОРОМ ЛУЧШЕЙ ЭПОХИ ----
epochs = 1000
train_loss_history = []
val_loss_history = []
train_r2_history = []
val_r2_history = []

best_val_loss = float('inf')
best_model_weights = None

# Добавил всего одну заглавную букву, а звучит раз в пять круче
print("Начинаем обучение РНС...")
for epoch in range(epochs):
    model.train()
    epoch_train_loss = 0
    for batch_X, batch_Y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_Y)
        loss.backward()
        optimizer.step()
        epoch_train_loss += loss.item()

    train_loss_history.append(epoch_train_loss / len(train_loader))

    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val_t)
        val_loss = criterion(val_outputs, Y_val_t).item()
        val_loss_history.append(val_loss)

        train_preds = model(X_train_t).numpy()
        val_preds = val_outputs.numpy()

        train_r2_history.append(r2_score(Y_train_scaled, train_preds))
        val_r2_history.append(r2_score(Y_val_scaled, val_preds))

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_weights = copy.deepcopy(model.state_dict())

    if (epoch + 1) % 100 == 0:
        print(f"Эпоха [{epoch + 1}/{epochs}], Train Loss: {train_loss_history[-1]:.5f}, "
              f"Val Loss: {val_loss:.5f}, Val R2: {val_r2_history[-1]:.4f}")

model.load_state_dict(best_model_weights)
model.eval()

# ----- 5. ОЦЕНКА И ВИЗУАЛИЗАЦИЯ -----
with torch.no_grad():
    test_preds_scaled = model(X_test_t).numpy()

test_preds = scaler_Y.inverse_transform(test_preds_scaled)
Y_test_original = scaler_Y.inverse_transform(Y_test_scaled)

test_mse = mean_squared_error(Y_test_original, test_preds)
test_r2 = r2_score(Y_test_original, test_preds)
print(f"\n--- Результаты РНС на ТЕСТОВОЙ выборке (Лучшая эпоха) ---")
print(f"MSE: {test_mse:.6f}")
print(f"Accuracy (R2 Score): {test_r2:.4f}")

# Построение графиков (почти без изменений)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(train_loss_history, label='Train Loss', color='blue')
axes[0].plot(val_loss_history, label='Validation Loss', color='orange')
axes[0].set_title('Функция потерь (MSE) - РНС')
axes[0].set_xlabel('Эпоха')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(train_r2_history, label='Train R2', color='green')
axes[1].plot(val_r2_history, label='Validation R2', color='red')
axes[1].scatter(epochs, test_r2, color='black', label='Test R2 (Точка)', zorder=5)
axes[1].set_title('Метрика качества (R2 Score) - РНС')
axes[1].set_xlabel('Эпоха')
axes[1].set_ylabel('R2')
axes[1].legend()
axes[1].grid(True)

axes[2].plot(x_test, Y_test_original, label='Истинные значения', color='blue', alpha=0.6)
axes[2].plot(x_test, test_preds, label='Предсказания РНС', color='red', linestyle='dashed')
axes[2].set_title('Предсказание на тестовой выборке')
axes[2].set_xlabel('x')
axes[2].set_ylabel('y')
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.show()

# ------ БЕСПОЛЕЗНОЕ ПОСЛЕСЛОВИЕ (Сохранено с любовью) ------
# ПС, я делал лабы подряд, поэтому менять котов не буду
# На самом деле, РНС оказалась не такой страшной, как казалось. Ну, если, конечно, у меня всё корректно
# Тут, как я вижу, вообще сдвиг по фазе, как я понял, это не моя дрянная реализация
# А просто из-за наличия только двух нейронов скрытого слоя у НС "короткая память", и к последнему он забывает первый. Ладненько
# Главное - не забыть .unsqueeze(-1), чтобы превратить плоский вектор в последовательность
# Хотя я честно думал, что из-за добавления прошлого шага (я забыл, что хотел написать)
# И да, код раздулся еще сильнее. Но зато по красоте же
#  /\_/\
# ( o.o )
#  > ^ <
# ПС: потери с дропаутом всё еще творят магию, но мы уже привыкли
#        |\      _,,,---,,_
# ZZZzz  /,`.-'`'    -.  ;-;;,_
#       |,4-  ) )-,_. ,\ (  `'-'
#      '---''(_/--'  `-'\_)