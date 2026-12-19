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

# Фиксируем сиды для воспроизводимости
torch.manual_seed(42)
np.random.seed(42)


# - 1. ГЕНЕРАЦИЯ ДАННЫХ -
# Начильная функция по условию
def generate_data(x):
    return 0.1 * np.cos(0.1 * x) + 0.05 * np.sin(0.1 * x)

n_inputs = 6  # Кол-во входов ИНС
n_hidden = 2  # Кол-во НЭ в скрытом слое
x = np.linspace(0, 500, 2000)
y = generate_data(x)

# -- 2. ПОДГОТОВКА ДАННЫХ (СКОЛЬЗЯЩЕЕ ОКНО И РАЗБИЕНИЕ) --
# И, кстати, я узнал, почему все пишут Y_..., X_..., то есть с большой буквы
# Это, по типу, для двумерных массивов. А с маленькой буквы используется для векторов
x_data = []
y_data = []
# Сохраняются точки для графика
x_target = []
# А вообще, я после разбиения на три выборки всё таки добавлю большую букву, а маленькую оставлю для графика
# Всё равно для нижнего подчёркивания нужен шифт

for i in range(len(y) - n_inputs):
    # Берём сразу 6 точек, т.к. нужно 6 точек на вход подать 
    # Ну, и создаём некий "буфер" размером в 6 точек, т.к. для предсказания и нужны 6 точек
    x_data.append(y[i:i + n_inputs])
    y_data.append(y[i + n_inputs])
    x_target.append(x[i + n_inputs])

x_data = np.array(x_data)
y_data = np.array(y_data).reshape(-1, 1)
x_target = np.array(x_target)

# Разбиваем, как всегда, на три категории
# Сначала отделяем test
X_train_val, X_test, Y_train_val, Y_test, x_train_val, x_test = train_test_split(
    x_data, y_data, x_target, test_size=0.15, random_state=42, shuffle=False
)
# Затем отделяем val от train
X_train, X_val, Y_train, Y_val, x_train, x_val = train_test_split(
    X_train_val, Y_train_val, x_train_val, test_size=0.176, random_state=42, shuffle=False
)

# Используем Стандартизацию (StandardScaler), так как данные имеют отрицательные значения
scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
Y_train_scaled = scaler_Y.fit_transform(Y_train)

X_val_scaled = scaler_X.transform(X_val)
Y_val_scaled = scaler_Y.transform(Y_val)

X_test_scaled = scaler_X.transform(X_test)
Y_test_scaled = scaler_Y.transform(Y_test)

# Перевод в тензоры PyTorch, в
X_train_t = torch.FloatTensor(X_train_scaled)
Y_train_t = torch.FloatTensor(Y_train_scaled)
X_val_t = torch.FloatTensor(X_val_scaled)
Y_val_t = torch.FloatTensor(Y_val_scaled)
X_test_t = torch.FloatTensor(X_test_scaled)
Y_test_t = torch.FloatTensor(Y_test_scaled)

train_dataset = TensorDataset(X_train_t, Y_train_t)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)


# --- 3. АРХИТЕКТУРА НЕЙРОННОЙ СЕТИ ---
class NonlinearANN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(NonlinearANN, self).__init__()
        self.hidden = nn.Linear(input_size, hidden_size)
        self.sigmoid = nn.Sigmoid()
        # Добавляем Dropout (10%), это не нужно тут, скорее всего, но чисто для обучения
        self.dropout = nn.Dropout(p=0.1)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.hidden(x)
        x = self.sigmoid(x)
        x = self.dropout(x)
        x = self.output(x)
        return x


model = NonlinearANN(n_inputs, n_hidden)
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

print("Начинаем обучение...")
for epoch in range(epochs):
    # Режим обучения (включает Dropout)
    model.train()
    epoch_train_loss = 0
    for batch_X, batch_Y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        # Я так и не понял, откуда такая большая потеря, в валидационной такой проблемы нет
        # А, пару минут подумав, нужно было сначала без дропаут делать, и я бы сразу понял прикол
        # В общем, потери связаны с дропаут! Как я сразу-то не понял
        loss = criterion(outputs, batch_Y)
        loss.backward()
        optimizer.step()
        epoch_train_loss += loss.item()

    train_loss_history.append(epoch_train_loss / len(train_loader))

    # Режим оценки (выключает Dropout)
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val_t)
        val_loss = criterion(val_outputs, Y_val_t).item()
        val_loss_history.append(val_loss)

        # Расчет метрики Accuracy (используем R2 для регрессии)
        # Просто я в прошлой лабе намучался с этой Accuracy
        train_preds = model(X_train_t).numpy()
        val_preds = val_outputs.numpy()

        train_r2_history.append(r2_score(Y_train_scaled, train_preds))
        val_r2_history.append(r2_score(Y_val_scaled, val_preds))

    # Сохраняем веса лучшей эпохи (на основе ошибки валидации)
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_weights = copy.deepcopy(model.state_dict())

    if (epoch + 1) % 100 == 0:
        print(
            f"Эпоха [{epoch + 1}/{epochs}], Train Loss: {train_loss_history[-1]:.5f}, "
            f"Val Loss: {val_loss:.5f}, Val R2: {val_r2_history[-1]:.4f}")

# Загружаем лучшие веса
model.load_state_dict(best_model_weights)
model.eval()

# ----- 5. ОЦЕНКА И ВИЗУАЛИЗАЦИЯ -----
# Вот тут я разойдусь, пожалуй
with torch.no_grad():
    test_preds_scaled = model(X_test_t).numpy()

# Возвращаем в исходный масштаб
test_preds = scaler_Y.inverse_transform(test_preds_scaled)
Y_test_original = scaler_Y.inverse_transform(Y_test_scaled)

# Расчет финальных метрик на тесте
test_mse = mean_squared_error(Y_test_original, test_preds)
test_r2 = r2_score(Y_test_original, test_preds)
print(f"\n--- Результаты на ТЕСТОВОЙ выборке (Лучшая эпоха) ---")
print(f"MSE: {test_mse:.6f}")
print(f"Accuracy (R2 Score): {test_r2:.4f}")

# Построение графиков
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# График 1: Loss
# Я не понял прикола, почему потери на валидационной выборке так быстро опускаются?
# Разве не должно такое быть с обучающей выборкой?
axes[0].plot(train_loss_history, label='Train Loss', color='blue')
axes[0].plot(val_loss_history, label='Validation Loss', color='orange')
axes[0].set_title('Функция потерь (MSE)')
axes[0].set_xlabel('Эпоха')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True)

# График 2: ТОчность (R2 Score)
axes[1].plot(train_r2_history, label='Train R2', color='green')
axes[1].plot(val_r2_history, label='Validation R2', color='red')
# Добавляем точку теста
axes[1].scatter(epochs, test_r2, color='black', label='Test R2 (Точка)', zorder=5)
axes[1].set_title('Метрика качества (R2 Score)')
axes[1].set_xlabel('Эпоха')
axes[1].set_ylabel('R2')
axes[1].legend()
axes[1].grid(True)

# График 3: Предсказание на тесте
axes[2].plot(x_test, Y_test_original, label='Истинные значения', color='blue', alpha=0.6)
axes[2].plot(x_test, test_preds, label='Предсказания ИНС', color='red', linestyle='dashed')
axes[2].set_title('Предсказание на тестовой выборке')
axes[2].set_xlabel('x')
axes[2].set_ylabel('y')
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.show()

# ------ БЕСПОЛЕЗНОЕ ПОСЛЕСЛОВИЕ ------
# На самом деле после перехода на пайторч я разницы не почуствовал по-простоте.
# Но вроде обучаться стала быстрее нейросеть. Хотя, может это я что-то не так раньше делал
# И блин, откуда у меня 200 строк, графики 50, то есть на обучение 150, я же тоже самое что в 4ой делал
# Так почему код так раздулся, вроде комментариями не спамил. Я, конечно, всё по красоте сделал, но всё равно 0_о
#  /\_/\
# ( o.o )
#  > ^ <
# ПС: я понял, что я дурак, и что потери, очевидно, возникают из-за dropout, а в валидационной нет
# Так как я там выключал его. Ниже -> чисто я сейчас
#        |\      _,,,---,,_
# ZZZzz  /,`.-'`'    -.  ;-;;,_
#       |,4-  ) )-,_. ,\ (  `'-'
#      '---''(_/--'  `-'\_)
