import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

a_val = 0.3
b_val = 0.3
c_val = 0.07
d_val = 0.3
n_inputs = 10     
n_hidden = 4      

EPOCHS = 300
LR = 0.01
TRAIN_SHARE = 0.8 

x = np.linspace(0, 100, 1000)
y = a_val * np.cos(b_val * x) + c_val * np.sin(d_val * x)

X, Y = [], []
for i in range(len(y) - n_inputs):
    X.append(y[i:i + n_inputs])
    Y.append(y[i + n_inputs])

X = np.array(X)
Y = np.array(Y)

# Нормализация
x_scaler = MinMaxScaler()
y_scaler = MinMaxScaler()

X_scaled = x_scaler.fit_transform(X)
Y_scaled = y_scaler.fit_transform(Y.reshape(-1, 1)).ravel()

split_idx = int(len(X) * TRAIN_SHARE)
X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
Y_train, Y_test = Y_scaled[:split_idx], Y_scaled[split_idx:]

# Конвертация в тензоры PyTorch 
X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1) # (seq_len, 1, n_inputs)
Y_train_t = torch.tensor(Y_train, dtype=torch.float32).view(-1, 1)  # (seq_len, 1)
X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)

class MultiRecurrentRNN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        # Контекст: скрытое состояние (hidden) + выход (output)
        context_size = hidden_size + 1 
        
        self.hidden_layer = nn.Linear(input_size + context_size, hidden_size)
        self.act = nn.Sigmoid() # Сигмоида для скрытого слоя
        self.out_layer = nn.Linear(hidden_size, 1) # Линейная для выходного

    def forward(self, x_seq):
        seq_len = x_seq.shape[0]
        outputs = []
        
        # Инициализация контекста нулями
        h_t = torch.zeros(1, self.hidden_size)
        y_t = torch.zeros(1, 1)

        for t in range(seq_len):
            x_t = x_seq[t] # Текущий вход
            
            # Мультирекуррентность: объединяем вход, прошлое скрытое состояние и прошлый выход
            combined = torch.cat([x_t, h_t, y_t], dim=1)
            
            h_t = self.act(self.hidden_layer(combined))
            y_t = self.out_layer(h_t)
            
            outputs.append(y_t.unsqueeze(0))

        return torch.cat(outputs, dim=0)

model = MultiRecurrentRNN(input_size=n_inputs, hidden_size=n_hidden)
loss_fn = nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=LR)

losses = []
print("Начинаем обучение Мультирекуррентной сети...")
for epoch in range(EPOCHS):
    model.train()
    opt.zero_grad()
    
    pred = model(X_train_t)
    loss = loss_fn(pred, Y_train_t)
    
    loss.backward()
    opt.step()
    
    losses.append(loss.item())
    if (epoch + 1) % 50 == 0:
        print(f"Эпоха {epoch+1}/{EPOCHS}, Loss: {loss.item():.6f}")

model.eval()
with torch.no_grad():
    # Получаем предсказания на train для метрик
    train_pred_scaled = model(X_train_t).numpy().ravel()
    
    test_pred_scaled = []
    # Берем последнее реальное окно из train, чтобы начать прогноз
    last_window = torch.tensor(X_train[-1:], dtype=torch.float32).unsqueeze(1) 
    
    # Начинаем с последнего контекста из train
    h_t = torch.zeros(1, n_hidden)
    y_t = torch.zeros(1, 1)
    
    # Прогнозируем на длину тестовой выборки
    for i in range(len(Y_test)):
        x_t = last_window[:, 0, :]
        combined = torch.cat([x_t, h_t, y_t], dim=1)
        
        h_t = model.act(model.hidden_layer(combined))
        y_t = model.out_layer(h_t)
        
        test_pred_scaled.append(y_t.item())
        
        # Сдвигаем окно: убираем первый элемент, добавляем предсказанный
        last_window = torch.cat([last_window[:, :, 1:], y_t.unsqueeze(0)], dim=2)

# Возвращаем в исходный масштаб
train_pred = y_scaler.inverse_transform(train_pred_scaled.reshape(-1, 1)).ravel()
Y_train_real = y_scaler.inverse_transform(Y_train.reshape(-1, 1)).ravel()

test_pred = y_scaler.inverse_transform(np.array(test_pred_scaled).reshape(-1, 1)).ravel()
Y_test_real = y_scaler.inverse_transform(Y_test.reshape(-1, 1)).ravel()

print("\n" + "="*30)
print("ОЦЕНКА МУЛЬТИРЕКУРРЕНТНОЙ МОДЕЛИ")
print("="*30)
print("Метрики на тренировочной выборке:")
print(f"MSE : {mean_squared_error(Y_train_real, train_pred):.6e}")
print(f"RMSE: {np.sqrt(mean_squared_error(Y_train_real, train_pred)):.6f}")
print(f"R2  : {r2_score(Y_train_real, train_pred):.6f}")

print("\nМетрики на тестовой выборке:")
print(f"MSE : {mean_squared_error(Y_test_real, test_pred):.6e}")
print(f"RMSE: {np.sqrt(mean_squared_error(Y_test_real, test_pred)):.6f}")
print(f"R2  : {r2_score(Y_test_real, test_pred):.6f}")

plt.figure(figsize=(10, 4))
plt.plot(losses)
plt.yscale('log')
plt.title('Кривая обучения Мультирекуррентной сети (MSE)')
plt.xlabel('Эпоха'); plt.ylabel('MSE (log scale)')
plt.grid(True)
plt.show()

plt.figure(figsize=(12, 5))
# Ось X для train и test
train_x_axis = np.arange(len(Y_train_real))
test_x_axis_shifted = np.arange(len(Y_train_real), len(Y_train_real) + len(Y_test_real))

plt.plot(train_x_axis, Y_train_real, label='Эталон (Обучение)', color='blue', alpha=0.6)
plt.plot(train_x_axis, train_pred, '--', label='Мультирекуррентная сеть (Обучение)', color='cyan')

plt.plot(test_x_axis_shifted, Y_test_real, label='Эталон (Тест)', color='green')
plt.plot(test_x_axis_shifted, test_pred, '--', label='Мультирекуррентная сеть (Тест)', color='red')

plt.title('Результаты обучения и прогнозирования (Мультирекуррентная сеть)')
plt.xlabel('Шаг времени')
plt.ylabel('y')
plt.grid(True)
plt.legend()
plt.show()