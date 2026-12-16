
import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

torch.manual_seed(42)
np.random.seed(42)

data = pd.read_csv("glass.csv")

X = data.drop("Type", axis=1).values
y = data["Type"].values

encoder = LabelEncoder()
y = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


class NeuralNetwork(nn.Module):
    def __init__(self, architecture):
        super().__init__()

        if architecture == 1:
            self.layers = nn.Sequential(
                nn.Linear(9, 10),
                nn.ReLU(),
                nn.Linear(10, 10),
                nn.ReLU(),
                nn.Linear(10, 6)
            )
        else:
            self.layers = nn.Sequential(
                nn.Linear(9, 20),
                nn.ReLU(),
                nn.Linear(20, 6)
            )

    def forward(self, x):
        return self.layers(x)


def train_model(architecture, name):
    model = NeuralNetwork(architecture)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(300):
        model.train()

        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)

        loss.backward()
        optimizer.step()

    model.eval()

    with torch.no_grad():
        predictions = model(X_test).argmax(dim=1).numpy()

    accuracy = accuracy_score(y_test.numpy(), predictions)

    print(name)

    print("Accuracy:", round(accuracy, 4))
    print("\nClassification Report:")

    print(classification_report(
        y_test.numpy(),
        predictions,
        labels=np.arange(len(encoder.classes_)),
        target_names=[str(c) for c in encoder.classes_],
        zero_division=0
    ))

    return accuracy


accuracy_1 = train_model(
    1,
    "Два скрытых слоя по 10 нейронов"
)

accuracy_2 = train_model(
    2,
    "Один скрытый слой из 20 нейронов"
)

print("\nСРАВНЕНИЕ АРХИТЕКТУР")
print("Два слоя по 10 нейронов:", round(accuracy_1, 4))
print("Один слой из 20 нейронов:", round(accuracy_2, 4))

if accuracy_1 > accuracy_2:
    print("Лучшая архитектура: два скрытых слоя по 10 нейронов")
elif accuracy_2 > accuracy_1:
    print("Лучшая архитектура: один скрытый слой из 20 нейронов")
else:
    print("Обе архитектуры показали одинаковую точность")
