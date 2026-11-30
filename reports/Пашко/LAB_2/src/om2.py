
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

plt.rcParams["figure.figsize"] = (10, 6)

df = pd.read_csv("In-Depth Twitter Retweet Analysis Dataset.csv")

features = ["reach", "likes", "klout"]

X = df[features]
y = df["retweetcount"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("1. Результаты линейной регрессии")
print("R2:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

plt.figure(figsize=(10, 6))
plt.scatter(df["reach"], df["retweetcount"], alpha=0.5)
plt.title("Зависимость количества ретвитов от количества подписчиков")
plt.xlabel("Количество подписчиков (Reach)")
plt.ylabel("Количество ретвитов")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


credit = pd.read_csv("creditcard.csv")

X = credit.drop(columns=["Class"])
y = credit["Class"].astype(int)

print("\n2. Распределение классов")
print(y.value_counts())

print("\nПроцентное распределение классов")
print(y.value_counts(normalize=True) * 100)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight="balanced")
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n3. Результаты логистической регрессии")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))

print("\n4. Матрица ошибок")

cm = confusion_matrix(y_test, y_pred)

print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Обычная транзакция", "Мошенничество"]
)

disp.plot(cmap="Blues", values_format="d")
plt.title("Матрица ошибок")
plt.tight_layout()
plt.show()
