
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report

data = pd.read_csv("glass.csv")

X = data.drop("Type", axis=1)
y = data["Type"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

models = {
    "k-NN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),

    "Decision Tree": make_pipeline(
        StandardScaler(),
        DecisionTreeClassifier(random_state=42)
    ),

    "SVM": make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf")
    )
}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    print("Модель:", name)

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    classes = [str(c) for c in sorted(y_test.unique())]

    worst_recall = min(report[c]["recall"] for c in classes)

    worst_classes = [
        c for c in classes
        if report[c]["recall"] == worst_recall
    ]

    print("Хуже всего определяются классы:", ", ".join(worst_classes))
    print("Наименьший Recall:", round(worst_recall, 3))
