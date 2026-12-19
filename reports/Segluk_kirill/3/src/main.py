import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    precision_score, recall_score, accuracy_score,
    classification_report, make_scorer
)

# 1. Загрузка данных
df = pd.read_csv('adult.csv')

X = df.drop('income', axis=1)
y = df['income'].str.strip().str.rstrip('.')

# 2. Обработка признаков
num_cols = X.select_dtypes(include='number').columns
cat_cols = X.select_dtypes(include=['object', 'str']).columns

preprocessor = ColumnTransformer([
    ('num', make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler()
    ), num_cols),

    ('cat', make_pipeline(
        SimpleImputer(strategy='most_frequent'),
        OneHotEncoder(handle_unknown='ignore')
    ), cat_cols)
])

# 3. Разделение данных
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.8,
    random_state=42, stratify=y
)

# 4. Обучение моделей
knn_model = make_pipeline(
    preprocessor,
    KNeighborsClassifier(n_neighbors=5)
)
knn_model.fit(X_train, y_train)
knn_pred = knn_model.predict(X_test)

tree_model = make_pipeline(
    preprocessor,
    DecisionTreeClassifier(random_state=42, max_depth=20)
)
tree_model.fit(X_train, y_train)
tree_pred = tree_model.predict(X_test)

svm_model = make_pipeline(
    preprocessor,
    LinearSVC(
        random_state=42,
        max_iter=3000,
        dual='auto'
    )
)
svm_model.fit(X_train, y_train)
svm_pred = svm_model.predict(X_test)

# 5. Сравнение моделей
for name, pred in [
    ('k-NN', knn_pred),
    ('Decision Tree', tree_pred),
    ('SVM', svm_pred)
]:
    print(f'\n{name}')
    print('Precision =', precision_score(
        y_test, pred, pos_label='>50K'
    ))
    print('Recall =', recall_score(
        y_test, pred, pos_label='>50K'
    ))
    print('Accuracy =', accuracy_score(y_test, pred))
    print(classification_report(y_test, pred))

# 6. Исследование k-NN при разных k
print('\nИсследование k-NN:')

precision = make_scorer(
    precision_score, pos_label='>50K'
)

for k in range(1, 22, 2):
    model = make_pipeline(
        preprocessor,
        KNeighborsClassifier(n_neighbors=k)
    )

    scores = cross_val_score(
        model, X_train, y_train,
        cv=5, scoring=precision
    )

    print(f'k = {k:2}: Precision = {scores.mean():.3f}')