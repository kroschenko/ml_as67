
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["figure.figsize"] = (10, 6)

df = pd.read_csv("Melbourne_housing.csv", low_memory=False)

missing_values = df.isnull().sum()
column_to_drop = missing_values.idxmax()

print("Столбец с наибольшим количеством пропусков:")
print(column_to_drop, "-", missing_values[column_to_drop])

df = df.drop(columns=[column_to_drop])

df = df.dropna(subset=["Price"])

print("\nРазмер датасета после очистки:", df.shape)

plt.figure(figsize=(10, 6))
plt.hist(df["Price"], bins=50, edgecolor="black", alpha=0.8)
plt.title("Распределение цен на недвижимость в Мельбурне")
plt.xlabel("Цена недвижимости (AUD)")
plt.ylabel("Количество домов")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

top_suburbs = df["Suburb"].value_counts().head(5)

print("\nПять самых популярных пригородов:")
print(top_suburbs)

average_prices = (
    df[df["Suburb"].isin(top_suburbs.index)]
    .groupby("Suburb")["Price"]
    .mean()
    .reindex(top_suburbs.index)
)

print("\nСредняя цена недвижимости:")
print(average_prices)

df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
df["YearBuilt"] = pd.to_numeric(df["YearBuilt"], errors="coerce")

df["PropertyAge"] = df["Date"].dt.year - df["YearBuilt"]

print("\nНовый признак PropertyAge:")
print(df[["YearBuilt", "PropertyAge"]].head(10))

df = pd.get_dummies(
    df,
    columns=["Type"],
    prefix="Type",
    dtype=int
)

print("\nДанные после One-Hot Encoding:")
print(df.head())

print("\nИтоговый размер датасета:", df.shape)
