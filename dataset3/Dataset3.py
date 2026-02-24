import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

print("---------------------------------")
print("ANALISIS DEL DATASET3.csv")
print("---------------------------------")

# 1. Cargar dataset
ds3 = pd.read_csv("dataset3.csv")

print("\nPrimeras filas del dataset:")
print(ds3.head())

print("\nEstructura del dataset:")
ds3.info()

print("\nResumen estadístico:")
print(ds3.describe())

print("\nDatos faltantes por variable:")
print(ds3.isnull().sum())

# 2. Gráfico de dispersión - datos originales
plt.figure()
plt.scatter(ds3.iloc[:, 0], ds3.iloc[:, 1], color="blue")
plt.xlabel("Variable X")
plt.ylabel("Variable Y")
plt.title("Dataset 3 - Dispersión (datos originales)")
plt.show()

# 3. Imputación (mediana)
ds3 = ds3.fillna(ds3.median(numeric_only=True))

print("\nDatos faltantes luego de la imputación:")
print(ds3.isnull().sum())

# 4. Gráfico de dispersión - datos imputados
plt.figure()
plt.scatter(ds3.iloc[:, 0], ds3.iloc[:, 1], color="green")
plt.xlabel("Variable X")
plt.ylabel("Variable Y")
plt.title("Dataset 3 - Dispersión (datos imputados)")
plt.show()

# 5. Correlación
print("\nMatriz de correlación:")
print(ds3.corr())

# 6. Regresión lineal
X = ds3.iloc[:, 0].values.reshape(-1, 1)
y = ds3.iloc[:, 1]

modelo = LinearRegression()
modelo.fit(X, y)

y_pred = modelo.predict(X)

plt.figure()
plt.scatter(X, y, color="blue", label="Datos observados")
plt.plot(X, y_pred, color="red", label="Regresión lineal")
plt.xlabel("Variable X")
plt.ylabel("Variable Y")
plt.title("Regresión lineal - Dataset 3")
plt.legend()
plt.show()

# 7. R²
r2 = r2_score(y, y_pred)
print("R² =", r2)
