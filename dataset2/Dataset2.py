import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

print("---------------------------------")
print("ANALISIS DEL DATASET2.csv")
print("---------------------------------")

# 1. Cargar dataset
ds2 = pd.read_csv("dataset2.csv")

print("\nPrimeras filas del dataset:")
print(ds2.head())

print("\nEstructura del dataset:")
ds2.info()

print("\nResumen estadístico:")
print(ds2.describe())

print("\nDatos faltantes por variable:")
print(ds2.isnull().sum())

# =========================
# Gráfico de dispersión - datos originales
# =========================
plt.figure()
plt.scatter(ds2.iloc[:, 0], ds2.iloc[:, 1], color="blue", alpha=0.7)
plt.xlabel("Variable 1")
plt.ylabel("Variable 2")
plt.title("Dataset 2 - Dispersión (datos originales)")
plt.show()

# =========================
# Imputación de valores faltantes (mediana)
# =========================
ds2 = ds2.fillna(ds2.median(numeric_only=True))

print("\nDatos faltantes luego de la imputación:")
print(ds2.isnull().sum())

# =========================
# Gráfico de dispersión - datos imputados
# =========================
plt.figure()
plt.scatter(ds2.iloc[:, 0], ds2.iloc[:, 1], color="green", alpha=0.7)
plt.xlabel("Variable 1")
plt.ylabel("Variable 2")
plt.title("Dataset 2 - Dispersión (datos imputados)")
plt.show()

# =========================
# Correlación
# =========================
print("\nMatriz de correlación:")
print(ds2.corr())

# =========================
# Regresión lineal
# =========================
X = ds2.iloc[:, 0].values.reshape(-1, 1)
y = ds2.iloc[:, 1]

modelo = LinearRegression()
modelo.fit(X, y)

y_pred = modelo.predict(X)

# Gráfico de regresión
plt.figure()
plt.scatter(X, y, color="blue", label="Datos observados")
plt.plot(X, y_pred, color="red", linewidth=2, label="Regresión lineal")
plt.xlabel("Variable 1")
plt.ylabel("Variable 2")
plt.title("Regresión lineal - Dataset 2")
plt.legend()
plt.show()

# =========================
# Evaluación del modelo
# =========================
r2 = r2_score(y, y_pred)
print("R² =", r2)