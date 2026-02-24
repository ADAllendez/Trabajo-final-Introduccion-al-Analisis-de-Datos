import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

print("---------------------------------")
print("ANALISIS DEL DATASET2.csv")
print("---------------------------------")

# =========================
# 1️⃣ Cargar dataset
# =========================
ds2 = pd.read_csv("dataset2.csv")

print("\nTotal de observaciones:", len(ds2))

print("\nPrimeras filas del dataset:")
print(ds2.head())

print("\nEstructura del dataset:")
ds2.info()

print("\nResumen estadístico:")
print(ds2.describe())

print("\nDatos faltantes reales por variable:")
print(ds2.isnull().sum())


# =========================
# 2️⃣ Detectar valores extremos (IQR sobre Y)
# =========================

Q1 = ds2.iloc[:, 1].quantile(0.25)
Q3 = ds2.iloc[:, 1].quantile(0.75)
IQR = Q3 - Q1

limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR

valores_faltantes = ds2[
    (ds2.iloc[:, 1] < limite_inferior) |
    (ds2.iloc[:, 1] > limite_superior)
]

ds2_limpio = ds2[
    (ds2.iloc[:, 1] >= limite_inferior) &
    (ds2.iloc[:, 1] <= limite_superior)
]

print("\nCantidad de valores faltantes detectados:", len(valores_faltantes))

porcentaje = (len(valores_faltantes) / len(ds2)) * 100
print("Porcentaje que representan:", round(porcentaje, 2), "%")


# =========================
# 🔹 CORRELACIÓN DE PEARSON
# =========================

# Con todos los datos
r_original = ds2.iloc[:, 0].corr(ds2.iloc[:, 1])
print("\nCorrelación de Pearson (datos originales):", round(r_original, 4))

# Sin outliers
r_limpio = ds2_limpio.iloc[:, 0].corr(ds2_limpio.iloc[:, 1])
print("Correlación de Pearson (sin outliers - IQR):", round(r_limpio, 4))


# =========================
# 3️⃣ Regresión con TODOS los datos
# =========================

X_original = ds2.iloc[:, 0].values.reshape(-1, 1)
y_original = ds2.iloc[:, 1]

modelo_original = LinearRegression()
modelo_original.fit(X_original, y_original)

y_pred_original = modelo_original.predict(X_original)
r2_original = r2_score(y_original, y_pred_original)

print("\n--- MODELO ORIGINAL ---")
print("Pendiente:", modelo_original.coef_[0])
print("Intercepto:", modelo_original.intercept_)
print("R²:", r2_original)


# =========================
# 4️⃣ Regresión SIN valores faltantes
# =========================

X_limpio = ds2_limpio.iloc[:, 0].values.reshape(-1, 1)
y_limpio = ds2_limpio.iloc[:, 1]

modelo_limpio = LinearRegression()
modelo_limpio.fit(X_limpio, y_limpio)

y_pred_limpio = modelo_limpio.predict(X_limpio)
r2_limpio = r2_score(y_limpio, y_pred_limpio)

print("\n--- MODELO SIN VALORES FALTANTES ---")
print("Pendiente:", modelo_limpio.coef_[0])
print("Intercepto:", modelo_limpio.intercept_)
print("R²:", r2_limpio)


# =========================
# 5️⃣ Gráficos comparativos
# =========================

# Datos originales
plt.figure()
plt.scatter(X_original, y_original, color="blue", alpha=0.6, label="Datos")
plt.plot(X_original, y_pred_original, color="red", label="Regresión")
plt.title("Regresión con todos los datos")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.show()

# Datos limpios
plt.figure()
plt.scatter(X_limpio, y_limpio, color="green", alpha=0.6, label="Datos sin outliers")
plt.plot(X_limpio, y_pred_limpio, color="red", label="Regresión")
plt.title("Regresión sin valores faltantes")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.show()