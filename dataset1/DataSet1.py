import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

print("---------------------------------")
print("ANALISIS DEL DATASET1.csv")
print("---------------------------------")

# =========================
# 1️⃣ Cargar dataset
# =========================
ds1 = pd.read_csv("dataset1.csv")

# =========================
# 2️⃣ Información general
# =========================
print("\nPrimeras filas:")
print(ds1.head())

print("\nEstructura:")
ds1.info()

print("\nResumen estadístico:")
print(ds1.describe())

print("\nDatos faltantes por variable:")
print(ds1.isnull().sum())

# =========================
# 3️⃣ Identificar valores faltantes
# =========================
cantidad_faltantes = ds1["Y"].isna().sum()
total_observaciones = len(ds1)
porcentaje_faltantes = (cantidad_faltantes / total_observaciones) * 100

print("\nCantidad total de observaciones:", total_observaciones)
print("Cantidad de valores faltantes en Y:", cantidad_faltantes)
print("Porcentaje de valores faltantes: {:.2f}%".format(porcentaje_faltantes))

# =========================
# 4️⃣ Regresión SIN valores faltantes
# =========================
ds1_sin_nan = ds1.dropna(subset=["Y"])

X_sin = ds1_sin_nan[["X"]]
y_sin = ds1_sin_nan["Y"]

modelo_sin = LinearRegression()
modelo_sin.fit(X_sin, y_sin)

y_pred_sin = modelo_sin.predict(X_sin)

pendiente_sin = modelo_sin.coef_[0]
intercepto_sin = modelo_sin.intercept_
r2_sin = r2_score(y_sin, y_pred_sin)

print("\n--- MODELO SIN VALORES FALTANTES ---")
print(f"Ecuación: Y = {pendiente_sin:.2f}X + {intercepto_sin:.2f}")
print(f"R²: {r2_sin:.4f}")

# =========================
# 5️⃣ Imputación con mediana
# =========================
mediana_y = ds1["Y"].median()
ds1_imputado = ds1.copy()
ds1_imputado["Y"] = ds1_imputado["Y"].fillna(mediana_y)

print("\nDatos faltantes luego de imputar:")
print(ds1_imputado.isnull().sum())

# =========================
# 6️⃣ Regresión CON imputación
# =========================
X_imp = ds1_imputado[["X"]]
y_imp = ds1_imputado["Y"]

modelo_imp = LinearRegression()
modelo_imp.fit(X_imp, y_imp)

y_pred_imp = modelo_imp.predict(X_imp)

pendiente_imp = modelo_imp.coef_[0]
intercepto_imp = modelo_imp.intercept_
r2_imp = r2_score(y_imp, y_pred_imp)

print("\n--- MODELO CON IMPUTACIÓN (mediana) ---")
print(f"Ecuación: Y = {pendiente_imp:.2f}X + {intercepto_imp:.2f}")
print(f"R²: {r2_imp:.4f}")

# =========================
# 7️⃣ Gráficos comparativos
# =========================

# Gráfico sin NaN
plt.figure()
plt.scatter(X_sin, y_sin)
plt.plot(X_sin, y_pred_sin)
plt.title("Regresión lineal - Sin valores faltantes")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

# Gráfico con imputación
plt.figure()
plt.scatter(X_imp, y_imp)
plt.plot(X_imp, y_pred_imp)
plt.title("Regresión lineal - Con imputación (mediana)")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()