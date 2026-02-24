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
df = pd.read_csv("dataset1.csv")

# =========================
# 2️⃣ Información general
# =========================
print("\nPrimeras filas:")
print(df.head())

print("\nEstructura:")
df.info()

print("\nResumen estadístico:")
print(df.describe())

print("\nDatos faltantes por variable:")
print(df.isnull().sum())

# =========================
# 3️⃣ Cálculo de faltantes
# =========================
total_observaciones = len(df)
cantidad_faltantes = df["Y"].isna().sum()
porcentaje_faltantes = (cantidad_faltantes / total_observaciones) * 100

print("\nCantidad total de observaciones:", total_observaciones)
print("Cantidad de valores faltantes en Y:", cantidad_faltantes)
print("Porcentaje de valores faltantes: {:.2f}%".format(porcentaje_faltantes))

# =========================
# 4️⃣ GRÁFICO 1 - Valores originales
# =========================
plt.figure()
plt.scatter(df["X"], df["Y"])
plt.title("Dataset 1 - Valores originales")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

# =========================
# 5️⃣ Imputación con mediana
# =========================
mediana_y = df["Y"].median()

df_imputado = df.copy()
df_imputado["Y"] = df_imputado["Y"].fillna(mediana_y)

print("\nDatos faltantes luego de imputar:")
print(df_imputado.isnull().sum())

# =========================
# 6️⃣ GRÁFICO 2 - Originales vs Imputados
# =========================
plt.figure()

df_originales = df.dropna(subset=["Y"])
plt.scatter(df_originales["X"], df_originales["Y"])

df_faltantes = df[df["Y"].isna()]
plt.scatter(df_faltantes["X"], [mediana_y]*len(df_faltantes))

plt.title("Originales vs Imputados (mediana)")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

# =========================
# 7️⃣ MATRIZ DE CORRELACIÓN
# =========================

# Datos sin valores faltantes
df_sin_nan = df.dropna(subset=["Y"])

print("\n--- MATRIZ DE CORRELACIÓN (Original - sin NaN) ---")
corr_original = df_sin_nan[["X", "Y"]].corr(method="pearson")
print(corr_original)

print("\n--- MATRIZ DE CORRELACIÓN (Con imputación) ---")
corr_imputado = df_imputado[["X", "Y"]].corr(method="pearson")
print(corr_imputado)

# =========================
# 8️⃣ MODELO SIN VALORES FALTANTES
# =========================
X_sin = df_sin_nan[["X"]]
y_sin = df_sin_nan["Y"]

modelo_sin = LinearRegression()
modelo_sin.fit(X_sin, y_sin)

y_pred_sin = modelo_sin.predict(X_sin)
r2_sin = r2_score(y_sin, y_pred_sin)

print("\n--- MODELO SIN VALORES FALTANTES ---")
print("Ecuación: Y = {:.2f}X + {:.2f}".format(modelo_sin.coef_[0], modelo_sin.intercept_))
print("R²: {:.4f}".format(r2_sin))

plt.figure()
plt.scatter(df_sin_nan["X"], df_sin_nan["Y"])
plt.plot(df_sin_nan["X"], y_pred_sin)
plt.title("Regresión lineal SIN valores imputados")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

# =========================
# 9️⃣ MODELO CON IMPUTACIÓN
# =========================
X_imp = df_imputado[["X"]]
y_imp = df_imputado["Y"]

modelo_imp = LinearRegression()
modelo_imp.fit(X_imp, y_imp)

y_pred_imp = modelo_imp.predict(X_imp)
r2_imp = r2_score(y_imp, y_pred_imp)

print("\n--- MODELO CON IMPUTACIÓN (mediana) ---")
print("Ecuación: Y = {:.2f}X + {:.2f}".format(modelo_imp.coef_[0], modelo_imp.intercept_))
print("R²: {:.4f}".format(r2_imp))

plt.figure()
plt.scatter(df_imputado["X"], df_imputado["Y"])
plt.plot(df_imputado["X"], y_pred_imp)
plt.title("Regresión lineal con imputación (mediana)")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()