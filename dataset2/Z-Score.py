import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy import stats

print("---------------------------------")
print("ANALISIS DEL DATASET2.csv - Z SCORE")
print("---------------------------------")

# =========================
# 1️⃣ Cargar dataset
# =========================
ds2 = pd.read_csv("dataset2.csv")

print("\nTotal de observaciones:", len(ds2))

# =========================
# 2️⃣ Detectar outliers con Z-Score
# =========================

z_scores = np.abs(stats.zscore(ds2["Y"]))
umbral = 2.5

outliers_z = ds2[z_scores > umbral]
ds2_limpio = ds2[z_scores <= umbral]

print("\nCantidad de valores eliminados:", len(outliers_z))
print("Porcentaje:", round(len(outliers_z) / len(ds2) * 100, 2), "%")

print("\nIndices eliminados:")
print(outliers_z.index.tolist())

print("\nValores eliminados (X,Y):")
print(outliers_z[["X", "Y"]])

# =========================
# 🔹 CORRELACIÓN DE PEARSON
# =========================

r_original = ds2["X"].corr(ds2["Y"])
r_limpio = ds2_limpio["X"].corr(ds2_limpio["Y"])

print("\nCorrelación de Pearson (datos originales):", round(r_original, 4))
print("Correlación de Pearson (sin outliers - ZScore):", round(r_limpio, 4))

# =========================
# 3️⃣ Regresión con TODOS los datos
# =========================

X_original = ds2[["X"]]
y_original = ds2["Y"]

modelo_original = LinearRegression()
modelo_original.fit(X_original, y_original)

y_pred_original = modelo_original.predict(X_original)
r2_original = r2_score(y_original, y_pred_original)

# =========================
# 4️⃣ Regresión SIN outliers
# =========================

X_limpio = ds2_limpio[["X"]]
y_limpio = ds2_limpio["Y"]

modelo_limpio = LinearRegression()
modelo_limpio.fit(X_limpio, y_limpio)

y_pred_limpio = modelo_limpio.predict(X_limpio)
r2_limpio = r2_score(y_limpio, y_pred_limpio)

print("\n--- MODELO ORIGINAL ---")
print("Pendiente:", modelo_original.coef_[0])
print("Intercepto:", modelo_original.intercept_)
print("R²:", r2_original)

print("\n--- MODELO SIN OUTLIERS (Z-Score) ---")
print("Pendiente:", modelo_limpio.coef_[0])
print("Intercepto:", modelo_limpio.intercept_)
print("R²:", r2_limpio)

# =========================
# 📊 TABLA COMPARATIVA
# =========================

tabla = pd.DataFrame({
    "Modelo": ["Original", "Sin Outliers (Z-Score)"],
    "Correlación (r)": [r_original, r_limpio],
    "R²": [r2_original, r2_limpio]
})

print("\nTabla comparativa:")
print(tabla)

# =========================
# 5️⃣ Gráfico mostrando outliers en rojo
# =========================

plt.figure()
plt.scatter(ds2["X"], ds2["Y"], alpha=0.5, label="Datos originales")
plt.scatter(outliers_z["X"], outliers_z["Y"], color="red", label="Outliers")
plt.plot(ds2["X"], y_pred_original, color="black", label="Regresión original")
plt.title("Detección de Outliers (Z-Score)")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.show()

# =========================
# 6️⃣ Gráfico final limpio
# =========================

plt.figure()
plt.scatter(ds2_limpio["X"], ds2_limpio["Y"], color="green", alpha=0.6, label="Datos limpios")
plt.plot(ds2_limpio["X"], y_pred_limpio, color="red", label="Regresión limpia")
plt.title("Regresión sin valores atípicos (Z-Score)")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.show()