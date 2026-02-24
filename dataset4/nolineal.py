import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from sklearn.svm import SVR
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

print("---------------------------------")
print("ANALISIS DEL DATASET4.csv - MODELO NO LINEAL (SVR)")
print("---------------------------------")

# 1️⃣ Cargar dataset
ds4 = pd.read_csv("dataset4.csv")

print("\nPrimeras filas del dataset:")
print(ds4.head())

print("\nEstructura del dataset:")
ds4.info()

print("\nResumen estadístico:")
print(ds4.describe())

print("\nDatos faltantes por variable:")
print(ds4.isnull().sum())

# 2️⃣ Gráfico de dispersión 3D - datos originales
fig1 = plt.figure()
ax1 = fig1.add_subplot(111, projection='3d')

ax1.scatter(ds4["x1"], ds4["x2"], ds4["y"])
ax1.set_xlabel("x1")
ax1.set_ylabel("x2")
ax1.set_zlabel("y")
ax1.set_title("Dataset 4 - Dispersión 3D (datos originales)")

plt.show()

# 3️⃣ Imputación (mediana)
ds4 = ds4.fillna(ds4.median(numeric_only=True))

print("\nDatos faltantes luego de la imputación:")
print(ds4.isnull().sum())

# 4️⃣ Matriz de correlación de Pearson
print("\nMatriz de correlación (Pearson):")
matriz_corr = ds4[["x1", "x2", "y"]].corr(method="pearson")
print(matriz_corr)

# 5️⃣ Variables
X = ds4[["x1", "x2"]].values
y = ds4["y"].values

# 🔹 Escalado (MUY IMPORTANTE en SVR)
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

# 6️⃣ Modelo NO LINEAL (SVR con kernel RBF)
modelo = SVR(kernel="rbf")
modelo.fit(X_scaled, y_scaled)

y_pred_scaled = modelo.predict(X_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

print("\n--- RESULTADOS DEL MODELO ---")

# 7️⃣ R²
r2 = r2_score(y, y_pred)
print("R² =", round(r2, 4))

# Correlación modelo
r_modelo = np.corrcoef(y, y_pred)[0, 1]
print("Correlación (y vs y_pred):", round(r_modelo, 4))

# 8️⃣ Superficie 3D del modelo
x1_surf, x2_surf = np.meshgrid(
    np.linspace(ds4["x1"].min(), ds4["x1"].max(), 40),
    np.linspace(ds4["x2"].min(), ds4["x2"].max(), 40)
)

grid = np.c_[x1_surf.ravel(), x2_surf.ravel()]
grid_scaled = scaler_X.transform(grid)

y_surf_scaled = modelo.predict(grid_scaled)
y_surf = scaler_y.inverse_transform(y_surf_scaled.reshape(-1, 1)).ravel()
y_surf = y_surf.reshape(x1_surf.shape)

fig2 = plt.figure()
ax2 = fig2.add_subplot(111, projection='3d')

ax2.scatter(ds4["x1"], ds4["x2"], ds4["y"], alpha=0.4)
ax2.plot_surface(x1_surf, x2_surf, y_surf, alpha=0.3)

ax2.set_xlabel("x1")
ax2.set_ylabel("x2")
ax2.set_zlabel("y")
ax2.set_title("Modelo No Lineal - SVR (Kernel RBF)")

plt.show()