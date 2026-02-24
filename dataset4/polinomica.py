import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

print("---------------------------------")
print("ANALISIS DEL DATASET4.csv")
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

# 5️⃣ Regresión lineal múltiple
X = ds4[["x1", "x2"]]
y = ds4["y"]

modelo = LinearRegression()
modelo.fit(X, y)

y_pred = modelo.predict(X)

print("\n--- RESULTADOS DEL MODELO ---")
print("Intercepto:", modelo.intercept_)
print("Coeficiente x1:", modelo.coef_[0])
print("Coeficiente x2:", modelo.coef_[1])

# 6️⃣ R²
r2 = r2_score(y, y_pred)
print("R² =", round(r2, 4))

# 7️⃣ Gráfico 3D con plano de regresión
x1_surf, x2_surf = np.meshgrid(
    np.linspace(ds4["x1"].min(), ds4["x1"].max(), 30),
    np.linspace(ds4["x2"].min(), ds4["x2"].max(), 30)
)

grid = np.c_[x1_surf.ravel(), x2_surf.ravel()]
y_surf = modelo.predict(grid)
y_surf = y_surf.reshape(x1_surf.shape)

fig2 = plt.figure()
ax2 = fig2.add_subplot(111, projection='3d')

ax2.scatter(ds4["x1"], ds4["x2"], ds4["y"], alpha=0.4)
ax2.plot_surface(x1_surf, x2_surf, y_surf, alpha=0.3)

ax2.set_xlabel("x1")
ax2.set_ylabel("x2")
ax2.set_zlabel("y")
ax2.set_title("Regresión Lineal Múltiple - Plano 3D")

plt.show()