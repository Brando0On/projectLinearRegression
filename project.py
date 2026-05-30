# Implementacion practica de IA: Regresion Lineal
# Tema: Prediccion de notas estudiantiles con datos simulados

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Crear datos simulados
np.random.seed(42)

n = 60
horas_estudio = np.random.uniform(1, 8, n)
asistencia = np.random.uniform(55, 100, n)
tareas_entregadas = np.random.randint(3, 11, n)

# Formula simulada: nota final depende de las variables + ruido
ruido = np.random.normal(0, 0.7, n)
nota_final = (1.15 * horas_estudio) + (0.055 * asistencia) + (0.42 * tareas_entregadas) + ruido
nota_final = np.clip(nota_final, 0, 20)  # notas entre 0 y 20

datos = pd.DataFrame({
    "horas_estudio": horas_estudio.round(2),
    "asistencia": asistencia.round(2),
    "tareas_entregadas": tareas_entregadas,
    "nota_final": nota_final.round(2)
})

datos.to_csv("datos_estudiantes_simulados.csv", index=False)

# 2. Separar variables independientes y dependiente
X = datos[["horas_estudio", "asistencia", "tareas_entregadas"]]
y = datos["nota_final"]

# 3. Dividir datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 4. Entrenar modelo
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5. Realizar predicciones
y_pred = modelo.predict(X_test)

# 6. Evaluar resultados
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("=== IMPLEMENTACION DE REGRESION LINEAL ===")
print("Tema: Prediccion de notas estudiantiles")
print("\nPrimeros datos utilizados:")
print(datos.head(10))

print("\nCoeficientes del modelo:")
for nombre, coef in zip(X.columns, modelo.coef_):
    print(f"{nombre}: {coef:.4f}")
print(f"Intercepto: {modelo.intercept_:.4f}")

print("\nMetricas de evaluacion:")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2: {r2:.2f}")

# 7. Ejemplo de prediccion nueva
nuevo_estudiante = pd.DataFrame({
    "horas_estudio": [6],
    "asistencia": [90],
    "tareas_entregadas": [9]
})
prediccion = modelo.predict(nuevo_estudiante)[0]
print("\nPrediccion para un estudiante nuevo:")
print("Horas de estudio: 6 | Asistencia: 90% | Tareas entregadas: 9")
print(f"Nota final estimada: {prediccion:.2f}/20")

# 8. Grafico de valores reales vs predichos
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()])
plt.xlabel("Notas reales")
plt.ylabel("Notas predichas")
plt.title("Regresion Lineal: notas reales vs predichas")
plt.grid(True)
plt.tight_layout()
plt.savefig("grafico_notas_reales_vs_predichas.png", dpi=160)
plt.show()

# 9. Grafico de horas de estudio vs nota final
plt.figure(figsize=(8, 5))
plt.scatter(datos["horas_estudio"], datos["nota_final"])
plt.xlabel("Horas de estudio")
plt.ylabel("Nota final")
plt.title("Relacion entre horas de estudio y nota final")
plt.grid(True)
plt.tight_layout()
plt.savefig("grafico_horas_vs_nota.png", dpi=160)
plt.show()
