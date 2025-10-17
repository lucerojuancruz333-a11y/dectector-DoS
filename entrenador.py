#libreria: pip install pandas numpy scikit-learn joblib matplotlib
import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt


from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report


# -------------------------
# Configuración / Paths
# -------------------------
DATASET_PATH = 'dataset_dos.csv'
MODELO_PATH = 'modelo_dos.pkl'
SCALER_PATH = 'scaler_dos.pkl'
RANDOM_STATE = 42
TEST_SIZE = 0.3


# -------------------------
# Cargar dataset
# -------------------------
if not os.path.exists(DATASET_PATH):
    raise SystemExit(f"[ERROR] No se encuentra {DATASET_PATH}. Generá el dataset antes.")


df = pd.read_csv(DATASET_PATH)
print(f"[*] Dataset cargado: {len(df)} registros")


# -------------------------
# Features y etiqueta
# -------------------------
FEATURE_COLS = ['duracion', 'bytes_enviados', 'bytes_recibidos', 'paquetes']
TARGET_COL = 'es_ataque_dos'


X = df[FEATURE_COLS]
y = df[TARGET_COL]


# -------------------------
# División train/test
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"[*] Split: {len(X_train)} train / {len(X_test)} test")


# -------------------------
# Escalado
# -------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Guardar scaler
joblib.dump(scaler, SCALER_PATH)
print(f"[+] Scaler guardado en: {SCALER_PATH}")


# -------------------------
# Entrenamiento
# -------------------------
modelo = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
modelo.fit(X_train_scaled, y_train)
joblib.dump(modelo, MODELO_PATH)
print(f"[+] Modelo entrenado y guardado en: {MODELO_PATH}")


# -------------------------
# Predicción y métricas
# -------------------------
y_pred = modelo.predict(X_test_scaled)
y_proba = modelo.predict_proba(X_test_scaled)[:, 1]  # probabilidad de clase 1


cm = confusion_matrix(y_test, y_pred)
print("\n--- Matriz de Confusión ---")
print(cm)
print("\n--- Reporte de Clasificación ---")
print(classification_report(y_test, y_pred, target_names=['Normal (0)', 'Ataque DoS (1)']))


# -------------------------
# Importancia de características
# -------------------------
importances = modelo.feature_importances_
for feat, imp in zip(FEATURE_COLS, importances):
    print(f"{feat}: {imp:.4f}")


# -------------------------
# Gráficos
# -------------------------
# 1) Matriz de confusión (gráfico)
plt.figure(figsize=(6,5))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Matriz de Confusión")
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ['Normal (0)', 'Ataque (1)'])
plt.yticks(tick_marks, ['Normal (0)', 'Ataque (1)'])
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black", fontsize=14)
plt.ylabel('Etiqueta real')
plt.xlabel('Predicción')
plt.tight_layout()


# 2) Importancia de características (bar)
plt.figure(figsize=(8,4))
idxs = np.argsort(importances)
plt.barh([FEATURE_COLS[i] for i in idxs], importances[idxs])
plt.title("Importancia de Características (Random Forest)")
plt.xlabel("Importancia")
plt.tight_layout()


# 3) Gráfico adicional: Conteo de Ataques Reales vs Ataques Detectados
real_attacks = int(y_test.sum())
predicted_attacks = int(np.sum(y_pred == 1))
plt.figure(figsize=(6,4))
plt.bar(['Ataques Reales', 'Ataques Detectados (pred)'], [real_attacks, predicted_attacks])
plt.title("Conteo: Ataques Reales vs Ataques Detectados")
plt.ylabel("Cantidad")
for i, v in enumerate([real_attacks, predicted_attacks]):
    plt.text(i, v + max(1, int(0.02 * len(y_test))), str(v), ha='center', fontsize=12)
plt.tight_layout()


# 4) Mapa de detecciones (timeline de test indices): TP, TN, FP, FN
# Codificamos:
# TP -> 1 (verde), TN -> 0 (gris), FP -> 2 (amarillo), FN -> 3 (rojo)
y_test_arr = np.array(y_test)
indices = np.arange(len(y_test_arr))
status = np.empty(len(indices), dtype=int)
# TP
status[(y_test_arr == 1) & (y_pred == 1)] = 1
# TN
status[(y_test_arr == 0) & (y_pred == 0)] = 0
# FP
status[(y_test_arr == 0) & (y_pred == 1)] = 2
# FN
status[(y_test_arr == 1) & (y_pred == 0)] = 3


color_map = {0: '#999999', 1: '#2ca02c', 2: '#ffcc00', 3: '#d62728'}
label_map = {0: 'TN (correcto)', 1: 'TP (detectado)', 2: 'FP (falso positivo)', 3: 'FN (no detectado)'}
colors = [color_map[s] for s in status]


plt.figure(figsize=(12,3))
plt.scatter(indices, np.zeros_like(indices), c=colors, s=10)
# Crear leyenda manual
for k in [1,0,2,3]:
    plt.scatter([], [], c=color_map[k], label=label_map[k], s=40)
plt.yticks([])
plt.ylim(-1, 1)
plt.xlim(0, len(indices))
plt.xlabel("Índice en conjunto de prueba (orden aleatorio)")
plt.title("Mapa de detecciones: TP / TN / FP / FN (cada punto = muestra del test)")
plt.legend(ncol=4, bbox_to_anchor=(0.5, -0.6), loc='upper center')
plt.tight_layout()


# Mostrar todas las figuras
plt.show()


# -------------------------
# Guardar archivos opcionalmente (ya guardamos modelo y scaler)
# -------------------------
print("\n[*] Proceso finalizado. Modelo y scaler guardados.")
print(f"[*] Ataques reales en test: {real_attacks}")
print(f"[*] Ataques detectados (pred): {predicted_attacks}")
