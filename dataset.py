#inportaciones de librerias
import pandas as pd
import numpy as np
import os




# =================================================================
#                         CONFIGURACIÓN Y GENERACIÓN
# =================================================================
np.random.seed(42) # Semilla para reproducibilidad
N = 10000 # Número de registros
DATASET_PATH = 'dataset_dos.csv'#deinimos donde guardar el erchivo
PROB_ATAQUE = 0.35 # 35% de los registros serán ataques




print(f"[*] Generando {N} registros de datos sintéticos...")




# --- GENERAR CARACTERÍSTICAS BASE (Tráfico Normal) ---
duracion = np.random.exponential(scale=1.5, size=N)
bytes_enviados = np.random.normal(loc=300, scale=200, size=N).clip(min=1)
bytes_recibidos = np.random.normal(loc=300, scale=100, size=N).clip(min=1)
paquetes = np.random.poisson(lam=20, size=N)




# --- ETIQUETADO ---
# 0 = Normal, 1 = Ataque DoS
etiqueta = np.random.choice([0, 1], size=N, p=[1 - PROB_ATAQUE, PROB_ATAQUE])




# --- AJUSTAR CARACTERÍSTICAS PARA ATAQUES (etiqueta == 1) ---
es_ataque = (etiqueta == 1)
n_ataques = es_ataque.sum()




# En un DoS, el tráfico es masivo y rápido.
bytes_enviados[es_ataque] = np.random.uniform(5000, 25000, size=n_ataques)
bytes_recibidos[es_ataque] = np.random.uniform(100, 500, size=n_ataques)
paquetes[es_ataque] = np.random.randint(100, 500, size=n_ataques)
duracion[es_ataque] = np.random.uniform(0.01, 1.0, size=n_ataques) # Ráfagas cortas




# --- CREAR Y EXPORTAR DATAFRAME ---
df = pd.DataFrame({
    'duracion': duracion,
    'bytes_enviados': bytes_enviados,
    'bytes_recibidos': bytes_recibidos,
    'paquetes': paquetes,
    'es_ataque_dos': etiqueta
})




df.to_csv(DATASET_PATH, index=False)
print(f"\n[!!!] Dataset '{DATASET_PATH}' (registros: {N}) exportado con éxito.")
print(f"Distribución: {df['es_ataque_dos'].value_counts()}")
