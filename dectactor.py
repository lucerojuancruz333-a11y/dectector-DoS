import pandas as pd
import joblib
import time
from scapy.all import sniff
from threading import Thread
import sys
import numpy as np




# =================================================================
#                         CONFIGURACIÓN Y RECURSOS
# =================================================================
MODELO_PATH = 'modelo_dos.pkl'
SCALER_PATH = 'scaler_dos.pkl'
INTERVALO_SEGUNDOS = 5  # Ventana de tiempo para calcular características
INTERFAZ_DE_RED = None # None: detecta automáticamente. Ej: 'eth0', 'Wi-Fi'




# Buffer global para los paquetes capturados
paquetes_del_intervalo = []
tiempos_paquetes = []




# =================================================================
#                         LÓGICA DE DETECCIÓN ML
# =================================================================




def cargar_recursos():
    """Carga el modelo y el scaler previamente entrenados."""
    try:
        modelo_cargado = joblib.load(MODELO_PATH)
        scaler_cargado = joblib.load(SCALER_PATH)
        print(f"[*] Modelo ({MODELO_PATH}) y Scaler ({SCALER_PATH}) cargados con éxito.")
        return modelo_cargado, scaler_cargado
    except FileNotFoundError as e:
        print(f"\n[!!!] ERROR: No se encontró el archivo {e.filename}. Ejecuta 2_entrenar_modelo.py.")
        sys.exit(1)




def extraer_caracteristicas(paquetes, tiempos, intervalo_duracion):
    """
    Calcula las 4 características ('duracion', 'bytes_enviados', 'bytes_recibidos', 'paquetes')
    para el modelo ML a partir de la ventana de captura.
    """
    if not paquetes:
        return pd.DataFrame([{
            'duracion': intervalo_duracion, 'bytes_enviados': 0,
            'bytes_recibidos': 0, 'paquetes': 0
        }])




    num_paquetes = len(paquetes)
    bytes_enviados = sum(len(p) for p in paquetes)
    bytes_recibidos = 0 # Simplificado por el dataset sintético
   
    # Duración real del evento de captura
    duracion_flujo = max(tiempos) - min(tiempos) if num_paquetes > 1 else intervalo_duracion
   
    # ¡El orden y los nombres de las columnas deben COINCIDIR con el entrenamiento!
    features = pd.DataFrame([{
        'duracion': duracion_flujo,
        'bytes_enviados': bytes_enviados,
        'bytes_recibidos': bytes_recibidos,
        'paquetes': num_paquetes
    }])
    return features




def generar_alerta(prediccion, features_df):
    """Muestra la alerta si se detecta un ataque."""
    num_paquetes = features_df['paquetes'].iloc[0]
    duracion_flujo = features_df['duracion'].iloc[0]
   
    # Evitar división por cero si no hay tráfico
    tasa_paquetes = num_paquetes / duracion_flujo if duracion_flujo > 0 else 0
   
    if prediccion == 1:
        print("\n" + "="*70)
        print("!!! 🚨 ALERTA ML: ATAQUE DE DENEGACIÓN DE SERVICIO (DoS) DETECTADO 🚨 !!!")
        print(f"Hora de Detección: {time.strftime('%H:%M:%S')}")
        print(f"Métricas Anormales: Paquetes={num_paquetes} | Tasa de Paquetes={tasa_paquetes:.2f} pps")
        print("El clasificador de Machine Learning predice tráfico MALICIOSO (1).")
        print("="*70 + "\n")
    else:
        print(f"[{time.strftime('%H:%M:%S')}] [OK] Tráfico Normal (0). Tasa: {tasa_paquetes:.2f} pps")




# =================================================================
#                         HILOS DE CAPTURA Y ANÁLISIS
# =================================================================




def procesar_paquete(paquete):
    """Callback de Scapy: Almacena el paquete capturado y su tiempo."""
    global paquetes_del_intervalo, tiempos_paquetes
    paquetes_del_intervalo.append(paquete)
    tiempos_paquetes.append(time.time())




def sniffer_inicio():
    """Función que inicia la captura de paquetes en un hilo."""
    try:
        sniff(iface=INTERFAZ_DE_RED, prn=procesar_paquete, store=0)
    except Exception as e:
        print(f"[!] Error al iniciar el Sniffer (¿Permisos de root/admin?): {e}")




def detector_loop(modelo, scaler):
    """Bucle principal de detección: Análisis y Predicción."""
    global paquetes_del_intervalo, tiempos_paquetes
   
    while True:
        tiempo_inicio = time.time()
        time.sleep(INTERVALO_SEGUNDOS) # Esperar la ventana de tiempo
        tiempo_fin = time.time()
        intervalo_real = tiempo_fin - tiempo_inicio
       
        # 1. TOMA DE DATOS Y RESET
        paquetes_a_analizar = paquetes_del_intervalo
        tiempos_a_analizar = tiempos_paquetes
        paquetes_del_intervalo = []
        tiempos_paquetes = []
       
        # 2. EXTRACCIÓN Y PREPROCESAMIENTO
        features_df = extraer_caracteristicas(paquetes_a_analizar, tiempos_a_analizar, intervalo_real)
       
        # Escalar las características usando el scaler entrenado
        features_scaled = scaler.transform(features_df)
       
        # 3. PREDICCIÓN CON EL MODELO ML
        prediccion = modelo.predict(features_scaled)[0]
       
        # 4. GENERACIÓN DE ALERTA
        generar_alerta(prediccion, features_df)




# =================================================================
#                         INICIO DEL PROGRAMA
# =================================================================




if __name__ == "__main__":
    modelo_cargado, scaler_cargado = cargar_recursos()
   
    # Inicia el Sniffer en un hilo de fondo
    sniffer_thread = Thread(target=sniffer_inicio, daemon=True)
    sniffer_thread.start()
   
    print("-" * 70)
    print(f"[*] Detector ML de DoS Activo. Analizando en ventanas de {INTERVALO_SEGUNDOS} segundos.")
    print("   (Requiere permisos de root/admin)")
    print("-" * 70)
   
    try:
        detector_loop(modelo_cargado, scaler_cargado)
    except KeyboardInterrupt:
        print("\n[*] Detector de DoS detenido por el usuario.")
        sys.exit(0)
