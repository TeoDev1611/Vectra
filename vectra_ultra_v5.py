"""
VECTRA ALGEBRAIC - Control de mouse mediante Álgebra Lineal
Demostración de Transformaciones Lineales, Normas y Vectores en R^3

Instalación:
    pip install pynput opencv-python mediapipe numpy screeninfo
"""

import cv2
import numpy as np
import time
import mediapipe as mp
from pynput.mouse import Button, Controller

# ========== CONFIGURACIÓN MATEMÁTICA ==========
CAMERA_INDEX = 0
# Factor de suavizado (Combinación convexa: P = α·P_new + (1-α)·P_old)
SMOOTHING = 0.7  # α (0.1 a 1.0)
PROCESS_SCALE = 0.5
CLICK_COOLDOWN_FRAMES = 10
# Umbral de norma para detectar mano cerrada (Distancia relativa)
CLOSED_HAND_THRESHOLD = 0.15 

# Configuración MediaPipe
DETECTION_CONFIDENCE = 0.7
TRACKING_CONFIDENCE = 0.6

# ========== INICIALIZACIÓN ==========
mouse = Controller()
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Detectar resolución de pantalla (Espacio vectorial de salida)
try:
    from screeninfo import get_monitors
    monitor = get_monitors()[0]
    SCREEN_W, SCREEN_H = monitor.width, monitor.height
except:
    SCREEN_W, SCREEN_H = 1920, 1080

print(f"🖥️  Espacio de Pantalla: {SCREEN_W}x{SCREEN_H}")

# Inicializar MediaPipe
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=DETECTION_CONFIDENCE,
    min_tracking_confidence=TRACKING_CONFIDENCE,
    model_complexity=1
)

# Configurar cámara
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print(f"❌ Error: Cámara {CAMERA_INDEX} no disponible")
    exit()

# Variables de estado (Vectores de posición)
prev_p = np.array([0.0, 0.0]) # P_(t-1)
click_cooldown = 0
click_count = 0
fps_time = time.time()
fps_counter = 0
fps_display = 0

def get_landmark_vector(landmark):
    """Convierte un landmark de MediaPipe en un vector de numpy en R^3"""
    return np.array([landmark.x, landmark.y, landmark.z])

def is_gesture_click(landmarks):
    """
    Detecta 'Click' usando la Norma Euclidiana ||v||.
    Calcula la distancia media de las puntas de los dedos al centro de la palma.
    """
    # Landmark 0 es la muñeca, 9 es el centro de la palma
    wrist = get_landmark_vector(landmarks[0])
    palm_center = get_landmark_vector(landmarks[9])
    
    # Referencia de escala de la mano (norma entre muñeca y centro de palma)
    hand_scale = np.linalg.norm(palm_center - wrist)
    
    # Puntas de los dedos (Índice, Medio, Anular, Meñique)
    finger_tips = [8, 12, 16, 20]
    distances = []
    
    for tip_idx in finger_tips:
        tip_vec = get_landmark_vector(landmarks[tip_idx])
        # Distancia euclidiana (Norma L2)
        dist = np.linalg.norm(tip_vec - palm_center)
        distances.append(dist)
    
    # Si el promedio de distancias normalizadas es bajo, la mano está cerrada
    avg_dist = sum(distances) / len(distances)
    return (avg_dist / hand_scale) < 0.8 # Umbral empírico basado en ratios

def linear_mapping(v, source_min, source_max, target_min, target_max):
    """
    Transformación lineal (Mapeo por interpolación): R -> R
    f(x) = y_min + (x - x_min) * (y_max - y_min) / (x_max - x_min)
    """
    return np.interp(v, [source_min, source_max], [target_min, target_max])

def draw_ui(img, status, color, clicks, fps, hand_type):
    """Interfaz con énfasis en Álgebra"""
    h, w = img.shape[:2]
    cv2.rectangle(img, (5, 5), (350, 110), (20, 20, 20), -1)
    cv2.rectangle(img, (5, 5), (350, 110), (100, 100, 100), 1)
    
    cv2.putText(img, "VECTRA ALGEBRAIC", (15, 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    cv2.putText(img, f"Estado: {status}", (15, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    cv2.putText(img, f"Eventos Click: {clicks}", (15, 75), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    cv2.putText(img, f"Math: LERP + Norma L2 | FPS: {fps}", (15, 95), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)

print("\n🚀 VECTRA ALGEBRAIC - Iniciado")
print("   Operando con vectores en R^3 y Transformaciones Lineales\n")

# ========== LOOP PRINCIPAL ==========
while True:
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1) # Reflexión sobre el eje Y
    h, w = frame.shape[:2]
    
    # Procesamiento con escalado (Reducción de dimensionalidad computacional)
    small_frame = cv2.resize(frame, (0,0), fx=PROCESS_SCALE, fy=PROCESS_SCALE)
    rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    
    status = "Esperando Vector de Entrada..."
    status_color = (100, 100, 100)
    
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # 1. Obtener Vector de Posición (Índice)
        index_tip = hand_landmarks.landmark[8]
        # Proyección al plano de la cámara (W, H)
        v_cam = np.array([index_tip.x * w, index_tip.y * h])
        
        # 2. Transformación Lineal al Espacio de Pantalla
        margin = 0.15 # Margen del 15% para evitar bordes muertos
        target_x = linear_mapping(v_cam[0], w*margin, w*(1-margin), 0, SCREEN_W)
        target_y = linear_mapping(v_cam[1], h*margin, h*(1-margin), 0, SCREEN_H)
        curr_p = np.array([target_x, target_y])
        
        # 3. Suavizado vía Combinación Convexa (Filtro Paso Bajo)
        # P_smooth = α·P_curr + (1-α)·P_prev
        smooth_p = SMOOTHING * curr_p + (1 - SMOOTHING) * prev_p
        
        # Aplicar posición al hardware
        try:
            mouse.position = (int(smooth_p[0]), int(smooth_p[1]))
        except: pass
        
        prev_p = smooth_p
        
        # 4. Detección de Gesto mediante Normas
        hand_closed = is_gesture_click(hand_landmarks.landmark)
        
        if hand_closed:
            if click_cooldown == 0:
                mouse.click(Button.left, 1)
                click_count += 1
                click_cooldown = CLICK_COOLDOWN_FRAMES
                status = "¡CLICK! (Norma L2 baja)"
                status_color = (0, 255, 0)
            else:
                status = "Click detectado (Cooldown)"
                status_color = (0, 200, 100)
        else:
            status = "Navegando (Vector en movimiento)"
            status_color = (255, 255, 255)
        
        # Visualización de la estructura (Grafo de la mano)
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        cv2.circle(frame, (int(v_cam[0]), int(v_cam[1])), 10, (0, 255, 0), 2)
    
    # Gestión de Cooldown y FPS
    if click_cooldown > 0: click_cooldown -= 1
    fps_counter += 1
    if time.time() - fps_time >= 1.0:
        fps_display = fps_counter
        fps_counter = 0
        fps_time = time.time()
    
    draw_ui(frame, status, status_color, click_count, fps_display, "R^3")
    cv2.imshow("VECTRA ALGEBRAIC", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
