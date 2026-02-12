"""
VECTRA - Versión con PYNPUT
Usa esta versión si PyAutoGUI no funciona en tu sistema Linux

Instalación:
    pip install pynput opencv-python mediapipe numpy
"""

import cv2
import numpy as np
import time
import mediapipe as mp
from pynput.mouse import Button, Controller

# Control del mouse con pynput
mouse = Controller()

# Importaciones MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# ========== CONFIGURACIÓN ==========
CAMERA_INDEX = 0
SMOOTHING = 5  # Reducido para mayor respuesta
SHOW_FPS = True
DETECTION_CONFIDENCE = 0.7
TRACKING_CONFIDENCE = 0.7

# Intentar resolución HD si es posible
PROCESS_WIDTH = 1280
PROCESS_HEIGHT = 720

try:
    from screeninfo import get_monitors
    monitor = get_monitors()[0]
    wScr, hScr = monitor.width, monitor.height
except Exception:
    wScr, hScr = 1920, 1080

# Variables de estado
pTime = 0
plocX, plocY = 0, 0
clocX, clocY = 0, 0
prev_y_scroll = 0
click_cooldown = 0
COOLDOWN_FRAMES = 10  # Más rápido

# Inicializar MediaPipe con ajustes de rendimiento
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=DETECTION_CONFIDENCE,
    min_tracking_confidence=TRACKING_CONFIDENCE,
    model_complexity=0  # Obligatorio para rendimiento en tiempo real
)

# Inicializar cámara y VERIFICAR resolución
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, PROCESS_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PROCESS_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, 60) # Intentar 60 FPS

# Leer resolución REAL
actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps = cap.get(cv2.CAP_PROP_FPS)

if not cap.isOpened():
    print(f"❌ Error: No se pudo abrir la cámara {CAMERA_INDEX}")
    exit()

print(f"\n🚀 Vectra Optimizado")
print(f"📸 Cámara: {actual_w}x{actual_h} @ {actual_fps} FPS")
print(f"🖥️ Pantalla: {wScr}x{hScr}")
print(f"⚡ Suavizado: {SMOOTHING} | Confianza: {DETECTION_CONFIDENCE}")

click_count = 0

def draw_info_panel(img, status, color, clicks, fps):
    # Panel lateral decorativo
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (220, 160), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    
    # Textos
    cv2.putText(img, "VECTRA ENGINE", (15, 25), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
    cv2.line(img, (15, 35), (150, 35), (100, 100, 100), 1)
    
    cv2.putText(img, status, (15, 65), cv2.FONT_HERSHEY_DUPLEX, 0.6, color, 1)
    cv2.putText(img, f"Clicks: {clicks}", (15, 95), cv2.FONT_HERSHEY_DUPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(img, f"FPS: {int(fps)}", (15, 125), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 255, 0), 1)

while True:
    success, img = cap.read()
    if not success: break
    
    h, w, _ = img.shape
    img = cv2.flip(img, 1)
    
    # Optimización: Solo procesar manos si es necesario
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    imgRGB.flags.writeable = False # Mejora rendimiento
    results = hands.process(imgRGB)
    imgRGB.flags.writeable = True
    
    # Zona de interacción (Margen)
    margin = int(w * 0.15)
    cv2.rectangle(img, (margin, margin), (w - margin, h - margin), (60, 60, 60), 1)
    
    status_text = "● BUSCANDO MANO"
    status_color = (0, 0, 255)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Dibujar esqueleto sutil
            mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                     mp_drawing.DrawingSpec(color=(80, 80, 80), thickness=1, circle_radius=1),
                                     mp_drawing.DrawingSpec(color=(120, 120, 120), thickness=1))
            
            # Punto de control (Nudillo índice)
            lm_cursor = hand_landmarks.landmark[5]
            x_cursor = int(lm_cursor.x * w)
            y_cursor = int(lm_cursor.y * h)
            
            # Proyección a pantalla
            x_screen = np.interp(x_cursor, (margin, w - margin), (0, wScr))
            y_screen = np.interp(y_cursor, (margin, h - margin), (0, hScr))
            
            # Suavizado dinámico
            clocX = plocX + (x_screen - plocX) / SMOOTHING
            clocY = plocY + (y_screen - plocY) / SMOOTHING
            
            try:
                mouse.position = (int(clocX), int(clocY))
            except: pass
            
            plocX, plocY = clocX, clocY
            
            # Detección de dedos
            fingers_up = []
            for tip, pip in zip([8, 12, 16, 20], [6, 10, 14, 18]):
                fingers_up.append(hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y)
            
            hand_closed = not any(fingers_up)
            is_scrolling = fingers_up[0] and fingers_up[1] and not fingers_up[2] and not fingers_up[3]
            
            # Visualización puntero
            pointer_color = (255, 0, 255)
            if hand_closed: pointer_color = (0, 255, 0)
            if is_scrolling: pointer_color = (0, 255, 255)
            
            cv2.circle(img, (x_cursor, y_cursor), 10, pointer_color, -1)
            cv2.circle(img, (x_cursor, y_cursor), 15, pointer_color, 2)
            
            # Lógica de Acciones
            if is_scrolling:
                curr_y = hand_landmarks.landmark[8].y
                if prev_y_scroll != 0:
                    diff = prev_y_scroll - curr_y
                    if abs(diff) > 0.003:
                        mouse.scroll(0, int(diff * 50))
                prev_y_scroll = curr_y
                status_text = "↕ SCROLLING"
                status_color = (0, 255, 255)
            elif hand_closed:
                prev_y_scroll = 0
                if click_cooldown == 0:
                    mouse.click(Button.left, 1)
                    click_count += 1
                    click_cooldown = COOLDOWN_FRAMES
                    status_text = "★ CLICK!"
                    status_color = (0, 255, 0)
                else:
                    status_text = "● MANTENIENDO"
                    status_color = (0, 200, 0)
            else:
                prev_y_scroll = 0
                status_text = "● NAVEGANDO"
                status_color = (255, 255, 255)
            
            if click_cooldown > 0: click_cooldown -= 1

    # Calcular FPS real
    cTime = time.time()
    fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
    pTime = cTime
    
    # Dibujar UI
    draw_info_panel(img, status_text, status_color, click_count, fps)
    
    # Guía de gestos rápida en la parte inferior
    cv2.putText(img, "PUÑO: Click | PAZ: Scroll | Q: Salir", (margin, h - 20), 
               cv2.FONT_HERSHEY_DUPLEX, 0.5, (180, 180, 180), 1)
    
    cv2.imshow("VECTRA Pro - Engine V2", img)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
hands.close()
