import cv2
import mediapipe as mp
import math

# --- CONFIGURACIÓN ---
# Este factor es una estimación. 1 px suele ser aprox 0.026 cm 
# a una distancia de medio metro. Podés ajustarlo si ves que mide mal.
PIXELS_TO_CM = 0.026 

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1, 
    min_detection_confidence=0.7,
    model_complexity=1
)
mp_drawing = mp.solutions.drawing_utils

# Definimos los pares de puntas de dedos (Landmarks)
# 4: Pulgar, 8: Índice, 12: Medio, 16: Anular, 20: Meñique
finger_pairs = [(4, 8), (8, 12), (12, 16), (16, 20)]
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Dibujar todas las líneas de la mano (malla completa)
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Calcular distancias entre cada par de dedos
            for i, (p1, p2) in enumerate(finger_pairs):
                # Coordenadas del primer dedo
                x1, y1 = int(hand_landmarks.landmark[p1].x * w), int(hand_landmarks.landmark[p1].y * h)
                # Coordenadas del segundo dedo
                x2, y2 = int(hand_landmarks.landmark[p2].x * w), int(hand_landmarks.landmark[p2].y * h)

                # Distancia en píxeles
                dist_px = math.hypot(x2 - x1, y2 - y1)
                # Conversión a CM
                dist_cm = dist_px * PIXELS_TO_CM

                # Dibujar línea entre puntas y el texto
                cv2.line(frame, (x1, y1), (x2, y2), colors[i], 2)
                cv2.putText(frame, f"{dist_cm:.1f} cm", (int((x1+x2)/2), int((y1+y2)/2) - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    cv2.imshow("IA Mendoza - Metrica en CM", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()