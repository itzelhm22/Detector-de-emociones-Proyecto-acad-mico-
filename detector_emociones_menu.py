# archivo: detector_emociones_menu.py
import cv2
import numpy as np
from keras.models import load_model
from keras.preprocessing.image import img_to_array
import os # Importamos os para verificar la ruta del archivo
import sys # ¡NUEVO! Necesario para PyInstaller

# --- Funciones para una mejor estética (sin cambios) ---

def dibujar_rectangulo_redondeado(img, pt1, pt2, color, thickness, radius=1, filled=False):
    x1, y1 = pt1
    x2, y2 = pt2
    cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
    cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
    cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
    cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness)
    cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)
    if filled:
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)

def poner_texto_con_fondo(img, texto, org, fontFace, fontScale, color_texto, color_fondo, grosor):
    (text_width, text_height), baseline = cv2.getTextSize(texto, fontFace, fontScale, grosor)
    x, y = org
    fondo_pt1 = (x, y - text_height - baseline)
    fondo_pt2 = (x + text_width, y)
    cv2.rectangle(img, fondo_pt1, fondo_pt2, color_fondo, -1)
    cv2.putText(img, texto, (x, y - baseline // 2), fontFace, fontScale, color_texto, grosor, cv2.LINE_AA)

# --- Función para manejar rutas en PyInstaller ---
def resource_path(relative_path):
    """
    Obtiene la ruta absoluta a un recurso, funciona tanto en desarrollo
    como para el ejecutable de PyInstaller.
    """
    try:
        # PyInstaller crea una ruta temporal y la almacena en _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        # En entorno de desarrollo (sin PyInstaller), la base es el directorio actual
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# --- Carga de modelos y configuración (se hace una sola vez) ---
print("Cargando modelos...")

# ¡MODIFICADO! Carga el modelo usando la función resource_path
MODELO_PATH = resource_path("modelo_emociones.hdf5")
modelo = load_model(MODELO_PATH, compile=False)

detector_rostros = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
emociones = ['Enojado', 'Disgusto', 'Miedo', 'Feliz', 'Triste', 'Sorpresa', 'Neutral'] # Corregido: "Neutral" en lugar de "Vaca" duplicado
colores = {
    'Enojado': (0, 0, 255), 'Disgusto': (0, 128, 0), 'Miedo': (139, 0, 255),
    'Feliz': (0, 255, 0), 'Triste': (255, 0, 0), 'Sorpresa': (255, 255, 0),
    'Neutral': (0, 0, 0) # Corregido: solo una entrada para 'Vaca', si se desea, añadir 'Vaca' con su color
}
# Si 'Vaca' es una emoción adicional, deberías ponerla así:
# emociones = ['Enojado', 'Disgusto', 'Miedo', 'Feliz', 'Triste', 'Sorpresa', 'Neutral', 'Vaca']
# colores = {
#     'Enojado': (0, 0, 255), 'Disgusto': (0, 128, 0), 'Miedo': (139, 0, 255),
#     'Feliz': (0, 255, 0), 'Triste': (255, 0, 0), 'Sorpresa': (255, 255, 0),
#     'Neutral': (255, 255, 255), 'Vaca': (0, 0, 0) # Asumiendo un color para 'Vaca'
# }


# --- LÓGICA DE PROCESAMIENTO PRINCIPAL ---

def procesar_frame(frame):
    """Detecta emociones en un solo frame o imagen y devuelve el frame con los dibujos."""
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rostros = detector_rostros.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=8, minSize=(50, 50))

    for (x, y, w, h) in rostros:
        rostro_gris = gris[y:y+h, x:x+w]
        rostro_gris = cv2.resize(rostro_gris, (64, 64), interpolation=cv2.INTER_AREA)
        rostro_gris = rostro_gris.astype("float32") / 255.0
        rostro_gris = np.expand_dims(rostro_gris, axis=-1)
        rostro_gris = np.expand_dims(rostro_gris, axis=0)

        pred = modelo.predict(rostro_gris, verbose=0)[0]
        # Asegúrate de que el índice esté dentro del rango de emociones
        label_index = np.argmax(pred)
        if label_index < len(emociones):
            label = emociones[label_index]
        else:
            label = "Desconocido" # En caso de que el índice predicho esté fuera de rango

        color_recuadro = colores.get(label, (0, 255, 0)) # Color por defecto si la etiqueta no está en colores
        dibujar_rectangulo_redondeado(frame, (x, y), (x+w, y+h), color_recuadro, 2, radius=15)
        poner_texto_con_fondo(
            img=frame, texto=f"{label}: {np.max(pred)*100:.1f}%", org=(x, y - 10),
            fontFace=cv2.FONT_HERSHEY_DUPLEX, fontScale=0.7, color_texto=(255, 255, 255),
            color_fondo=color_recuadro, grosor=1
        )
    return frame

# --- MODOS DE OPERACIÓN ---

def detectar_en_vivo():
    """Activa la cámara y detecta emociones en tiempo real."""
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Error: No se puede abrir la cámara.")
        return

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_procesado = procesar_frame(frame)

        cv2.imshow("Deteccion de emociones en vivo (presiona 'q' para salir)", frame_procesado)

        if cv2.waitKey(5) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()

def detectar_en_imagen():
    """Pide una ruta de imagen, la procesa y muestra el resultado."""
    ruta_imagen = input("Arrastra una imagen a la consola o escribe la ruta completa: ").strip().strip('"')

    if not os.path.exists(ruta_imagen):
        print("Error: La ruta de la imagen no existe.")
        return

    imagen = cv2.imread(ruta_imagen)
    if imagen is None:
        print("Error: No se pudo cargar la imagen. Verifica que sea un archivo válido.")
        return

    imagen_procesada = procesar_frame(imagen)

    cv2.imshow("Resultado de la deteccion (presiona cualquier tecla para salir)", imagen_procesada)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# --- MENÚ PRINCIPAL ---

if __name__ == "__main__":
    while True:
        print("\n--- DETECTOR DE EMOCIONES ---")
        print("Selecciona una opcion:")
        print("   1. Usar camara en vivo")
        print("   2. Analizar una imagen desde un archivo")
        print("   3. Salir")

        opcion = input("Escribe el numero de tu eleccion: ")

        if opcion == '1':
            detectar_en_vivo()
            break
        elif opcion == '2':
            detectar_en_imagen()
            break
        elif opcion == '3':
            print("Saliendo del programa.")
            break
        else:
            print("Opcion no valida. Por favor, intenta de nuevo.")