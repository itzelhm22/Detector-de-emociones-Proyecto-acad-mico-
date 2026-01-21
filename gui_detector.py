import tkinter as tk
from tkinter import filedialog, messagebox
import cv2 # Todavía necesario para cv2.imshow que abrirá una nueva ventana para las imágenes procesadas

# Importamos la lógica principal de tu archivo existente
# Asegúrate de que 'detector_emociones_menu.py' esté en el mismo directorio
from detector_emociones_menu import detectar_en_vivo, procesar_frame, detector_rostros, modelo, emociones, colores
import os # Importamos os para verificar la ruta del archivo en el contexto de la GUI

# --- Funciones para la GUI ---

def run_live_detection_gui():
    """Inicia la detección de emociones en tiempo real usando la cámara."""
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        messagebox.showerror("Error de Cámara", "No se pudo abrir la cámara. Asegúrate de que esté conectada y no esté en uso.")
        return

    # Crea una ventana de OpenCV para mostrar el video.
    # Tkinter puede mostrar imágenes, pero para streaming de video, cv2.imshow es más directo aquí.
    cv2.namedWindow("Deteccion de emociones en vivo (presiona 'q' para salir)")

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_procesado = procesar_frame(frame) # Usa tu lógica de procesamiento existente

        cv2.imshow("Deteccion de emociones en vivo (presiona 'q' para salir)", frame_procesado)

        if cv2.waitKey(5) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()

def run_image_detection_gui():
    """Abre un diálogo para seleccionar una imagen, la procesa y la muestra."""
    file_path = filedialog.askopenfilename(
        title="Selecciona una imagen",
        filetypes=(("Archivos de imagen", "*.png;*.jpg;*.jpeg;*.bmp;*.gif"), ("Todos los archivos", "*.*"))
    )

    if not file_path: # El usuario canceló el diálogo
        return

    if not os.path.exists(file_path):
        messagebox.showerror("Error de Archivo", "La ruta de la imagen no existe.")
        return

    imagen = cv2.imread(file_path)
    if imagen is None:
        messagebox.showerror("Error de Carga", "No se pudo cargar la imagen. Verifica que sea un archivo de imagen válido.")
        return

    imagen_procesada = procesar_frame(imagen) # Usa tu lógica de procesamiento existente

    # Muestra la imagen procesada en una nueva ventana de OpenCV
    cv2.imshow("Resultado de la deteccion (presiona cualquier tecla para salir)", imagen_procesada)
    cv2.waitKey(0) # Espera a que el usuario presione una tecla para cerrar la ventana de la imagen
    cv2.destroyAllWindows()

def exit_application():
    """Sale de la aplicación Tkinter."""
    if messagebox.askyesno("Salir", "¿Estás seguro que quieres salir del programa?"):
        root.destroy() # Cierra la ventana principal de Tkinter

# --- Configuración de la Ventana Principal de Tkinter ---

if __name__ == "__main__":
    root = tk.Tk()
    root.title("Detector de Emociones - GUI")
    root.geometry("400x250") # Establece un tamaño predeterminado para la ventana
    root.resizable(False, False) # Hace que la ventana no se pueda redimensionar

    # Estilos básicos para Tkinter
    root.configure(bg="#2c3e50") # Color de fondo oscuro para la ventana
    font_style = ("Helvetica Neue", 12, "bold") # Fuente para los botones

    # Etiqueta de Bienvenida
    lbl_title = tk.Label(root, text="¡Bienvenido al Detector de Emociones!",
                         font=("Helvetica Neue", 16, "bold"), fg="#ecf0f1", bg="#2c3e50")
    lbl_title.pack(pady=20) # 'pady' agrega espacio vertical

    # Botón para la Cámara en Vivo
    btn_live = tk.Button(root, text="Usar Cámara en Vivo", command=run_live_detection_gui,
                         font=font_style, bg="#27ae60", fg="white", # Colores de botón
                         activebackground="#2ecc71", activeforeground="white", # Colores al hacer clic
                         relief=tk.RAISED, bd=3) # Efecto 3D y borde
    btn_live.pack(pady=5, ipadx=20, ipady=5) # 'ipadx/y' agrega espacio dentro del botón

    # Botón para Analizar Imagen
    btn_image = tk.Button(root, text="Analizar Imagen desde Archivo", command=run_image_detection_gui,
                          font=font_style, bg="#3498db", fg="white",
                          activebackground="#2980b9", activeforeground="white",
                          relief=tk.RAISED, bd=3)
    btn_image.pack(pady=5, ipadx=10, ipady=5)

    # Botón para Salir
    btn_exit = tk.Button(root, text="Salir", command=exit_application,
                         font=font_style, bg="#e74c3c", fg="white",
                         activebackground="#c0392b", activeforeground="white",
                         relief=tk.RAISED, bd=3)
    btn_exit.pack(pady=5, ipadx=40, ipady=5)

    root.mainloop() # Inicia el bucle principal de la interfaz gráfica