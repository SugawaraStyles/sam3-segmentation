import cv2
import torch
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image
import matplotlib.pyplot as plt

# --- Importaciones de tu configuración de SAM 3 ---
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# ==========================================
# CONFIGURACIÓN DEL MODELO
# ==========================================
device = "cuda" if torch.cuda.is_available() else "cpu"
compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

print("Cargando SAM3 en la interfaz...")
model = build_sam3_image_model(device=device)
model = model.to(device)
processor = Sam3Processor(model)
print("¡Listo! Esperando tus archivos...")


# ==========================================
# FUNCIONES DE PROCESAMIENTO
# ==========================================

def procesar_foto(ruta, prompt):
    image = Image.open(ruta).convert("RGB")
    image_np = np.array(image)
    h, w, _ = image_np.shape

    with torch.autocast(device_type="cuda", dtype=compute_dtype):
        state = processor.set_image(image)
        output = processor.set_text_prompt(state=state, prompt=prompt)

    if output["masks"].shape[0] > 0:
        mask = output["masks"][0].cpu().numpy().squeeze()

        # Ajustamos el tamaño del gráfico a la proporción real de la imagen
        dpi = 100
        plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
        plt.imshow(image_np)
        plt.imshow(mask, alpha=0.5, cmap='jet')
        plt.title(f"Segmentación: {prompt}")
        plt.axis("off")
        plt.tight_layout()  # Elimina márgenes blancos extra
        plt.show()
    else:
        messagebox.showwarning("Aviso", "No se detectó el objeto en la foto.")


def procesar_video(ruta, prompt):
    cap = cv2.VideoCapture(ruta)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Mantiene resolución original
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('resultado_interfaz.mp4', fourcc, fps, (width, height))
    cv2.namedWindow('SAM 3 Preview', cv2.WINDOW_NORMAL)

    print(f"Procesando video para: {prompt}...")

    with torch.autocast(device_type="cuda", dtype=compute_dtype):
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)

            state = processor.set_image(pil_img)
            output = processor.set_text_prompt(state=state, prompt=prompt)

            masks = output["masks"]
            result_frame = frame.copy()

            if masks.shape[0] > 0:
                mask = masks[0].cpu().numpy().squeeze()
                overlay = frame.copy()
                overlay[mask > 0] = [0, 255, 0]
                result_frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

            # REDIMENSIONADO PARA VISUALIZACIÓN

            max_display_width = 1280
            if width > max_display_width:
                scale = max_display_width / width
                new_w = int(width * scale)
                new_h = int(height * scale)
                preview_frame = cv2.resize(result_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                preview_frame = result_frame

            out.write(result_frame)  # Guardamos el original
            cv2.imshow('SAM 3 Preview', preview_frame)  # Mostramos la versión que cabe

            if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    messagebox.showinfo("Éxito", "Video guardado correctamente.")


# ==========================================
# INTERFAZ GRÁFICA
# ==========================================

def seleccionar_y_correr(tipo):
    # Pedir qué segmentar
    prompt = simpledialog.askstring("Input", "¿Qué objeto quieres segmentar?")
    if not prompt: return

    # Seleccionar archivo
    if tipo == "foto":
        ruta = filedialog.askopenfilename(title="Selecciona una imagen",
                                          filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.webp")])
        if ruta: procesar_foto(ruta, prompt)
    else:
        ruta = filedialog.askopenfilename(title="Selecciona un video",
                                          filetypes=[("Videos", "*.mp4 *.avi *.mov")])
        if ruta: procesar_video(ruta, prompt)


# Crear ventana principal
root = tk.Tk()
root.title("SAM 3: Segmentación Inteligente")
root.geometry("400x250")

label = tk.Label(root, text="Panel de Control SAM 3", font=("Arial", 14, "bold"))
label.pack(pady=20)

btn_foto = tk.Button(root, text="Segmentar Foto", width=25, height=2,
                     command=lambda: seleccionar_y_correr("foto"), bg="#4CAF50", fg="white")
btn_foto.pack(pady=10)

btn_video = tk.Button(root, text="Segmentar Video", width=25, height=2,
                      command=lambda: seleccionar_y_correr("video"), bg="#2196F3", fg="white")
btn_video.pack(pady=10)

root.mainloop()