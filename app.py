import threading

import av
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from streamlit_webrtc import webrtc_streamer, WebRtcMode

from traduccion import TRADUCCION

st.set_page_config(page_title="UNAH-Campus Comayagua", page_icon="🔍", layout="centered")

NOMBRE = "Hjasher Medina"
NUMERO_CUENTA = "20231900178"

IMGSZ = 416   # resolución de análisis, más baja = más rápido en la nube
RTC_CONFIGURATION = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
MODELOS = {"Rápido (n)": "yolov8n-oiv7.pt", "Más preciso (s)": "yolov8s-oiv7.pt"}

GENERICOS = {
    "Animal", "Mammal", "Carnivore", "Invertebrate", "Insect", "Reptile", "Marine mammal",
    "Marine invertebrates", "Clothing", "Fashion accessory", "Furniture", "Vehicle", "Land vehicle",
    "Watercraft", "Aircraft", "Food", "Fruit", "Vegetable", "Baked goods", "Dairy Product", "Seafood",
    "Fast food", "Snack", "Drink", "Home appliance", "Kitchen appliance", "Kitchenware", "Tableware",
    "Kitchen utensil", "Musical instrument", "Sports equipment", "Medical equipment", "Office supplies",
    "Personal care", "Luggage and bags", "Weapon", "Tool", "Container", "Plumbing fixture",
    "Bathroom accessory", "Cosmetics", "Human body", "Auto part", "Cabinetry",
}

# Fuente con soporte para acentos y ñ
try:
    FUENTE = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
except Exception:
    try:
        FUENTE = ImageFont.load_default(size=18)
    except TypeError:
        FUENTE = ImageFont.load_default()


@st.cache_resource
def cargar_modelo(archivo):
    from ultralytics import YOLO
    return YOLO(archivo)


@st.cache_resource
def estado():
    # Ajustes compartidos con el hilo de la cámara en vivo
    return {"lock": threading.Lock(), "modelo": None, "conf": 0.35, "ocultar": True}


E = estado()


def color_clase(idx):
    rng = np.random.RandomState(idx + 10)
    return tuple(int(c) for c in rng.randint(40, 200, 3))   # un color fijo por cada clase


def detectar(img_bgr):
    """Devuelve una lista de (caja, nombre en español, confianza, id de clase)."""
    with E["lock"]:
        res = E["modelo"](img_bgr, conf=E["conf"], iou=0.6, agnostic_nms=True,
                          imgsz=IMGSZ, verbose=False)[0]
    nombres = res.names
    salida = []
    for caja, c, p in zip(res.boxes.xyxy.cpu().numpy(),
                          res.boxes.cls.cpu().numpy(),
                          res.boxes.conf.cpu().numpy()):
        idx = int(c)
        en = nombres[idx]
        if E["ocultar"] and en in GENERICOS:
            continue
        salida.append((caja, TRADUCCION.get(en, en), float(p), idx))
    return salida


def dibujar(img_bgr, detecciones):
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    dib = ImageDraw.Draw(pil)
    for caja, nombre, p, idx in detecciones:
        x1, y1, x2, y2 = map(int, caja)
        color = color_clase(idx)
        texto = f"{nombre} {p:.0%}"
        dib.rectangle([x1, y1, x2, y2], outline=color, width=3)
        izq, arr, der, aba = dib.textbbox((0, 0), texto, font=FUENTE)
        ancho, alto = der - izq, aba - arr
        ty = max(0, y1 - alto - 8)
        dib.rectangle([x1, ty, x1 + ancho + 10, ty + alto + 8], fill=color)
        dib.text((x1 + 5, ty + 4 - arr), texto, font=FUENTE, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def procesar(frame):
    """Se ejecuta con cada cuadro de la cámara en vivo."""
    img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)   # efecto espejo
    img = dibujar(img, detectar(img))
    return av.VideoFrame.from_ndarray(img, format="bgr24")


# ---------------- Barra lateral ----------------
st.sidebar.header("Ajustes")
nombre_modelo = st.sidebar.selectbox("Modelo", list(MODELOS))
conf = st.sidebar.slider("Confianza mínima", 0.10, 0.90, 0.35, 0.05)
ocultar = st.sidebar.checkbox("Ocultar categorías generales", value=True)

with st.spinner("Cargando el modelo, la primera vez tarda un poco..."):
    modelo = cargar_modelo(MODELOS[nombre_modelo])
E.update(modelo=modelo, conf=conf, ocultar=ocultar)

# ---------------- Interfaz ----------------
st.title("UNAH-Campus Comayagua")
st.markdown(f"**{NOMBRE}** · Número de cuenta {NUMERO_CUENTA}")
st.subheader("🔍 Detector de objetos con YOLOv8, 601 clases")
st.caption("Modelo preentrenado con Open Images V7, etiquetas traducidas al español.")

tab_vivo, tab_foto = st.tabs(["📹 Cámara en vivo", "📷 Foto o imagen"])

with tab_vivo:
    st.write("Presiona START y permite el acceso a la cámara. Muéstrale objetos como un celular, una botella o una mochila.")
    webrtc_streamer(
        key="objetos",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        video_frame_callback=procesar,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with tab_foto:
    foto = st.camera_input("Toma una foto")
    archivo = st.file_uploader("O sube una imagen", type=["jpg", "jpeg", "png"])
    fuente = foto if foto is not None else archivo
    if fuente is not None:
        img = cv2.imdecode(np.frombuffer(fuente.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if img.shape[1] > 960:   # reducir fotos muy grandes
            esc = 960 / img.shape[1]
            img = cv2.resize(img, None, fx=esc, fy=esc)
        dets = detectar(img)
        st.image(dibujar(img, dets), channels="BGR")
        if dets:
            resumen = {}
            for _, nombre, p, _ in dets:
                resumen.setdefault(nombre, []).append(p)
            st.table([{"Objeto": n, "Cantidad": len(v), "Confianza máxima": f"{max(v):.0%}"}
                      for n, v in sorted(resumen.items())])
        else:
            st.warning("No se detectó ningún objeto. Prueba bajando la confianza mínima en la barra lateral.")

st.caption("Limitaciones, en la nube el modelo corre solo con CPU, así que el video puede verse lento. El modelo Rápido detecta menos objetos que el Más preciso.")