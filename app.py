import os
import threading
from collections import Counter

import av
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from streamlit_webrtc import WebRtcMode, webrtc_streamer
from ultralytics import YOLO

from traduccion import TRADUCCION

# ---------------- Datos del encabezado ----------------
NOMBRE = "Hjasher Medina"
NUMERO_CUENTA = "20231900178"

# ---------------- Parámetros ----------------
MODELOS = {
    "Rápido (n)": "yolov8n-oiv7.pt",
    "Más preciso (s)": "yolov8s-oiv7.pt",
}
IMGSZ = 416   # tamaño de entrada, más chico = más rápido en CPU
IOU = 0.6

# Categorías "padre" demasiado generales (nombres originales en inglés)
GENERICOS = {
    "Clothing", "Footwear", "Animal", "Mammal", "Vehicle", "Land vehicle",
    "Furniture", "Food", "Fruit", "Vegetable", "Plant", "Tool", "Kitchenware",
    "Home appliance", "Office supplies", "Sports equipment", "Musical instrument",
    "Toy", "Fashion accessory", "Luggage and bags", "Tableware", "Drink",
    "Snack", "Seafood", "Personal care", "Office building", "Building",
}

RTC_CONFIGURATION = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}

st.set_page_config(page_title="UNAH-Campus Comayagua", page_icon="🎓", layout="wide")


# ---------------- TURN (Metered) ----------------
def obtener_ice_servers():
    usuario = os.environ.get("METERED_USER")
    clave = os.environ.get("METERED_PASS")
    if not usuario or not clave:
        return RTC_CONFIGURATION["iceServers"]
    return [
        {"urls": "stun:stun.relay.metered.ca:80"},
        {"urls": "turn:global.relay.metered.ca:80", "username": usuario, "credential": clave},
        {"urls": "turn:global.relay.metered.ca:80?transport=tcp", "username": usuario, "credential": clave},
        {"urls": "turn:global.relay.metered.ca:443", "username": usuario, "credential": clave},
        {"urls": "turns:global.relay.metered.ca:443?transport=tcp", "username": usuario, "credential": clave},
    ]


# ---------------- Modelo y estado compartido ----------------
@st.cache_resource(show_spinner="Cargando modelo, la primera vez tarda un poco...")
def cargar_modelo(archivo):
    return YOLO(archivo)


@st.cache_resource
def estado():
    # Diccionario compartido entre la interfaz y el hilo del video
    return {"lock": threading.Lock(), "modelo": None, "conf": 0.35, "ocultar": True}


E = estado()


# ---------------- Lógica ----------------
def detectar(img_bgr, modelo, conf, ocultar):
    res = modelo.predict(
        img_bgr, imgsz=IMGSZ, conf=conf, iou=IOU,
        agnostic_nms=True, verbose=False, device="cpu",
    )[0]
    dets = []
    if res.boxes is None or len(res.boxes) == 0:
        return dets
    cajas = res.boxes.xyxy.cpu().numpy().astype(int)
    confs = res.boxes.conf.cpu().numpy()
    clases = res.boxes.cls.cpu().numpy().astype(int)
    for caja, c, k in zip(cajas, confs, clases):
        nombre_en = res.names[int(k)]
        if ocultar and nombre_en in GENERICOS:
            continue
        dets.append((caja, float(c), int(k), TRADUCCION.get(nombre_en, nombre_en)))
    return dets


def cargar_fuente(tam):
    for ruta in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(ruta, tam)
        except OSError:
            continue
    return ImageFont.load_default()


def color_de(k):
    return tuple(int(v) for v in np.random.RandomState(k).randint(60, 230, 3))


def dibujar(img_bgr, dets):
    # Se dibuja con PIL para que salgan bien los acentos y la ñ
    img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    fuente = cargar_fuente(max(14, img.width // 45))
    grosor = max(2, img.width // 320)
    for (x1, y1, x2, y2), c, k, nombre in dets:
        color = color_de(k)
        d.rectangle([x1, y1, x2, y2], outline=color, width=grosor)
        texto = f"{nombre} {c * 100:.0f}%"
        l, t, r, b = d.textbbox((0, 0), texto, font=fuente)
        tw, th = r - l, b - t
        y0 = max(y1 - th - 8, 0)
        d.rectangle([x1, y0, x1 + tw + 8, y0 + th + 8], fill=color)
        d.text((x1 + 4, y0 + 2 - t), texto, font=fuente, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def procesar(frame):
    """Se llama por cada cuadro de la cámara en vivo."""
    img = frame.to_ndarray(format="bgr24")
    img = cv2.flip(img, 1)  # efecto espejo
    modelo = E["modelo"]
    if modelo is not None:
        with E["lock"]:
            dets = detectar(img, modelo, E["conf"], E["ocultar"])
        img = dibujar(img, dets)
    return av.VideoFrame.from_ndarray(img, format="bgr24")


def analizar_foto(imagen_pil, modelo, conf, ocultar):
    rgb = np.array(imagen_pil.convert("RGB"))
    if rgb.shape[1] > 1280:  # reducir fotos muy grandes
        escala = 1280 / rgb.shape[1]
        rgb = cv2.resize(rgb, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    with E["lock"]:
        dets = detectar(bgr, modelo, conf, ocultar)
    salida = dibujar(bgr, dets)
    return cv2.cvtColor(salida, cv2.COLOR_BGR2RGB), dets


# ---------------- Barra lateral ----------------
with st.sidebar:
    st.header("Ajustes")
    nombre_modelo = st.selectbox("Modelo", list(MODELOS.keys()))
    conf = st.slider("Confianza mínima", 0.10, 0.90, 0.35, 0.05)
    ocultar = st.checkbox("Ocultar categorías muy generales", value=True)
    st.caption("En CPU, el modelo rápido da más cuadros por segundo.")

modelo = cargar_modelo(MODELOS[nombre_modelo])
with E["lock"]:
    E["modelo"] = modelo
    E["conf"] = conf
    E["ocultar"] = ocultar

# ---------------- Interfaz ----------------
st.title("UNAH-Campus Comayagua")
st.markdown(f"**Estudiante:** {NOMBRE}  \n**Número de cuenta:** {NUMERO_CUENTA}")
st.subheader("Detección de objetos en tiempo real (601 clases, Open Images V7)")

tab_vivo, tab_foto = st.tabs(["📹 Cámara en vivo", "📷 Foto o imagen"])

with tab_vivo:
    st.write("Presiona START y permite el acceso a la cámara. Los ajustes de la barra lateral se aplican al instante.")
    webrtc_streamer(
        key="objetos",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=procesar,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
        rtc_configuration={"iceServers": obtener_ice_servers()},
    )

with tab_foto:
    st.write("Toma una foto con la cámara o sube una imagen.")
    foto = st.camera_input("Tomar foto")
    archivo = st.file_uploader("O sube una imagen", type=["jpg", "jpeg", "png"])
    fuente_img = foto or archivo
    if fuente_img is not None:
        resultado, dets = analizar_foto(Image.open(fuente_img), modelo, conf, ocultar)
        st.image(resultado, use_container_width=True)
        if not dets:
            st.warning("No se detectó ningún objeto. Prueba bajando la confianza mínima.")
        else:
            conteo = Counter(d[3] for d in dets)
            st.table(
                [{"Objeto": n, "Cantidad": c} for n, c in conteo.most_common()]
            )

st.caption(
    "Modelo YOLOv8 preentrenado en Open Images V7. En la nube corre solo con CPU, "
    "así que es más lento y detecta menos que con GPU."
)
