import io
import numpy as np
import streamlit as st
from PIL import Image, ImageFilter, ImageOps

# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

st.set_page_config(
    page_title="Laboratorio de Filtros | Álgebra Lineal",
    page_icon="🧮",
    layout="wide"
)

FILTROS_DISPONIBLES = [
    "Escala de grises",
    "Brillo",
    "Sepia",
    "Blur",
    "Sobel",
    "Rotación",
    "Markov",
    "Espejo horizontal",
    "Zoom bilineal",
]

CONCEPTOS = {
    "Escala de grises": {
        "concepto": "Producto punto",
        "detalle": "Cada píxel RGB se multiplica por el vector w = [0.299, 0.587, 0.114]."
    },
    "Brillo": {
        "concepto": "Multiplicación por escalar",
        "detalle": "Todos los valores de la matriz se multiplican por un mismo valor k."
    },
    "Sepia": {
        "concepto": "Transformación lineal",
        "detalle": "Cada vector RGB se transforma mediante una matriz 3×3."
    },
    "Blur": {
        "concepto": "Convolución",
        "detalle": "Cada píxel se reemplaza usando información de los píxeles vecinos."
    },
    "Sobel": {
        "concepto": "Gradiente vectorial",
        "detalle": "Se calculan cambios horizontales y verticales y luego su magnitud."
    },
    "Rotación": {
        "concepto": "Matriz de rotación",
        "detalle": "Las coordenadas de los píxeles se transforman mediante R(θ)."
    },
    "Markov": {
        "concepto": "Matriz estocástica",
        "detalle": "La intensidad se redistribuye entre los canales RGB mediante probabilidades de transición."
    },
    "Espejo horizontal": {
        "concepto": "Reflexión",
        "detalle": "Se transforma la coordenada horizontal mediante una matriz de reflexión."
    },
    "Zoom bilineal": {
        "concepto": "Interpolación bilineal",
        "detalle": "Los nuevos píxeles se estiman utilizando cuatro píxeles vecinos."
    },
}

M_SEPIA = np.array([
    [0.393, 0.769, 0.189],
    [0.349, 0.686, 0.168],
    [0.272, 0.534, 0.131]
], dtype=np.float64)

M_MARKOV = np.array([
    [0.80, 0.15, 0.05],
    [0.10, 0.85, 0.05],
    [0.05, 0.10, 0.85]
], dtype=np.float64)

W_GRISES = np.array([0.299, 0.587, 0.114], dtype=np.float64)


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def asegurar_rgb(imagen):
    return imagen.convert("RGB")


def pil_a_numpy(imagen):
    return np.asarray(asegurar_rgb(imagen))


def numpy_a_pil(matriz):
    return Image.fromarray(np.clip(matriz, 0, 255).astype(np.uint8))


def preparar_preview(imagen, max_lado=1500):
    imagen = asegurar_rgb(imagen)
    ancho, alto = imagen.size
    lado_mayor = max(ancho, alto)

    if lado_mayor <= max_lado:
        return imagen.copy()

    factor = max_lado / lado_mayor
    nuevo_tamano = (
        max(1, int(ancho * factor)),
        max(1, int(alto * factor))
    )

    return imagen.resize(nuevo_tamano, Image.Resampling.LANCZOS)


def convertir_a_png_bytes(imagen):
    buffer = io.BytesIO()
    imagen.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


# ============================================================
# FILTROS OPTIMIZADOS
# ============================================================

def filtro_grises(imagen):
    arr = pil_a_numpy(imagen).astype(np.float64)
    gris = np.dot(arr, W_GRISES)
    gris_rgb = np.stack([gris, gris, gris], axis=-1)
    return numpy_a_pil(gris_rgb)


def filtro_brillo(imagen, factor):
    arr = pil_a_numpy(imagen).astype(np.float64)
    return numpy_a_pil(arr * factor)


def filtro_sepia(imagen):
    arr = pil_a_numpy(imagen).astype(np.float64)
    forma = arr.shape
    pixeles = arr.reshape(-1, 3)
    nuevos = pixeles @ M_SEPIA.T
    return numpy_a_pil(nuevos.reshape(forma))


def filtro_blur(imagen, radio):
    return asegurar_rgb(imagen).filter(ImageFilter.BoxBlur(radius=radio))


def filtro_sobel(imagen):
    gris = asegurar_rgb(imagen).convert("L")

    kernel_x = ImageFilter.Kernel(
        (3, 3),
        [-1, 0, 1,
         -2, 0, 2,
         -1, 0, 1],
        scale=1
    )

    kernel_y = ImageFilter.Kernel(
        (3, 3),
        [-1, -2, -1,
          0,  0,  0,
          1,  2,  1],
        scale=1
    )

    gx = np.asarray(gris.filter(kernel_x), dtype=np.float64)
    gy = np.asarray(gris.filter(kernel_y), dtype=np.float64)

    magnitud = np.sqrt(gx ** 2 + gy ** 2)

    return Image.fromarray(
        np.clip(magnitud, 0, 255).astype(np.uint8)
    ).convert("RGB")


def filtro_rotacion(imagen, angulo):
    return asegurar_rgb(imagen).rotate(
        angulo,
        resample=Image.Resampling.BILINEAR,
        expand=False,
        fillcolor=(0, 0, 0)
    )


def filtro_markov(imagen):
    arr = pil_a_numpy(imagen).astype(np.float64)
    forma = arr.shape
    pixeles = arr.reshape(-1, 3)
    nuevos = pixeles @ M_MARKOV.T
    return numpy_a_pil(nuevos.reshape(forma))


def filtro_espejo(imagen):
    return ImageOps.mirror(asegurar_rgb(imagen))


def filtro_zoom_bilineal(imagen, factor):
    imagen = asegurar_rgb(imagen)
    ancho, alto = imagen.size

    return imagen.resize(
        (
            max(1, int(ancho * factor)),
            max(1, int(alto * factor))
        ),
        resample=Image.Resampling.BILINEAR
    )


def mezclar_imagenes(imagen_a, imagen_b, peso_a=0.5):
    imagen_a = asegurar_rgb(imagen_a)
    imagen_b = asegurar_rgb(imagen_b).resize(
        imagen_a.size,
        Image.Resampling.LANCZOS
    )

    a = np.asarray(imagen_a, dtype=np.float64)
    b = np.asarray(imagen_b, dtype=np.float64)

    return numpy_a_pil(
        peso_a * a + (1 - peso_a) * b
    )


def aplicar_filtro(imagen, nombre, parametros):
    if nombre == "Escala de grises":
        return filtro_grises(imagen)
    if nombre == "Brillo":
        return filtro_brillo(imagen, parametros["brillo"])
    if nombre == "Sepia":
        return filtro_sepia(imagen)
    if nombre == "Blur":
        return filtro_blur(imagen, parametros["blur"])
    if nombre == "Sobel":
        return filtro_sobel(imagen)
    if nombre == "Rotación":
        return filtro_rotacion(imagen, parametros["rotacion"])
    if nombre == "Markov":
        return filtro_markov(imagen)
    if nombre == "Espejo horizontal":
        return filtro_espejo(imagen)
    if nombre == "Zoom bilineal":
        return filtro_zoom_bilineal(imagen, parametros["zoom"])
    return imagen


def aplicar_pipeline(imagen, pipeline, parametros):
    resultado = imagen.copy()

    for nombre in pipeline:
        resultado = aplicar_filtro(
            resultado,
            nombre,
            parametros
        )

    return resultado


# ============================================================
# ESTADO
# ============================================================

if "pipeline" not in st.session_state:
    st.session_state.pipeline = []


# ============================================================
# ENCABEZADO
# ============================================================

st.title("🧮 Laboratorio de Filtros con Álgebra Lineal")
st.caption(
    "Carga una imagen, aplica uno o varios filtros y observa "
    "cómo distintas operaciones matemáticas transforman el resultado."
)

# ============================================================
# DISTRIBUCIÓN PRINCIPAL
# Imagen siempre visible a la izquierda / controles a la derecha
# ============================================================

zona_imagen, panel_control = st.columns([3.2, 1.15], gap="large")

# ------------------------------------------------------------
# PANEL DERECHO: CONTROLES
# ------------------------------------------------------------

with panel_control:

    st.subheader("Controles")

    archivo_1 = st.file_uploader(
        "Imagen principal",
        type=["png", "jpg", "jpeg"],
        key="imagen_principal"
    )

    usar_segunda = st.toggle(
        "Mezclar dos imágenes",
        value=False
    )

    archivo_2 = None

    if usar_segunda:
        archivo_2 = st.file_uploader(
            "Segunda imagen",
            type=["png", "jpg", "jpeg"],
            key="imagen_secundaria"
        )

    st.divider()

    st.markdown("#### Agregar filtro")

    opciones_restantes = [
        f for f in FILTROS_DISPONIBLES
        if f not in st.session_state.pipeline
    ]

    filtro_nuevo = st.selectbox(
        "Filtro",
        ["Seleccionar..."] + opciones_restantes,
        label_visibility="collapsed"
    )

    if st.button(
        "➕ Agregar al pipeline",
        use_container_width=True,
        disabled=(filtro_nuevo == "Seleccionar...")
    ):
        st.session_state.pipeline.append(filtro_nuevo)
        st.rerun()

    if st.session_state.pipeline:
        st.caption(
            f"{len(st.session_state.pipeline)} filtro(s) seleccionado(s)"
        )

        if st.button(
            "🗑️ Quitar todos",
            use_container_width=True
        ):
            st.session_state.pipeline = []
            st.rerun()

    st.divider()

    st.markdown("#### Parámetros")

    parametros = {
        "brillo": 1.5,
        "blur": 2,
        "rotacion": 45,
        "zoom": 2.0,
        "mezcla": 0.5,
    }

    hay_parametros = False

    if "Brillo" in st.session_state.pipeline:
        hay_parametros = True
        parametros["brillo"] = st.slider(
            "Brillo",
            min_value=0.2,
            max_value=2.5,
            value=1.5,
            step=0.1
        )

    if "Blur" in st.session_state.pipeline:
        hay_parametros = True
        parametros["blur"] = st.slider(
            "Radio del blur",
            min_value=1,
            max_value=10,
            value=2,
            step=1
        )

    if "Rotación" in st.session_state.pipeline:
        hay_parametros = True
        parametros["rotacion"] = st.slider(
            "Ángulo",
            min_value=-180,
            max_value=180,
            value=45,
            step=5
        )

    if "Zoom bilineal" in st.session_state.pipeline:
        hay_parametros = True
        parametros["zoom"] = st.slider(
            "Factor de zoom",
            min_value=1.1,
            max_value=4.0,
            value=2.0,
            step=0.1
        )

    if usar_segunda:
        hay_parametros = True
        parametros["mezcla"] = st.slider(
            "Peso imagen principal",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="1 = solo principal | 0 = solo segunda"
        )

    if not hay_parametros:
        st.caption(
            "Los controles aparecerán al seleccionar "
            "filtros que tengan valores ajustables."
        )


# ------------------------------------------------------------
# ZONA IZQUIERDA: IMAGEN SIEMPRE VISIBLE
# ------------------------------------------------------------

with zona_imagen:

    if archivo_1 is None:

        st.subheader("Vista de la imagen")

        st.container(height=530, border=True).info(
            "Carga una imagen desde el panel derecho para comenzar."
        )

        resultado = None
        imagen_original = None
        imagen_preview = None

    else:

        imagen_original = Image.open(archivo_1).convert("RGB")
        imagen_preview = preparar_preview(imagen_original)

        imagen_base = imagen_preview

        if usar_segunda and archivo_2 is not None:
            segunda_original = Image.open(archivo_2).convert("RGB")
            segunda_preview = preparar_preview(segunda_original)

            imagen_base = mezclar_imagenes(
                imagen_preview,
                segunda_preview,
                parametros["mezcla"]
            )

        if st.session_state.pipeline:
            resultado = aplicar_pipeline(
                imagen_base,
                st.session_state.pipeline,
                parametros
            )
        else:
            resultado = imagen_base.copy()

        # Mantener ambas imágenes visibles en la parte central.
        img_original_col, img_resultado_col = st.columns(2)

        with img_original_col:
            if usar_segunda and archivo_2 is not None:
                st.subheader("Base / mezcla")
                st.image(
                    imagen_base,
                    use_container_width=True
                )
            else:
                st.subheader("Original")
                st.image(
                    imagen_preview,
                    use_container_width=True
                )

        with img_resultado_col:
            st.subheader("Resultado")
            st.image(
                resultado,
                use_container_width=True
            )

        # Acciones directamente debajo de las imágenes,
        # pero sin sacar al usuario de la vista principal.
        accion1, accion2 = st.columns([1.4, 1])

        with accion1:
            procesar_original = st.checkbox(
                "Descargar en resolución original",
                value=False,
                help="Puede tardar más con imágenes grandes."
            )

        if procesar_original:
            base_descarga = imagen_original

            if usar_segunda and archivo_2 is not None:
                segunda_original = Image.open(archivo_2).convert("RGB")
                base_descarga = mezclar_imagenes(
                    imagen_original,
                    segunda_original,
                    parametros["mezcla"]
                )

            resultado_descarga = aplicar_pipeline(
                base_descarga,
                st.session_state.pipeline,
                parametros
            )
        else:
            resultado_descarga = resultado

        with accion2:
            st.download_button(
                "⬇️ Descargar resultado",
                data=convertir_a_png_bytes(resultado_descarga),
                file_name="resultado_filtros.png",
                mime="image/png",
                use_container_width=True
            )


# ============================================================
# SECCIÓN INFERIOR
# Orden del pipeline + explicación matemática
# ============================================================

st.divider()

orden_col, matematica_col = st.columns([1.2, 1.8], gap="large")

# ------------------------------------------------------------
# ORDEN DEL PIPELINE
# ------------------------------------------------------------

with orden_col:

    st.subheader("Orden de los filtros")

    if not st.session_state.pipeline:
        st.caption("Todavía no hay filtros en el pipeline.")

    else:

        st.caption("Se aplican de arriba hacia abajo.")

        for i, filtro in enumerate(st.session_state.pipeline):

            c1, c2, c3, c4 = st.columns([6, 1, 1, 1])

            with c1:
                st.write(f"**{i + 1}. {filtro}**")

            with c2:
                if st.button(
                    "↑",
                    key=f"up_{i}",
                    disabled=(i == 0)
                ):
                    st.session_state.pipeline[i - 1], st.session_state.pipeline[i] = (
                        st.session_state.pipeline[i],
                        st.session_state.pipeline[i - 1]
                    )
                    st.rerun()

            with c3:
                if st.button(
                    "↓",
                    key=f"down_{i}",
                    disabled=(i == len(st.session_state.pipeline) - 1)
                ):
                    st.session_state.pipeline[i + 1], st.session_state.pipeline[i] = (
                        st.session_state.pipeline[i],
                        st.session_state.pipeline[i + 1]
                    )
                    st.rerun()

            with c4:
                if st.button(
                    "✕",
                    key=f"delete_{i}"
                ):
                    st.session_state.pipeline.pop(i)
                    st.rerun()


# ------------------------------------------------------------
# MATEMÁTICA UTILIZADA
# ------------------------------------------------------------

with matematica_col:

    st.subheader("Matemática utilizada")

    if usar_segunda and archivo_2 is not None:
        peso = parametros["mezcla"]
        with st.container(border=True):
            st.markdown("**Mezcla de imágenes — suma de matrices y escalares**")
            st.write(
                f"Resultado = {peso:.2f} · A + "
                f"{1-peso:.2f} · B"
            )

    if not st.session_state.pipeline:
        st.caption(
            "Al agregar filtros, aquí aparecerá el concepto "
            "de Álgebra Lineal relacionado."
        )

    else:
        for i, filtro in enumerate(st.session_state.pipeline, start=1):
            info = CONCEPTOS[filtro]

            with st.container(border=True):
                st.markdown(
                    f"**{i}. {filtro} — {info['concepto']}**"
                )
                st.write(info["detalle"])
