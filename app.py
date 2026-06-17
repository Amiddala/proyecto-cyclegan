"""
app.py — Punto de entrada principal del proyecto CycleGAN.
Levanta la interfaz Gradio conectada al pipeline de inferencia.
"""

import gradio as gr
import numpy as np
from PIL import Image
import os

from inference import CycleGANInference

# ─────────────────────────────────────────────
# Rutas a los pesos del generador (ajusta según tu carpeta)
# ─────────────────────────────────────────────
WEIGHTS_A2B = os.environ.get("WEIGHTS_A2B", "weights/G_A2B.pth")  # Bueno → Deteriorado
WEIGHTS_B2A = os.environ.get("WEIGHTS_B2A", "weights/G_B2A.pth")  # Deteriorado → Bueno

# ─────────────────────────────────────────────
# Carga única del modelo (evita recargar en cada clic)
# ─────────────────────────────────────────────
model_a2b: CycleGANInference | None = None
model_b2a: CycleGANInference | None = None


def get_model(direction: str) -> CycleGANInference:
    """Devuelve el modelo correcto con lazy-loading."""
    global model_a2b, model_b2a

    if direction == "A→B (Buen estado → Deteriorado)":
        if model_a2b is None:
            model_a2b = CycleGANInference(WEIGHTS_A2B)
        return model_a2b
    else:
        if model_b2a is None:
            model_b2a = CycleGANInference(WEIGHTS_B2A)
        return model_b2a


# ─────────────────────────────────────────────
# Función principal conectada a Gradio
# ─────────────────────────────────────────────
def translate_image(input_image: Image.Image, direction: str):
    """
    Recibe una PIL Image desde Gradio, la transforma con CycleGAN
    y devuelve la imagen resultante como PIL Image.
    """
    if input_image is None:
        raise gr.Error("Por favor, sube una imagen antes de continuar.")

    weights_path = WEIGHTS_A2B if direction == "A→B (Buen estado → Deteriorado)" else WEIGHTS_B2A
    if not os.path.exists(weights_path):
        raise gr.Error(
            f"No se encontró el archivo de pesos: '{weights_path}'.\n"
            "Coloca tus archivos .pth en la carpeta 'weights/' o ajusta las variables de entorno."
        )

    model = get_model(direction)
    output_image = model.run(input_image)
    return output_image


# ─────────────────────────────────────────────
# CSS personalizado — estética técnica/oscura
# ─────────────────────────────────────────────
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

:root {
    --bg-primary:   #0d0f14;
    --bg-surface:   #151921;
    --bg-card:      #1c2130;
    --accent:       #4fc3f7;
    --accent-dim:   #1a5f7a;
    --text-primary: #e2e8f0;
    --text-muted:   #64748b;
    --border:       #2a3347;
    --success:      #34d399;
    --mono:         'IBM Plex Mono', monospace;
    --sans:         'IBM Plex Sans', sans-serif;
}

body, .gradio-container {
    background: var(--bg-primary) !important;
    font-family: var(--sans) !important;
    color: var(--text-primary) !important;
}

/* Header */
.app-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.5rem;
}
.app-header h1 {
    font-family: var(--mono);
    font-size: 1.8rem;
    font-weight: 600;
    color: var(--accent);
    letter-spacing: -0.02em;
    margin: 0 0 0.4rem;
}
.app-header p {
    color: var(--text-muted);
    font-size: 0.9rem;
    margin: 0;
    font-weight: 300;
}
.tag {
    display: inline-block;
    background: var(--accent-dim);
    color: var(--accent);
    font-family: var(--mono);
    font-size: 0.7rem;
    padding: 2px 8px;
    border-radius: 4px;
    margin-bottom: 0.6rem;
    letter-spacing: 0.08em;
}

/* Panels */
.panel-label {
    font-family: var(--mono);
    font-size: 0.72rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.4rem;
}

/* Gradio overrides */
.gr-box, .gr-form, .gr-panel {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}
.gr-button-primary {
    background: var(--accent) !important;
    color: #000 !important;
    font-family: var(--mono) !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 0.6rem 1.8rem !important;
    transition: opacity 0.2s !important;
}
.gr-button-primary:hover { opacity: 0.85 !important; }
.gr-button-secondary {
    background: transparent !important;
    color: var(--text-muted) !important;
    border: 1px solid var(--border) !important;
    font-family: var(--mono) !important;
    border-radius: 6px !important;
}
label span {
    color: var(--text-primary) !important;
    font-family: var(--mono) !important;
    font-size: 0.8rem !important;
}
select, .gr-dropdown {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-primary) !important;
    font-family: var(--mono) !important;
    border-radius: 6px !important;
}
.footer-note {
    text-align: center;
    margin-top: 2rem;
    font-family: var(--mono);
    font-size: 0.72rem;
    color: var(--text-muted);
}

/* Ocultar footer de Gradio */
footer {
    display: none !important;
}
.built-with {
    display: none !important;
}


"""

# ─────────────────────────────────────────────
# Construcción de la interfaz Gradio
# ─────────────────────────────────────────────
def build_interface() -> gr.Blocks:
    with gr.Blocks(css=CUSTOM_CSS, title="CycleGAN · Traducción de Edificios") as demo:

        # Header
        gr.HTML("""
        <div class="app-header">
            <span class="tag">CycleGAN · Image-to-Image Translation</span>
            <h1>Transformación de Edificios</h1>
            <p>Traducción de dominio sin pares alineados · PyTorch · Aprendizaje no supervisado</p>
        </div>
        """)

        # Controles y paneles
        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML('<p class="panel-label">Configuración</p>')
                direction = gr.Dropdown(
                    choices=[
                        "A→B (Buen estado → Deteriorado)",
                        "B→A (Deteriorado → Buen estado)",
                    ],
                    value="A→B (Buen estado → Deteriorado)",
                    label="Dirección de traducción",
                )

                input_img = gr.Image(
                    type="pil",
                    label="Imagen de entrada",
                    height=280,
                    sources=["upload"],
                )

                with gr.Row():
                    run_btn = gr.Button("▶ Transformar", variant="primary")
                    clear_btn = gr.ClearButton(
                        components=[], value="✕ Limpiar", variant="secondary"
                    )

            with gr.Column(scale=1):
                gr.HTML('<p class="panel-label">Resultado</p>')
                output_img = gr.Image(
                    type="pil",
                    label="Imagen transformada",
                    height=280,
                    interactive=False,
                )

        clear_btn.add([input_img, output_img])

        # Ejemplos rápidos (opcional: pon imágenes en carpeta examples/)
        example_dir = "examples"
        if os.path.isdir(example_dir):
            example_files = [
                [os.path.join(example_dir, f), "A→B (Buen estado → Deteriorado)"]
                for f in os.listdir(example_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            if example_files:
                gr.Examples(
                    examples=example_files,
                    inputs=[input_img, direction],
                    label="Ejemplos de prueba",
                )



        # Eventos
        run_btn.click(
            fn=translate_image,
            inputs=[input_img, direction],
            outputs=output_img,
        )

    return demo


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    demo = build_interface()
    demo.launch(
        server_name="0.0.0.0",   # accesible en red local
        server_port=7860,
        share=False,             # True si usas Google Colab
        show_error=True,
    )