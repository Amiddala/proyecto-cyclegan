"""
inference.py — Pipeline de preprocesamiento, carga de pesos e inferencia.
Usado por app.py y también como módulo standalone.


IMPORTANTE: este módulo 
importa la arquitectura Generator directamente
desde models/cyclegan/networks.py, para garantizar que coincide EXACTAMENTE
con la red usada durante el entrenamiento (mismo bias=False, mismo orden
de capas, etc.). No se redefine la arquitectura aquí.

Uso rápido:
    from inference import CycleGANInference
    model = CycleGANInference("weights/G_A2B.pth")
    result = model.run(pil_image)
"""

import torch
from torchvision import transforms
from PIL import Image
import numpy as np

from models.cyclegan.networks import Generator


class CycleGANInference:
    """
    Encapsula la carga del generador y el pipeline completo:
        PIL Image  →  preprocesamiento  →  generador  →  PIL Image

    El modelo se carga UNA sola vez y se reutiliza en cada llamada a run().
    """

    # Transformaciones de preprocesamiento (igual que en entrenamiento,
    # sin el RandomCrop/Flip que solo aplican durante el entrenamiento)
    _preprocess = transforms.Compose([
        transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),                          # [0,255] → [0,1]
        transforms.Normalize([0.5, 0.5, 0.5],          # [0,1] → [-1,1]
                             [0.5, 0.5, 0.5]),
    ])

    def __init__(self, weights_path: str, n_residual: int = 9):
        """
        Args:
            weights_path: Ruta al archivo .pth con el state_dict del generador
                          (NO el checkpoint completo de entrenamiento; ver
                          export_weights.py para extraerlo desde un checkpoint).
            n_residual:   Número de bloques residuales (9 para 256px, debe
                          coincidir con el valor usado en train.py).
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.generator = self._load_generator(weights_path, n_residual)
        print(f"[CycleGANInference] Modelo cargado en {self.device} desde '{weights_path}'")

    def _load_generator(self, path: str, n_residual: int) -> Generator:
        """Carga el generador con los pesos entrenados."""
        generator = Generator(n_residual=n_residual)
        state_dict = torch.load(path, map_location=self.device, weights_only=True)

        # Compatibilidad: si por error se pasa un checkpoint completo
        # en vez del state_dict puro, intentamos extraer la clave correcta.
        if isinstance(state_dict, dict) and "G_AB" in state_dict:
            raise ValueError(
                f"El archivo '{path}' parece ser un checkpoint completo de "
                "entrenamiento (contiene G_AB/G_BA/D_A/D_B), no un state_dict "
                "de generador. Usa export_weights.py para extraer G_A2B.pth "
                "y G_B2A.pth a partir de este checkpoint."
            )

        generator.load_state_dict(state_dict)
        generator.to(self.device)
        generator.eval()
        return generator

    def _postprocess(self, tensor: torch.Tensor) -> Image.Image:
        """
        Convierte el tensor de salida del generador en PIL Image.
        Tensor: (1, 3, H, W) en [-1, 1]  →  PIL Image RGB
        """
        img = tensor.squeeze(0).cpu().detach()   # (3, H, W)
        img = (img * 0.5 + 0.5).clamp(0, 1)     # [-1,1] → [0,1]
        img_np = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        return Image.fromarray(img_np)

    @torch.no_grad()
    def run(self, image: Image.Image) -> Image.Image:
        """
        Ejecuta la traducción de dominio sobre una PIL Image.

        Args:
            image: Imagen de entrada (cualquier tamaño, RGB o RGBA).

        Returns:
            Imagen traducida como PIL Image RGB 256×256.
        """
        # Asegurar RGB (descarta canal alfa si existe)
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Preprocesar → tensor (1, 3, 256, 256)
        tensor = self._preprocess(image).unsqueeze(0).to(self.device)

        # Inferencia
        output_tensor = self.generator(tensor)

        # Postprocesar → PIL Image
        return self._postprocess(output_tensor)


# ─────────────────────────────────────────────
# Test rápido desde terminal
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Uso: python inference.py <ruta_pesos.pth> <ruta_imagen.jpg>")
        sys.exit(1)

    weights, img_path = sys.argv[1], sys.argv[2]
    model = CycleGANInference(weights)
    result = model.run(Image.open(img_path))
    out_path = "output_test.png"
    result.save(out_path)
    print(f"Resultado guardado en: {out_path}")