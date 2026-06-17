"""
inference.py — Pipeline de preprocesamiento, carga de pesos e inferencia.
Usado por app.py y también como módulo standalone.

Uso rápido:
    from inference import CycleGANInference
    model = CycleGANInference("weights/G_A2B.pth")
    result = model.run(pil_image)
"""

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np


# ─────────────────────────────────────────────
# Arquitectura del Generador ResNet (CycleGAN estándar)
# ─────────────────────────────────────────────

class ResidualBlock(nn.Module):
    """Bloque residual con dos conv 3×3 y Instance Normalization."""
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class GeneratorResNet(nn.Module):
    """
    Generador ResNet de CycleGAN.
    - Entrada:  imagen RGB 256×256 normalizada en [-1, 1]
    - Salida:   imagen RGB 256×256 normalizada en [-1, 1]
    - n_residual: 6 para imágenes ≤128px, 9 para 256px (por defecto)
    """
    def __init__(self, input_channels: int = 3, n_residual: int = 9):
        super().__init__()

        # Encoder
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, 64, 7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
        ]
        in_ch = 64
        for _ in range(2):          # 2 capas de downsampling
            out_ch = in_ch * 2
            model += [
                nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            in_ch = out_ch          # in_ch → 256

        # Bloques residuales
        for _ in range(n_residual):
            model.append(ResidualBlock(in_ch))

        # Decoder
        for _ in range(2):          # 2 capas de upsampling
            out_ch = in_ch // 2
            model += [
                nn.ConvTranspose2d(in_ch, out_ch, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            in_ch = out_ch          # in_ch → 64

        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, input_channels, 7),
            nn.Tanh(),              # salida en [-1, 1]
        ]
        self.model = nn.Sequential(*model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ─────────────────────────────────────────────
# Pipeline de Inferencia
# ─────────────────────────────────────────────

class CycleGANInference:
    """
    Encapsula la carga del generador y el pipeline completo:
        PIL Image  →  preprocesamiento  →  generador  →  PIL Image

    El modelo se carga UNA sola vez y se reutiliza en cada llamada a run().
    """

    # Transformaciones de preprocesamiento (igual que en entrenamiento)
    _preprocess = transforms.Compose([
        transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),                          # [0,255] → [0,1]
        transforms.Normalize([0.5, 0.5, 0.5],          # [0,1] → [-1,1]
                             [0.5, 0.5, 0.5]),
    ])

    def __init__(self, weights_path: str, n_residual: int = 9):
        """
        Args:
            weights_path: Ruta al archivo .pth del generador.
            n_residual:   Número de bloques residuales (9 para 256px).
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.generator = self._load_generator(weights_path, n_residual)
        print(f"[CycleGANInference] Modelo cargado en {self.device} desde '{weights_path}'")

    def _load_generator(self, path: str, n_residual: int) -> nn.Module:
        """Carga el generador con los pesos entrenados."""
        generator = GeneratorResNet(input_channels=3, n_residual=n_residual)
        state_dict = torch.load(path, map_location=self.device, weights_only=True)

        # Compatibilidad: algunos checkpoints guardan todo el estado
        if "generator" in state_dict:
            state_dict = state_dict["generator"]
        elif "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]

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