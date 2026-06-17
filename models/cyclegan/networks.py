"""
networks.py — Generador (ResNet) y Discriminador (PatchGAN) para CycleGAN
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────
# Bloque residual (corazón del generador)
# ─────────────────────────────────────────
class ResidualBlock(nn.Module):
    """
    Un bloque residual con 2 capas conv + normalización.
    La conexión de salto (skip) preserva la información de la imagen original.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),          # padding sin artefactos en bordes
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            nn.InstanceNorm2d(channels),    # IN es mejor que BN para style transfer
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)           # conexión residual


# ─────────────────────────────────────────
# Generador (arquitectura ResNet)
# ─────────────────────────────────────────
class Generator(nn.Module):
    """
    Generador G_A→B (o G_B→A con los mismos pesos iniciales).

    Arquitectura:
      Encoder  → 3 capas de downsampling (c7s1-64, d128, d256)
      Bloques  → 9 ResBlocks para 256×256 (6 para 128×128)
      Decoder  → 2 capas de upsampling (u128, u64) + conv final

    Parámetros:
      input_channels  : 3 (RGB)
      output_channels : 3 (RGB)
      n_residual      : 9 (recomendado para imágenes 256×256)
      base_filters    : 64
    """
    def __init__(
        self,
        input_channels: int = 3,
        output_channels: int = 3,
        n_residual: int = 9,
        base_filters: int = 64,
    ):
        super().__init__()

        # ── Encoder ──────────────────────────────────────
        encoder = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, base_filters, kernel_size=7, bias=False),
            nn.InstanceNorm2d(base_filters),
            nn.ReLU(inplace=True),
        ]
        f = base_filters
        for _ in range(2):                              # 2 capas de downsampling
            encoder += [
                nn.Conv2d(f, f * 2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(f * 2),
                nn.ReLU(inplace=True),
            ]
            f *= 2                                      # 64 → 128 → 256

        # ── Bloques residuales ────────────────────────────
        residual = [ResidualBlock(f) for _ in range(n_residual)]

        # ── Decoder ──────────────────────────────────────
        decoder = []
        for _ in range(2):                              # 2 capas de upsampling
            decoder += [
                nn.ConvTranspose2d(f, f // 2, kernel_size=3, stride=2,
                                   padding=1, output_padding=1, bias=False),
                nn.InstanceNorm2d(f // 2),
                nn.ReLU(inplace=True),
            ]
            f //= 2                                     # 256 → 128 → 64

        decoder += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(f, output_channels, kernel_size=7),
            nn.Tanh(),                                  # salida en [-1, 1]
        ]

        self.model = nn.Sequential(*encoder, *residual, *decoder)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ─────────────────────────────────────────
# Discriminador (PatchGAN 70×70)
# ─────────────────────────────────────────
class Discriminator(nn.Module):
    """
    PatchGAN: clasifica parches de 70×70 px como reales/falsos.
    Esto captura texturas locales mejor que un discriminador global.

    Parámetros:
      input_channels : 3 (RGB)
      base_filters   : 64
      n_layers       : 3 (tamaño de parche ≈ 70×70)
    """
    def __init__(
        self,
        input_channels: int = 3,
        base_filters: int = 64,
        n_layers: int = 3,
    ):
        super().__init__()

        layers = [
            # Primera capa sin normalización
            nn.Conv2d(input_channels, base_filters, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        f = base_filters
        for i in range(1, n_layers):
            f_next = min(f * 2, 512)
            layers += [
                nn.Conv2d(f, f_next, kernel_size=4, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(f_next),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            f = f_next

        # Penúltima capa (stride 1)
        f_next = min(f * 2, 512)
        layers += [
            nn.Conv2d(f, f_next, kernel_size=4, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(f_next),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        # Capa de salida → mapa de 1 canal (real/falso por parche)
        layers += [
            nn.Conv2d(f_next, 1, kernel_size=4, stride=1, padding=1),
        ]

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ─────────────────────────────────────────
# Utilidades
# ─────────────────────────────────────────
def weights_init(m: nn.Module) -> None:
    """
    Inicializa pesos con N(0, 0.02) — estándar para GANs.
    Llamar con: generator.apply(weights_init)
    """
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)
    elif "InstanceNorm2d" in classname and m.weight is not None:
        nn.init.normal_(m.weight.data, mean=1.0, std=0.02)
        nn.init.constant_(m.bias.data, 0.0)


def get_model_summary(img_size: int = 256) -> None:
    """Imprime las formas de salida de cada red para verificar."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dummy = torch.randn(1, 3, img_size, img_size).to(device)

    G = Generator().to(device).apply(weights_init)
    D = Discriminator().to(device).apply(weights_init)

    print(f"Dispositivo: {device}")
    print(f"Entrada:        {dummy.shape}")
    print(f"Generador G(x): {G(dummy).shape}")       # debe ser [1, 3, 256, 256]
    print(f"Discriminador:  {D(dummy).shape}")        # debe ser [1, 1,  30,  30]


if __name__ == "__main__":
    get_model_summary()