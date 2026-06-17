"""
utils.py — Buffer de repetición, scheduler de LR y pérdidas para CycleGAN
"""

import random
import torch
import torch.nn as nn
from torch import Tensor


# ─────────────────────────────────────────
# Buffer de imágenes (estabiliza el entrenamiento)
# ─────────────────────────────────────────
class ImageBuffer:
    """
    Almacena las últimas N imágenes generadas.
    El discriminador entrena con una mezcla de imágenes recientes
    y antiguas → evita que el generador "engañe" al discriminador
    con trucos de corto plazo.

    Uso:
        buffer = ImageBuffer(max_size=50)
        imgs_para_disc = buffer.push_and_sample(imgs_generadas)
    """
    def __init__(self, max_size: int = 50):
        self.max_size = max_size
        self.data: list[Tensor] = []

    def push_and_sample(self, images: Tensor) -> Tensor:
        """
        Recibe un batch, lo guarda parcialmente en el buffer
        y devuelve un batch mezclado (histórico + nuevo).
        """
        result = []
        for img in images:
            img = img.unsqueeze(0)                   # [C,H,W] → [1,C,H,W]

            if len(self.data) < self.max_size:
                self.data.append(img)
                result.append(img)
            else:
                if random.random() > 0.5:            # 50 % de probabilidad de usar histórico
                    idx = random.randint(0, self.max_size - 1)
                    result.append(self.data[idx].clone())
                    self.data[idx] = img             # reemplaza con la nueva imagen
                else:
                    result.append(img)

        return torch.cat(result, dim=0)


# ─────────────────────────────────────────
# Scheduler de tasa de aprendizaje
# ─────────────────────────────────────────
class LambdaLR:
    """
    Mantiene el LR constante las primeras `decay_start` épocas,
    luego lo baja linealmente hasta 0.

    Uso típico:
        scheduler = LambdaLR(n_epochs=200, decay_start=100)
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=scheduler.step
        )
    """
    def __init__(self, n_epochs: int, decay_start: int, offset: int = 0):
        assert decay_start <= n_epochs, "decay_start debe ser ≤ n_epochs"
        self.n_epochs = n_epochs
        self.decay_start = decay_start
        self.offset = offset

    def step(self, epoch: int) -> float:
        epoch += self.offset
        if epoch < self.decay_start:
            return 1.0
        return 1.0 - max(0.0, (epoch - self.decay_start) / (self.n_epochs - self.decay_start))


# ─────────────────────────────────────────
# Pérdidas
# ─────────────────────────────────────────
class GANLoss(nn.Module):
    """
    Pérdida adversarial con etiquetas suaves (label smoothing).
    Usa MSELoss (LSGAN) — más estable que BCELoss clásico.

    Uso:
        criterion = GANLoss()
        loss_real = criterion(D(real), is_real=True)
        loss_fake = criterion(D(fake), is_real=False)
    """
    def __init__(self, smooth: float = 0.0):
        super().__init__()
        self.smooth = smooth                         # 0.1 = label smoothing leve
        self.loss = nn.MSELoss()

    def forward(self, pred: Tensor, is_real: bool) -> Tensor:
        target = torch.ones_like(pred) if is_real else torch.zeros_like(pred)
        if is_real and self.smooth > 0:
            target = target - self.smooth            # etiqueta real → 0.9 en vez de 1.0
        return self.loss(pred, target)


class CycleLoss(nn.Module):
    """
    Pérdida de consistencia de ciclo: ||G_B(G_A(x)) - x||₁
    Obliga a que la transformación sea reversible.
    """
    def __init__(self):
        super().__init__()
        self.loss = nn.L1Loss()

    def forward(self, reconstructed: Tensor, real: Tensor) -> Tensor:
        return self.loss(reconstructed, real)


class IdentityLoss(nn.Module):
    """
    Pérdida de identidad: ||G_A(y) - y||₁
    Si le damos al generador una imagen del dominio destino,
    debería devolverla sin cambios → preserva colores originales.

    Peso recomendado: 0.5 × λ_cycle
    """
    def __init__(self):
        super().__init__()
        self.loss = nn.L1Loss()

    def forward(self, output: Tensor, real: Tensor) -> Tensor:
        return self.loss(output, real)