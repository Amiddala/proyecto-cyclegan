"""
train.py — Loop principal de entrenamiento CycleGAN

Uso en Colab:
    !python train.py --data_root ./data --n_epochs 200 --img_size 256

Estructura esperada en data_root:
    data/
    ├── trainA/   ← edificios en buen estado
    └── trainB/   ← edificios deteriorados
"""

import argparse
import os
import itertools

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image

from models.cyclegan.networks import Generator, Discriminator, weights_init
from models.cyclegan.utils import (
    ImageBuffer,
    LambdaLR,
    GANLoss,
    CycleLoss,
    IdentityLoss
)

# ─────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────
class UnpairedDataset(Dataset):
    """
    Carga imágenes de dos directorios sin alineación entre pares.
    Si los dominios tienen distinto número de imágenes, se cicla el menor.
    """
    def __init__(self, root_A: str, root_B: str, transform=None):
        self.files_A = sorted([
            os.path.join(root_A, f) for f in os.listdir(root_A)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        self.files_B = sorted([
            os.path.join(root_B, f) for f in os.listdir(root_B)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        self.transform = transform

    def __len__(self) -> int:
        return max(len(self.files_A), len(self.files_B))

    def __getitem__(self, idx: int) -> dict:
        img_A = Image.open(self.files_A[idx % len(self.files_A)]).convert("RGB")
        img_B = Image.open(self.files_B[idx % len(self.files_B)]).convert("RGB")
        if self.transform:
            img_A = self.transform(img_A)
            img_B = self.transform(img_B)
        return {"A": img_A, "B": img_B}


def build_transform(img_size: int = 256) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.12), Image.BICUBIC),  # crop augmentation
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # → [-1, 1]
    ])


# ─────────────────────────────────────────
# Loop de entrenamiento
# ─────────────────────────────────────────
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entrenando en: {device}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.sample_dir, exist_ok=True)

    # ── Modelos ──────────────────────────────────────────────────────────────
    G_AB = Generator(n_residual=args.n_residual).to(device)  # bueno  → deteriorado
    G_BA = Generator(n_residual=args.n_residual).to(device)  # deteriorado → bueno
    D_A  = Discriminator().to(device)
    D_B  = Discriminator().to(device)

    for net in [G_AB, G_BA, D_A, D_B]:
        net.apply(weights_init)

    # ── Cargar checkpoint si existe ───────────────────────────────────────
    start_epoch = 0
    ckpt = os.path.join(args.checkpoint_dir, "latest.pth")
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location=device)
        G_AB.load_state_dict(state["G_AB"])
        G_BA.load_state_dict(state["G_BA"])
        D_A.load_state_dict(state["D_A"])
        D_B.load_state_dict(state["D_B"])
        start_epoch = state["epoch"] + 1
        print(f"Checkpoint cargado. Reanudando desde época {start_epoch}")

    # ── Pérdidas ──────────────────────────────────────────────────────────
    criterion_gan      = GANLoss(smooth=0.1).to(device)
    criterion_cycle    = CycleLoss().to(device)
    criterion_identity = IdentityLoss().to(device)

    # ── Optimizadores ─────────────────────────────────────────────────────
    # Los dos generadores se optimizan juntos
    opt_G = torch.optim.Adam(
        itertools.chain(G_AB.parameters(), G_BA.parameters()),
        lr=args.lr, betas=(0.5, 0.999)
    )
    opt_D_A = torch.optim.Adam(D_A.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D_B = torch.optim.Adam(D_B.parameters(), lr=args.lr, betas=(0.5, 0.999))

    # ── Schedulers de LR ─────────────────────────────────────────────────
    lr_fn = LambdaLR(args.n_epochs, args.decay_epoch, offset=start_epoch)
    sched_G   = torch.optim.lr_scheduler.LambdaLR(opt_G,   lr_fn.step)
    sched_D_A = torch.optim.lr_scheduler.LambdaLR(opt_D_A, lr_fn.step)
    sched_D_B = torch.optim.lr_scheduler.LambdaLR(opt_D_B, lr_fn.step)

    # ── Dataset y DataLoader ──────────────────────────────────────────────
    dataset = UnpairedDataset(
        root_A=os.path.join(args.data_root, "trainA"),
        root_B=os.path.join(args.data_root, "trainB"),
        transform=build_transform(args.img_size),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True)

    # ── Buffers de imágenes ────────────────────────────────────────────────
    buffer_A = ImageBuffer()
    buffer_B = ImageBuffer()

    # ─────────────────────────────────────────────────────────────────────
    # Épocas
    # ─────────────────────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.n_epochs):
        for i, batch in enumerate(loader):
            real_A = batch["A"].to(device)
            real_B = batch["B"].to(device)

            # ══════════════════════════════════════
            # 1. Entrenar generadores G_AB y G_BA
            # ══════════════════════════════════════
            opt_G.zero_grad()

            # Pérdida de identidad  (opcional pero ayuda con colores)
            loss_id_A = criterion_identity(G_BA(real_A), real_A)
            loss_id_B = criterion_identity(G_AB(real_B), real_B)
            loss_id   = (loss_id_A + loss_id_B) * args.lambda_id

            # Pérdida adversarial
            fake_B   = G_AB(real_A)
            fake_A   = G_BA(real_B)
            loss_adv = (
                criterion_gan(D_B(fake_B), is_real=True) +
                criterion_gan(D_A(fake_A), is_real=True)
            )

            # Pérdida de ciclo: A→B→A  y  B→A→B
            rec_A     = G_BA(fake_B)
            rec_B     = G_AB(fake_A)
            loss_cycle = (
                criterion_cycle(rec_A, real_A) +
                criterion_cycle(rec_B, real_B)
            ) * args.lambda_cycle

            loss_G = loss_adv + loss_cycle + loss_id
            loss_G.backward()
            opt_G.step()

            # ══════════════════════════════════════
            # 2. Entrenar discriminador D_A
            # ══════════════════════════════════════
            opt_D_A.zero_grad()
            fake_A_buf = buffer_A.push_and_sample(fake_A.detach())
            loss_D_A = (
                criterion_gan(D_A(real_A),       is_real=True) +
                criterion_gan(D_A(fake_A_buf),   is_real=False)
            ) * 0.5
            loss_D_A.backward()
            opt_D_A.step()

            # ══════════════════════════════════════
            # 3. Entrenar discriminador D_B
            # ══════════════════════════════════════
            opt_D_B.zero_grad()
            fake_B_buf = buffer_B.push_and_sample(fake_B.detach())
            loss_D_B = (
                criterion_gan(D_B(real_B),       is_real=True) +
                criterion_gan(D_B(fake_B_buf),   is_real=False)
            ) * 0.5
            loss_D_B.backward()
            opt_D_B.step()

            # ── Log ───────────────────────────────────────────────────────
            if i % args.log_every == 0:
                print(
                    f"[Época {epoch+1}/{args.n_epochs}] "
                    f"[Paso {i}/{len(loader)}] "
                    f"G: {loss_G.item():.4f} | "
                    f"Ciclo: {loss_cycle.item():.4f} | "
                    f"D_A: {loss_D_A.item():.4f} | "
                    f"D_B: {loss_D_B.item():.4f}"
                )

        # ── Guardar muestras visuales ─────────────────────────────────
        if (epoch + 1) % args.sample_every == 0:
            grid = torch.cat([real_A[:2], fake_B[:2], rec_A[:2]], dim=0)
            save_image(
                grid * 0.5 + 0.5,                           # desnormalizar
                os.path.join(args.sample_dir, f"epoch_{epoch+1:03d}.png"),
                nrow=2,
            )

        # ── Guardar checkpoint ────────────────────────────────────────
        if (epoch + 1) % args.save_every == 0:
            path = os.path.join(args.checkpoint_dir, f"epoch_{epoch+1:03d}.pth")
            torch.save({
                "epoch":  epoch,
                "G_AB":   G_AB.state_dict(),
                "G_BA":   G_BA.state_dict(),
                "D_A":    D_A.state_dict(),
                "D_B":    D_B.state_dict(),
            }, path)
            # También guardar como "latest" para reanudar fácilmente
            torch.save(torch.load(path), ckpt)
            print(f"Checkpoint guardado: {path}")

        # ── Actualizar schedulers ─────────────────────────────────────
        sched_G.step()
        sched_D_A.step()
        sched_D_B.step()

    print("Entrenamiento completado.")


# ─────────────────────────────────────────
# Argumentos
# ─────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrenar CycleGAN")

    # Datos
    parser.add_argument("--data_root",     type=str,   default="./data")
    parser.add_argument("--checkpoint_dir",type=str,   default="./checkpoints")
    parser.add_argument("--sample_dir",    type=str,   default="./samples")

    # Modelo
    parser.add_argument("--img_size",      type=int,   default=256)
    parser.add_argument("--n_residual",    type=int,   default=9,
                        help="9 para 256×256, 6 para imágenes más pequeñas")

    # Entrenamiento
    parser.add_argument("--n_epochs",      type=int,   default=200)
    parser.add_argument("--decay_epoch",   type=int,   default=100,
                        help="Época desde la que el LR empieza a bajar")
    parser.add_argument("--batch_size",    type=int,   default=1,
                        help="CycleGAN clásico usa batch_size=1")
    parser.add_argument("--lr",            type=float, default=2e-4)
    parser.add_argument("--lambda_cycle",  type=float, default=10.0)
    parser.add_argument("--lambda_id",     type=float, default=5.0)

    # Utilidades
    parser.add_argument("--num_workers",   type=int,   default=4)
    parser.add_argument("--log_every",     type=int,   default=50)
    parser.add_argument("--sample_every",  type=int,   default=5)
    parser.add_argument("--save_every",    type=int,   default=10)

    args = parser.parse_args()
    train(args)