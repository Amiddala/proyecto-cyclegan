"""
export_weights.py — Extrae los generadores de un checkpoint de entrenamiento
y los guarda como archivos .pth sueltos, listos para usar con app.py.

Tu train.py guarda checkpoints como un diccionario completo:
    {"epoch": ..., "G_AB": ..., "G_BA": ..., "D_A": ..., "D_B": ...}

Pero app.py / inference.py esperan archivos que contengan SOLO el
state_dict del generador. Este script hace esa conversión.

Uso:
    python export_weights.py --checkpoint checkpoints/epoch_200.pth
    python export_weights.py --checkpoint checkpoints/latest.pth --out_dir weights
"""

import argparse
import os
import torch


def export(checkpoint_path: str, out_dir: str):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"No se encontró el checkpoint: '{checkpoint_path}'")

    print(f"Cargando checkpoint: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location="cpu")

    if not isinstance(state, dict) or "G_AB" not in state or "G_BA" not in state:
        raise ValueError(
            "El checkpoint no tiene el formato esperado (debe contener "
            "las claves 'G_AB' y 'G_BA'). Claves encontradas: "
            f"{list(state.keys()) if isinstance(state, dict) else type(state)}"
        )

    os.makedirs(out_dir, exist_ok=True)

    path_a2b = os.path.join(out_dir, "G_A2B.pth")
    path_b2a = os.path.join(out_dir, "G_B2A.pth")

    torch.save(state["G_AB"], path_a2b)
    torch.save(state["G_BA"], path_b2a)

    epoch = state.get("epoch", "desconocida")
    print(f"Checkpoint correspondiente a la época: {epoch}")
    print(f"Generador A→B guardado en: {path_a2b}")
    print(f"Generador B→A guardado en: {path_b2a}")
    print("\nListo. Ya puedes ejecutar 'python app.py'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extrae los generadores de un checkpoint de CycleGAN"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Ruta al checkpoint .pth (ej: checkpoints/epoch_200.pth o checkpoints/latest.pth)"
    )
    parser.add_argument(
        "--out_dir", type=str, default="weights",
        help="Carpeta donde guardar G_A2B.pth y G_B2A.pth (default: weights/)"
    )
    args = parser.parse_args()
    export(args.checkpoint, args.out_dir)