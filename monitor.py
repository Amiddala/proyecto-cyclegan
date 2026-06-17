"""
monitor.py — Lector del log de entrenamiento con resumen visual en terminal.

Uso (en otra terminal mientras entrenas):
    python monitor.py                                 # lee checkpoints/train.log
    python monitor.py --log checkpoints/train.log     # ruta personalizada
    python monitor.py --watch                         # modo live (refresca cada 5s)
"""

import argparse
import os
import re
import time
from collections import defaultdict

# ── Detección de color ──────────────────────────────────────────
try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
    COLOR = True
except ImportError:
    COLOR = False

def c(text, color=""):
    if not COLOR or not color:
        return text
    return color + text + Style.RESET_ALL


# ── Parseo de log ──────────────────────────────────────────────

BATCH_RE = re.compile(
    r"Época \[(\d+)/\d+\] Batch \[(\d+)/(\d+)\].*?"
    r"G=([\d.]+).*?D_A=([\d.]+).*?D_B=([\d.]+).*?"
    r"Cyc=\(([\d.]+),([\d.]+)\).*?Id=\(([\d.]+),([\d.]+)\)"
)

EPOCH_RE = re.compile(
    r"ÉPOCA (\d+)/(\d+) completada en ([\d.]+)s"
)

EPOCH_LOSS_RE = re.compile(
    r"G_total=([\d.]+).*?D_A=([\d.]+).*?D_B=([\d.]+)"
)


def parse_log(log_path: str):
    """Lee el log y extrae métricas por época y por batch."""
    epochs_summary = []   # [{epoch, G, D_A, D_B, elapsed}]
    batch_rows     = []   # [{epoch, batch, G, D_A, D_B, cyc_A, cyc_B}]

    if not os.path.exists(log_path):
        return epochs_summary, batch_rows

    current_epoch_total = None
    current_elapsed     = None

    with open(log_path, encoding="utf-8") as f:
        lines = f.readlines()

    for i, line in enumerate(lines):
        # Batch
        m = BATCH_RE.search(line)
        if m:
            batch_rows.append({
                "epoch": int(m.group(1)),
                "batch": int(m.group(2)),
                "total_batches": int(m.group(3)),
                "G":     float(m.group(4)),
                "D_A":   float(m.group(5)),
                "D_B":   float(m.group(6)),
                "cyc_A": float(m.group(7)),
                "cyc_B": float(m.group(8)),
                "id_A":  float(m.group(9)),
                "id_B":  float(m.group(10)),
            })

        # Época completada
        em = EPOCH_RE.search(line)
        if em:
            current_epoch_total = int(em.group(1))
            current_elapsed     = float(em.group(3))

        # Pérdidas promedio de época (línea siguiente al ÉPOCA...)
        lm = EPOCH_LOSS_RE.search(line)
        if lm and current_epoch_total is not None:
            epochs_summary.append({
                "epoch":   current_epoch_total,
                "G":       float(lm.group(1)),
                "D_A":     float(lm.group(2)),
                "D_B":     float(lm.group(3)),
                "elapsed": current_elapsed or 0.0,
            })
            current_epoch_total = None
            current_elapsed     = None

    return epochs_summary, batch_rows


# ── Renderizado ────────────────────────────────────────────────

BAR_WIDTH = 30

def sparkline(values, width=20):
    """Mini gráfico de línea ASCII de una serie de valores."""
    if not values:
        return ""
    mn, mx = min(values), max(values)
    rng = mx - mn or 1
    chars = " ▁▂▃▄▅▆▇█"
    bars  = [chars[int((v - mn) / rng * (len(chars) - 1))] for v in values]
    return "".join(bars[-width:])


def loss_bar(value, max_val=2.0, width=BAR_WIDTH):
    filled = int(min(value / max_val, 1.0) * width)
    bar = "█" * filled + "░" * (width - filled)
    return bar


def render(log_path: str):
    os.system("cls" if os.name == "nt" else "clear")
    epochs, batches = parse_log(log_path)

    print(c("╔══════════════════════════════════════════════════════╗", Fore.CYAN if COLOR else ""))
    print(c("║         CycleGAN · Monitor de Entrenamiento          ║", Fore.CYAN if COLOR else ""))
    print(c("╚══════════════════════════════════════════════════════╝", Fore.CYAN if COLOR else ""))
    print(f"  Log: {log_path}\n")

    if not epochs and not batches:
        print(c("  ⏳ Esperando datos de entrenamiento...", Fore.YELLOW if COLOR else ""))
        return

    # ── Estado actual ──────────────────────────────
    if batches:
        last = batches[-1]
        pct  = last["batch"] / last["total_batches"] * 100
        done = int(pct / 100 * BAR_WIDTH)
        bar  = "█" * done + "░" * (BAR_WIDTH - done)

        print(c("  PROGRESO ACTUAL", Fore.WHITE if COLOR else ""))
        print(f"  Época {last['epoch']}  Batch {last['batch']}/{last['total_batches']}")
        print(f"  [{bar}] {pct:.1f}%\n")

        print(c("  PÉRDIDAS (último batch)", Fore.WHITE if COLOR else ""))
        for label, key, color in [
            ("Generador  G", "G",   Fore.GREEN  if COLOR else ""),
            ("Discr.   D_A", "D_A", Fore.YELLOW if COLOR else ""),
            ("Discr.   D_B", "D_B", Fore.YELLOW if COLOR else ""),
            ("Ciclo      A", "cyc_A", Fore.CYAN if COLOR else ""),
            ("Ciclo      B", "cyc_B", Fore.CYAN if COLOR else ""),
        ]:
            val = last[key]
            bar = loss_bar(val)
            print(f"  {label}: {c(bar, color)} {val:.4f}")

    # ── Historial de épocas ────────────────────────
    if epochs:
        print(c("\n  HISTORIAL DE ÉPOCAS", Fore.WHITE if COLOR else ""))
        print(f"  {'Época':>6}  {'G_avg':>8}  {'D_A_avg':>8}  {'D_B_avg':>8}  {'Tiempo':>8}")
        print(f"  {'─'*6}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*8}")
        for ep in epochs[-15:]:   # últimas 15 épocas
            t = f"{ep['elapsed']:.1f}s"
            print(f"  {ep['epoch']:>6}  {ep['G']:>8.4f}  {ep['D_A']:>8.4f}  {ep['D_B']:>8.4f}  {t:>8}")

        # Sparklines
        g_vals   = [e["G"]   for e in epochs]
        d_a_vals = [e["D_A"] for e in epochs]
        d_b_vals = [e["D_B"] for e in epochs]
        print(c("\n  TENDENCIA (últimas épocas)", Fore.WHITE if COLOR else ""))
        print(f"  G   {c(sparkline(g_vals),   Fore.GREEN  if COLOR else '')}")
        print(f"  D_A {c(sparkline(d_a_vals), Fore.YELLOW if COLOR else '')}")
        print(f"  D_B {c(sparkline(d_b_vals), Fore.YELLOW if COLOR else '')}")

    # ── Diagnóstico rápido ─────────────────────────
    if epochs and len(epochs) >= 3:
        print(c("\n  DIAGNÓSTICO", Fore.WHITE if COLOR else ""))
        recent_G   = [e["G"]   for e in epochs[-5:]]
        recent_D_A = [e["D_A"] for e in epochs[-5:]]
        recent_D_B = [e["D_B"] for e in epochs[-5:]]

        avg_G   = sum(recent_G)   / len(recent_G)
        avg_D_A = sum(recent_D_A) / len(recent_D_A)
        avg_D_B = sum(recent_D_B) / len(recent_D_B)

        # Heurísticas simples
        if avg_D_A < 0.1 or avg_D_B < 0.1:
            print(c("  ⚠  Discriminador muy fuerte — generador puede estar colapsando.", Fore.RED if COLOR else ""))
        elif avg_D_A > 0.45 and avg_D_B > 0.45:
            print(c("  ✓  Discriminadores balanceados (~0.5). ¡Buen signo!", Fore.GREEN if COLOR else ""))
        else:
            print(c("  ℹ  Discriminadores aprendiendo. Normal en épocas tempranas.", Fore.CYAN if COLOR else ""))

        if avg_G > 5.0:
            print(c("  ⚠  Pérdida G alta. Puede necesitar más épocas.", Fore.YELLOW if COLOR else ""))

    samples_dir = os.path.dirname(log_path).replace("checkpoints", "samples")
    if os.path.isdir(samples_dir):
        sample_files = sorted(f for f in os.listdir(samples_dir) if f.endswith(".png"))
        if sample_files:
            print(c(f"\n  Última muestra visual: samples/{sample_files[-1]}", Fore.CYAN if COLOR else ""))

    print(f"\n  Actualizado: {time.strftime('%H:%M:%S')}")


# ── Entry point ────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Monitor de entrenamiento CycleGAN")
    parser.add_argument("--log",   type=str, default="checkpoints/train.log")
    parser.add_argument("--watch", action="store_true", help="Refrescar automáticamente")
    parser.add_argument("--interval", type=int, default=5, help="Segundos entre refresco")
    args = parser.parse_args()

    if args.watch:
        try:
            while True:
                render(args.log)
                print(f"\n  (Ctrl+C para salir · refresco cada {args.interval}s)")
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\n  Monitor detenido.")
    else:
        render(args.log)


if __name__ == "__main__":
    main()