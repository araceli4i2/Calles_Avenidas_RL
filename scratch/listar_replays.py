"""
Script para listar el número de pasos y el resultado de cada replay guardado en resultados/nivel0.
"""

import json
from pathlib import Path


def listar_replays():
    base = Path("resultados/nivel0")
    algos = ["qlearning", "sarsa", "montecarlo"]
    semillas_rep = {"qlearning": 3, "sarsa": 0, "montecarlo": 2}

    print("=" * 85)
    print("REPLAYS DE LAS SEMILLAS REPRESENTATIVAS (ILUSTRADAS EN ANIMACIONES)")
    print("=" * 85)
    print(f"{'Algoritmo':<14} | {'Semilla':^9} | {'Episodio':^10} | {'Pasos':^8} | {'Resultado':<12} | {'Recompensa':>12}")
    print("-" * 85)

    for algo in algos:
        s = semillas_rep[algo]
        for ep in [1, 100, "final"]:
            p = base / algo / f"seed{s}" / "replays" / f"replay_ep{ep}.json"
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                pasos = d.get("pasos_totales", len(d.get("trayectoria", [])))
                res = d.get("resultado", "desconocido")
                rew = d.get("recompensa_total", 0.0)
                print(f"{algo:<14} | seed{s:^5} | ep {str(ep):^6} | {pasos:^8} | {res:<12} | {rew:>12.1f}")
            else:
                print(f"{algo:<14} | seed{s:^5} | ep {str(ep):^6} | {'NO EXISTE':^8} | {'-':<12} | {'-':>12}")

    print("\n" + "=" * 85)
    print("INVENTARIO COMPLETO DE REPLAYS EXISTENTES (10 SEMILLAS x 3 HITOS x 3 ALGORITMOS)")
    print("=" * 85)
    print(f"{'Algoritmo':<14} | {'Semilla':^9} | {'Episodio':^10} | {'Pasos':^8} | {'Resultado':<12} | {'Recompensa':>12}")
    print("-" * 85)

    total_replays = 0
    for algo in algos:
        for s in range(10):
            for ep in [1, 100, "final"]:
                p = base / algo / f"seed{s}" / "replays" / f"replay_ep{ep}.json"
                if p.exists():
                    total_replays += 1
                    with open(p, "r", encoding="utf-8") as f:
                        d = json.load(f)
                    pasos = d.get("pasos_totales", len(d.get("trayectoria", [])))
                    res = d.get("resultado", "desconocido")
                    rew = d.get("recompensa_total", 0.0)
                    print(f"{algo:<14} | seed{s:^5} | ep {str(ep):^6} | {pasos:^8} | {res:<12} | {rew:>12.1f}")

    print("-" * 85)
    print(f"Total de replays listados: {total_replays} / 90")


if __name__ == "__main__":
    listar_replays()
