import csv
import json
from pathlib import Path
import sys

import numpy as np


def procesar_lote(carpeta_base: Path, num_eps: int):
    algoritmos = ["qlearning", "sarsa", "montecarlo", "td0"]
    semillas = list(range(10))

    resultados = {}

    for algo in algoritmos:
        tasa_salida_lista = []
        subopt_final_lista = []
        capturas_1k_lista = []
        ep_subopt_5_lista = []
        subopt_menor_2_conteo = 0

        for s in semillas:
            dir_corrida = carpeta_base / algo / f"seed{s}"
            csv_eval = dir_corrida / "evaluaciones.csv"
            csv_met = dir_corrida / "metricas.csv"

            # 1 & 2. Evaluaciones
            subopts_ep = []
            tasas_ep = []
            eps_eval = []
            with open(csv_eval, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    eps_eval.append(int(r["episodio"]))
                    val_sub = float(r["subopt_v_s0"]) if r["subopt_v_s0"] != "" else None
                    val_tasa = float(r["tasa_salida"]) if r["tasa_salida"] != "" else None
                    subopts_ep.append(val_sub)
                    tasas_ep.append(val_tasa)

            subopt_final = subopts_ep[-1] if subopts_ep else None
            tasa_final = tasas_ep[-1] if tasas_ep else None

            if tasa_final is not None:
                tasa_salida_lista.append(tasa_final)
            if subopt_final is not None:
                subopt_final_lista.append(subopt_final)
                if subopt_final < 2.0:
                    subopt_menor_2_conteo += 1

            # Primer ep subopt < 5
            primer_ep_5 = None
            for ep_i, sub_i in zip(eps_eval, subopts_ep):
                if sub_i is not None and sub_i < 5.0:
                    primer_ep_5 = ep_i
                    break
            if any(s is not None for s in subopts_ep):
                ep_subopt_5_lista.append(primer_ep_5)

            # 3. Capturas en últimos 1.000 episodios desde metricas.csv
            capturas_1k = 0
            with open(csv_met, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(",")
                    ep_num = int(parts[0])
                    if ep_num > (num_eps - 1000):
                        res_str = parts[4].strip().lower()
                        if "captura" in res_str:
                            capturas_1k += 1
            capturas_1k_lista.append(capturas_1k)

        resultados[algo] = {
            "tasa_salida": tasa_salida_lista,
            "subopt_final": subopt_final_lista,
            "capturas_1k": capturas_1k_lista,
            "ep_subopt_5": ep_subopt_5_lista,
            "frac_subopt_2": (subopt_menor_2_conteo / len(semillas)) if subopt_final_lista else None,
        }

    return resultados


def formatear_estadisticas(valores, formato_float=".2f"):
    # Filtra None / NaN si aplica
    vals = [v for v in valores if v is not None and not np.isnan(v)]
    if not vals:
        return "N/A | N/A | N/A"
    med = float(np.median(vals))
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    str_med = f"{med:{formato_float}}"
    str_rango = f"[{vmin:{formato_float}}, {vmax:{formato_float}}]"
    str_mean_std = f"{mean:{formato_float}} ± {std:{formato_float}}"
    return f"{str_med:>8} | {str_rango:>16} | {str_mean_std:>16}"


def main():
    lotes = [
        ("Nivel 0 (30k)", Path("resultados/nivel0"), 30000),
        ("Nivel 0 (60k)", Path("resultados/nivel0_60k"), 60000),
        ("Nivel 1 (60k)", Path("resultados/nivel1"), 60000),
    ]

    algos = ["qlearning", "sarsa", "montecarlo", "td0"]

    print("=" * 115)
    print("COMPARATIVA EXPERIMENTAL CONGELADA ENTRE NIVELES Y HORIZONTES (10 SEMILLAS POR CONFIGURACIÓN)")
    print("=" * 115)

    for nombre_lote, ruta, n_eps in lotes:
        datos_lote = procesar_lote(ruta, n_eps)
        print(f"\n>>> {nombre_lote.upper()} (Ruta: {ruta}, Presupuesto: {n_eps:,} episodios)")
        print("-" * 115)
        print(f"{'Métrica':<32} | {'Algoritmo':<11} | {'Mediana':>8} | {'Rango [min, max]':>16} | {'Media ± Desv':>16}")
        print("-" * 115)

        for met_key, met_nombre, fmt in [
            ("tasa_salida", "Tasa salida final (%)", ".2f"),
            ("subopt_final", "subopt_v_s0 final", ".4f"),
            ("capturas_1k", "Capturas ult 1k eps", ".1f"),
        ]:
            for algo in algos:
                vals = datos_lote[algo][met_key]
                linea = formatear_estadisticas(vals, fmt)
                print(f"{met_nombre:<32} | {algo:<11} | {linea}")
            print("-" * 115)

        # Episodio subopt < 5
        print(f"{'Episodio subopt < 5':<32} |")
        for algo in algos:
            vals = datos_lote[algo]["ep_subopt_5"]
            validos = [v for v in vals if v is not None]
            conteo_validos = len(validos)
            if conteo_validos == 0:
                print(f"{'  (primer ep con subopt < 5)':<32} | {algo:<11} | {'Nunca':>8} | {'N/A':>16} | {f'0/10 semillas':>16}")
            elif conteo_validos < len(vals):
                med = float(np.median(validos))
                vmin = float(np.min(validos))
                vmax = float(np.max(validos))
                mean = float(np.mean(validos))
                std = float(np.std(validos, ddof=1)) if len(validos) > 1 else 0.0
                str_rango = f"[{vmin:.0f}, {vmax:.0f}]"
                str_mean_std = f"{mean:.0f} ± {std:.0f} ({conteo_validos}/10)"
                print(f"{'  (primer ep con subopt < 5)':<32} | {algo:<11} | {med:>8.0f} | {str_rango:>16} | {str_mean_std:>16}")
            else:
                med = float(np.median(validos))
                vmin = float(np.min(validos))
                vmax = float(np.max(validos))
                mean = float(np.mean(validos))
                std = float(np.std(validos, ddof=1)) if len(validos) > 1 else 0.0
                str_rango = f"[{vmin:.0f}, {vmax:.0f}]"
                str_mean_std = f"{mean:.0f} ± {std:.0f}"
                print(f"{'  (primer ep con subopt < 5)':<32} | {algo:<11} | {med:>8.0f} | {str_rango:>16} | {str_mean_std:>16}")
        print("-" * 115)

        # Fracción semillas subopt < 2
        print(f"{'Fracción semillas subopt < 2':<32} |")
        for algo in algos:
            frac = datos_lote[algo]["frac_subopt_2"]
            if frac is None:
                print(f"{'  (subopt final < 2.0)':<32} | {algo:<11} | {'N/A':>8} | {'N/A':>16} | {'N/A':>16}")
            else:
                n_sem = int(round(frac * 10))
                print(f"{'  (subopt final < 2.0)':<32} | {algo:<11} | {frac:>8.2f} | {f'{n_sem}/10 semillas':>16} | {f'{frac*100:.1f} %':>16}")
        print("=" * 115)


if __name__ == "__main__":
    main()
