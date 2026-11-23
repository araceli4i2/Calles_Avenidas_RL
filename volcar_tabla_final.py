"""
volcar_tabla_final.py: Lee SOLO resultados/nivel0 y emite la tabla completa
de 40 filas (por algoritmo y semilla).
"""
import csv
from pathlib import Path

def main():
    ruta_base = Path("resultados/nivel0")
    algoritmos = ["qlearning", "sarsa", "montecarlo", "td0"]
    
    print(f"{'Algoritmo':<12} | {'Semilla':<7} | {'Salida Greedy (ε=0)':<20} | {'Recompensa Media':<17} | {'Subopt V*(s0)':<14} | {'Caps Ult 1k Entreno':<20} | {'Ep 90% Sostenido':<16}")
    print("-" * 115)
    
    for algo in algoritmos:
        for s in range(10):
            dir_s = ruta_base / algo / f"seed{s}"
            p_ev = dir_s / "evaluaciones.csv"
            p_met = dir_s / "metricas.csv"
            
            with open(p_ev, "r", encoding="utf-8") as f:
                evs = list(csv.DictReader(f))
            
            ev_final = evs[-1]
            ts = ev_final["tasa_salida"]
            tasa_salida_str = f"{float(ts):.2f}" if ts != "" else "N/A"
            rm = ev_final["recompensa_media"]
            rec_media_str = f"{float(rm):.4f}" if rm != "" else "N/A"
            subopt = ev_final["subopt_v_s0"]
            subopt_str = f"{float(subopt):.4f}" if subopt != "" else "N/A"
            
            # ep al 90% sostenido en evaluaciones greedy
            ep90_sostenido = None
            if ts != "":
                for i, r in enumerate(evs):
                    if r["tasa_salida"] != "" and float(r["tasa_salida"]) >= 90.0:
                        if all(post["tasa_salida"] != "" and float(post["tasa_salida"]) >= 90.0 for post in evs[i:]):
                            ep90_sostenido = int(r["episodio"])
                            break
                if ep90_sostenido is None:
                    ep90_sostenido = next((int(r["episodio"]) for r in evs if r["tasa_salida"] != "" and float(r["tasa_salida"]) >= 90.0), None)
            ep90_str = str(ep90_sostenido) if ep90_sostenido is not None else "N/A"
            
            # capturas ultimos 1000 ep de entrenamiento
            caps_str = "N/A"
            if p_met.exists():
                with open(p_met, "r", encoding="utf-8") as f:
                    r_met = csv.reader(f)
                    next(r_met)
                    mets = list(r_met)
                caps_str = str(sum(1 for row in mets[-1000:] if row[4] == "captura"))
                
            print(f"{algo:<12} | {s:<7} | {tasa_salida_str:<20} | {rec_media_str:<17} | {subopt_str:<14} | {caps_str:<20} | {ep90_str:<16}")

if __name__ == "__main__":
    main()
