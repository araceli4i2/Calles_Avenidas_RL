from pathlib import Path
import csv
import numpy as np

print("=== MONTE CARLO POR SEMILLA ===")
for s in range(10):
    p_ev = Path(f"resultados/nivel0/montecarlo/seed{s}/evaluaciones.csv")
    with open(p_ev, "r", encoding="utf-8") as f:
        evs = list(csv.DictReader(f))
    p_met = Path(f"resultados/nivel0/montecarlo/seed{s}/metricas.csv")
    with open(p_met, "r", encoding="utf-8") as f:
        mets = list(csv.reader(f))[1:]
    
    ev_final = evs[-1]
    caps_tot = sum(1 for r in mets if r[4] == "captura")
    caps_ult1k = sum(1 for r in mets[-1000:] if r[4] == "captura")
    sal_ult1k = sum(1 for r in mets[-1000:] if r[4] == "salida")
    
    # ep90 greedy en evaluaciones (evaluacion con epsilon=0, 100 partidas)
    ep90_greedy = next((int(r["episodio"]) for r in evs if float(r["tasa_salida"]) >= 90.0), None)
    
    print(f"Seed {s}: ev_salida={ev_final['tasa_salida']}% | rec={ev_final['recompensa_media']} | subopt={ev_final['subopt_v_s0']} | ep90_greedy={ep90_greedy} | caps_ult1k_entreno={caps_ult1k} | caps_tot={caps_tot}")

# Now let's find where 84.2%, 153.5, and 24,800 came from!
print("\n=== BUSCAR DE DÓNDE SALIÓ 84.2%, 153.5, 24800 ===")
# Could it be from a different file, or from pilot, or did someone calculate a rolling average or something?
p_resumen = Path("informe/figuras/tabla_resumen.csv")
if p_resumen.exists():
    with open(p_resumen, "r", encoding="utf-8") as f:
        print("tabla_resumen.csv:")
        print(f.read())
