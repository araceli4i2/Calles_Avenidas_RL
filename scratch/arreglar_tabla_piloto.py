import csv
from pathlib import Path
import numpy as np

def main():
    ruta_base = Path("resultados/piloto")
    corridas_info = [
        # (algo, cal_nombre, cal_decay, alpha_val, es_duplicado_mc)
        ("qlearning", "calA", 0.1, "0.1"),
        ("qlearning", "calA", 0.2, "0.2"),
        ("qlearning", "calB", 0.1, "0.1"),
        ("qlearning", "calB", 0.2, "0.2"),
        ("sarsa", "calA", 0.1, "0.1"),
        ("sarsa", "calA", 0.2, "0.2"),
        ("sarsa", "calB", 0.1, "0.1"),
        ("sarsa", "calB", 0.2, "0.2"),
        ("montecarlo", "calA", 0.1, "N/A (paso 1/N)"),
        ("montecarlo", "calB", 0.1, "N/A (paso 1/N)"),
    ]
    
    filas_resumen = []
    
    for algo, cal_nombre, alpha_num, alpha_label in corridas_info:
        alpha_str = f"{alpha_num:.1f}".replace(".", "")
        nivel = f"{cal_nombre}_a{alpha_str}"
        carpeta = ruta_base / nivel / algo / "seed0"
        
        ruta_eval = carpeta / "evaluaciones.csv"
        ruta_met = carpeta / "metricas.csv"
        
        with open(ruta_eval, "r", encoding="utf-8") as f:
            r_eval = list(csv.DictReader(f))
            
        episodios_eval = [int(fila["episodio"]) for fila in r_eval]
        tasas_salida = [float(fila["tasa_salida"]) for fila in r_eval]
        subopts = [float(fila["subopt_v_s0"]) if fila["subopt_v_s0"] else np.nan for fila in r_eval]
        recs_media = [float(fila["recompensa_media"]) for fila in r_eval]
        v_pi_eps_lista = [float(fila["v_pi_eps_s0"]) if fila["v_pi_eps_s0"] else None for fila in r_eval]
        
        # 1. Ep sostenido >= 90%
        ep_sostenido = None
        for i_eval in range(len(tasas_salida)):
            if all(t >= 90.0 for t in tasas_salida[i_eval:]):
                ep_sostenido = episodios_eval[i_eval]
                break
                
        # 2. Ep subopt < 5 por primera vez
        ep_subopt_lt_5 = None
        for i_eval in range(len(subopts)):
            if not np.isnan(subopts[i_eval]) and subopts[i_eval] < 5.0:
                ep_subopt_lt_5 = episodios_eval[i_eval]
                break
                
        # 3. Minimo subopt_v_s0
        min_subopt = float(np.nanmin(subopts)) if subopts else np.nan
        subopt_final = subopts[-1] if subopts else np.nan
        
        # 4. Capturas
        capturas_1k = 0
        capturas_ult_1k = 0
        with open(ruta_met, "r", encoding="utf-8") as f:
            for fila_m in csv.reader(f):
                if not fila_m or fila_m[0] == "episodio":
                    continue
                ep_m = int(fila_m[0])
                res_m = fila_m[4].lower()
                es_cap = (res_m in ("captura", "gato"))
                if 1 <= ep_m <= 1000 and es_cap:
                    capturas_1k += 1
                elif (30000 - 1000) < ep_m <= 30000 and es_cap:
                    capturas_ult_1k += 1
                    
        # 5. v_pi_eps_s0 para SARSA
        v_pi_eps_final = v_pi_eps_lista[-1] if v_pi_eps_lista and v_pi_eps_lista[-1] is not None else None
        
        filas_resumen.append({
            "algoritmo": algo,
            "calendario": cal_nombre,
            "alpha": alpha_label,
            "ep_ge90_sostenida": ep_sostenido if ep_sostenido is not None else "N/A",
            "ep_subopt_lt_5": ep_subopt_lt_5 if ep_subopt_lt_5 is not None else "N/A",
            "min_subopt_v_s0": min_subopt,
            "subopt_v_s0_final": subopt_final,
            "tasa_salida_final": tasas_salida[-1],
            "recompensa_media_final": recs_media[-1],
            "capturas_primeros_1000": capturas_1k,
            "capturas_ultimos_1000": capturas_ult_1k,
            "v_pi_eps_s0_final": f"{v_pi_eps_final:.4f}" if v_pi_eps_final is not None else "—",
        })

    # Imprimir en formato CSV
    print("algoritmo,calendario,alpha,ep_ge90_sost,ep_subopt_lt_5,min_subopt,subopt_final,salida_final,rec_media_final,cap_1k,cap_ult_1k,v_pi_eps_final")
    for r in filas_resumen:
        print(f"{r['algoritmo']},{r['calendario']},{r['alpha']},{r['ep_ge90_sostenida']},{r['ep_subopt_lt_5']},{r['min_subopt_v_s0']:.6f},{r['subopt_v_s0_final']:.6f},{r['tasa_salida_final']:.2f},{r['recompensa_media_final']:.4f},{r['capturas_primeros_1000']},{r['capturas_ultimos_1000']},{r['v_pi_eps_s0_final']}")

    # Guardar en resultados/piloto/resumen_piloto_corregido.csv
    ruta_guardar = ruta_base / "resumen_piloto_corregido.csv"
    with open(ruta_guardar, "w", newline="", encoding="utf-8") as f:
        campos = list(filas_resumen[0].keys())
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(filas_resumen)

if __name__ == "__main__":
    main()
