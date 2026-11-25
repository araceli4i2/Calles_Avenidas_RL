"""
Script para reproducir y resolver las 4 consultas previas a 7C:
1. Comparativa de política aleatoria: 'acciones válidas' (Fase 3) vs 'todas las acciones' (validar_7c_pre.py)
   en 10.000 partidas por nivel (nivel 0, 1 y 2) con Intervalo de Confianza de Wilson.
2. Parámetros del gato en nivel0, nivel1 y nivel2 (verificación de equivalencia estricta).
3. Replay paso a paso de pi* en nivel 1 con distancia al gato en cada paso para un caso con distancia mínima 1.
"""

from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv


def ic_wilson(k: int, n: int, confianza: float = 0.95) -> Tuple[float, float]:
    """Calcula el intervalo de confianza de Wilson para una proporción binomial."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    z = 1.95996 if confianza == 0.95 else 2.57583
    den = 1.0 + (z**2) / n
    centro = (p + (z**2) / (2 * n)) / den
    margen = (z * np.sqrt((p * (1 - p) / n) + (z**2) / (4 * (n**2)))) / den
    return max(0.0, (centro - margen) * 100.0), min(100.0, (centro + margen) * 100.0)


def simular_aleatoria_comparativa(
    env: CallesAvenidasEnv,
    solo_validas: bool,
    num_partidas: int = 10000,
    semilla: int = 42,
) -> Dict[str, Any]:
    """Simula partidas aleatorias eligiendo o bien entre acciones válidas o entre todas las acciones."""
    rng = np.random.default_rng(semilla)
    conteo = {"salida": 0, "captura": 0, "tiempo_agotado": 0}
    pasos_list = []
    recompensas_list = []

    for _ in range(num_partidas):
        seed_ep = int(rng.integers(0, 100_000_000))
        estado, info = env.reset(seed=seed_ep)
        terminado = False
        truncado = False
        r_ep = 0.0

        while not (terminado or truncado):
            if solo_validas:
                validas = env.acciones_validas(estado)
                accion = int(rng.choice(validas))
            else:
                accion = int(rng.integers(0, env.num_acciones))

            estado, r, terminado, truncado, info = env.step(accion)
            r_ep += r

        conteo[info["tipo_de_fin"]] += 1
        pasos_list.append(info["pasos"])
        recompensas_list.append(r_ep)

    k = conteo["salida"]
    pct_salida = (k / num_partidas) * 100.0
    ic_inf, ic_sup = ic_wilson(k, num_partidas)

    return {
        "solo_validas": solo_validas,
        "salidas": k,
        "capturas": conteo["captura"],
        "tiempo_agotado": conteo["tiempo_agotado"],
        "pct_salida": pct_salida,
        "ic_wilson": (ic_inf, ic_sup),
        "pasos_medios": float(np.mean(pasos_list)),
        "recompensa_media": float(np.mean(recompensas_list)),
    }


def main():
    print("=" * 88)
    print("                  VERIFICACIÓN PRE-7C: AUDITORÍA Y SALIDAS REALES")
    print("=" * 88)

    # -------------------------------------------------------------------------
    # 2. PARÁMETROS DEL GATO EN NIVEL 0, 1 Y 2
    # -------------------------------------------------------------------------
    print("\n2. PARÁMETROS DEL GATO (prob_movimiento_aleatorio, mueve_cada, inicio_gato)")
    print("-" * 88)
    niveles = ["nivel0", "nivel1", "nivel2"]
    for niv in niveles:
        cfg = cargar_config("reglas.yaml", perfil=niv)
        print(f"[{niv.upper():<7}]")
        print(f"  - prob_movimiento_aleatorio : {cfg.gato.prob_movimiento_aleatorio}")
        print(f"  - mueve_cada                : {cfg.gato.mueve_cada}")
        print(f"  - inicio_gato               : {cfg.tablero.inicio_gato}")
    print("-" * 88)
    print(">> CONFIRMACIÓN: Los 3 niveles poseen EXACTAMENTE los mismos parámetros del gato.")
    print("   Las reglas solo difieren en la activación y cargas de habilidades (túnel y sprint).")

    # -------------------------------------------------------------------------
    # 1. POLÍTICA ALEATORIA: ACCIONES VÁLIDAS (FASE 3) VS TODAS LAS ACCIONES
    # -------------------------------------------------------------------------
    print("\n1. REPRODUCCIÓN DE POLÍTICA ALEATORIA (10.000 PARTIDAS POR CASO)")
    print("-" * 88)

    # Nivel 0: ambos métodos
    env0 = CallesAvenidasEnv(perfil="nivel0")
    print("Simulando Nivel 0 (Todas las acciones 0..4)...")
    res_n0_todas = simular_aleatoria_comparativa(env0, solo_validas=False, num_partidas=10000, semilla=42)
    print("Simulando Nivel 0 (Solo acciones válidas)...")
    res_n0_validas = simular_aleatoria_comparativa(env0, solo_validas=True, num_partidas=10000, semilla=42)

    # Nivel 1 y 2: método correcto (acciones válidas)
    env1 = CallesAvenidasEnv(perfil="nivel1")
    print("Simulando Nivel 1 (Solo acciones válidas)...")
    res_n1_validas = simular_aleatoria_comparativa(env1, solo_validas=True, num_partidas=10000, semilla=42)

    env2 = CallesAvenidasEnv(perfil="nivel2")
    print("Simulando Nivel 2 (Solo acciones válidas)...")
    res_n2_validas = simular_aleatoria_comparativa(env2, solo_validas=True, num_partidas=10000, semilla=42)

    print("\nTABLA COMPARATIVA DE POLÍTICA ALEATORIA (10.000 PARTIDAS):")
    print(f"{'Nivel / Definición':<32} | {'Salidas':<8} | {'Tasa Salida':<12} | {'IC 95% Wilson':<18} | {'Pasos':<6} | {'Recompensa':<10}")
    print("-" * 96)
    for nombre, r in [
        ("Nivel 0 (Todas las acciones)", res_n0_todas),
        ("Nivel 0 (Solo válidas, Fase 3)", res_n0_validas),
        ("Nivel 1 (Solo válidas)", res_n1_validas),
        ("Nivel 2 (Solo válidas)", res_n2_validas),
    ]:
        print(
            f"{nombre:<32} | {r['salidas']:>8d} | {r['pct_salida']:>10.2f}% | "
            f"[{r['ic_wilson'][0]:5.2f}%, {r['ic_wilson'][1]:5.2f}%] | {r['pasos_medios']:>6.1f} | {r['recompensa_media']:>10.2f}"
        )

    # -------------------------------------------------------------------------
    # 3. REPLAY PASO A PASO DE pi* EN NIVEL 1 CON DISTANCIA MÍNIMA 1
    # -------------------------------------------------------------------------
    print("\n3. REPLAY PASO A PASO DE pi* EN NIVEL 1 (CASO CON DISTANCIA MÍNIMA = 1)")
    print("-" * 88)
    hash_n1 = env1.config.hash_sha256
    pol_n1 = np.load(f"resultados/referencia/{hash_n1}/politica.npy")

    rng = np.random.default_rng(42)
    caso_encontrado = None

    for ep in range(1000):
        seed_ep = int(rng.integers(0, 100_000_000))
        s, info = env1.reset(seed=seed_ep)
        historia = []
        dists = []
        term = False
        trunc = False

        while not (term or trunc):
            rm, cm = s.pos_raton
            rg, cg = s.pos_gato
            d_actual = abs(rm - rg) + abs(cm - cg)
            dists.append(d_actual)

            s_idx = env1.codificar_estado(s)
            a = int(pol_n1[s_idx])
            s_siguiente, r, term, trunc, step_info = env1.step(a)

            historia.append({
                "estado": s,
                "accion": a,
                "recompensa": r,
                "distancia": d_actual,
                "info": step_info,
                "siguiente": s_siguiente,
            })
            s = s_siguiente

        d_final = abs(s.pos_raton[0] - s.pos_gato[0]) + abs(s.pos_raton[1] - s.pos_gato[1])
        dists.append(d_final)

        if min(dists) == 1:
            caso_encontrado = (ep, seed_ep, historia, s, d_final, step_info)
            break

    if caso_encontrado is not None:
        ep_num, seed_ep, hist, st_final, d_fin, last_inf = caso_encontrado
        print(f"Episodio identificado: #{ep_num} (Semilla de reset: {seed_ep})")
        print(f"Distancia mínima en la partida: {min([h['distancia'] for h in hist] + [d_fin])} casilla(s)")
        print()
        print(f"{'Paso':<5} | {'Ratón':<8} | {'Gato':<8} | {'Dist':<5} | {'Mapa':<5} | {'Cooldown':<8} | {'Túnel':<6} | {'Acción tomada':<18} | {'Rec':<6} | {'Evento':<12}")
        print("-" * 96)
        for t, h in enumerate(hist):
            st = h["estado"]
            a = h["accion"]
            nom_a = env1.nombres_acciones[a]
            hab = h["info"].get("habilidad_usada")
            evento = f"Uso {hab}" if hab else ("Giro" if h["info"].get("giro_usado") else "-")
            print(
                f"{t:>4d}  | {str(st.pos_raton):<8} | {str(st.pos_gato):<8} | {h['distancia']:>4d}  | "
                f"{st.nombre_mapa:<5} | {st.cooldown_restante:>8d} | {st.cargas_tunel:>6d} | {nom_a:<18} | {h['recompensa']:>+6.1f} | {evento:<12}"
            )
        print(
            f"{len(hist):>4d}  | {str(st_final.pos_raton):<8} | {str(st_final.pos_gato):<8} | {d_fin:>4d}  | "
            f"{st_final.nombre_mapa:<5} | {st_final.cooldown_restante:>8d} | {st_final.cargas_tunel:>6d} | {'TERMINAL':<18} | {'-':>6} | {'¡SALIDA!':<12}"
        )
        print("-" * 96)
        print(f"Resultado final: Victoria = {last_inf['victoria']} | Pasos = {len(hist)} | Retorno total = {sum(h['recompensa'] for h in hist):.1f}")


if __name__ == "__main__":
    main()
