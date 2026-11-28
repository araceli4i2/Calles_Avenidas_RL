import time
from pathlib import Path

def extraer_giros_rapido(ruta_csv):
    pasos = []
    distancias = []
    with open(ruta_csv, "rb") as f:
        # Samplear cada 5 líneas
        for idx, line in enumerate(f):
            if idx % 5 != 0:
                continue
            if b'paso' in line and b'dist_gato' in line:
                idx_p = line.find(b'paso')
                p_part = line[idx_p + 4:].replace(b'"', b'').replace(b':', b'').split(b',')[0].replace(b'}', b'').strip()
                idx_d = line.find(b'dist_gato')
                d_part = line[idx_d + 9:].replace(b'"', b'').replace(b':', b'').split(b',')[0].replace(b'}', b'').strip()
                try:
                    pasos.append(int(p_part))
                    distancias.append(int(d_part))
                except Exception:
                    pass
    return pasos, distancias

t0 = time.time()
p = Path("resultados/nivel1/qlearning/seed0/metricas.csv")
p_arr, d_arr = extraer_giros_rapido(p)
print(f"Extracted {len(p_arr)} samples in {time.time() - t0:.4f} s")
print("Mean paso:", sum(p_arr) / len(p_arr))
print("Mean dist:", sum(d_arr) / len(d_arr))
