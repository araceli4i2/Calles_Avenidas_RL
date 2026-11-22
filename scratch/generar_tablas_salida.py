import csv
import sys
from pathlib import Path

def formatear_tabla_csv(ruta_csv: Path, max_filas: int = None, head_tail: bool = False, n_head: int = 5, n_tail: int = 5):
    if not ruta_csv.exists():
        print(f"Archivo no encontrado: {ruta_csv}")
        return
    with open(ruta_csv, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
    if not reader:
        print(f"Archivo vacío: {ruta_csv}")
        return
    header = reader[0]
    rows = reader[1:]
    
    if head_tail and len(rows) > (n_head + n_tail):
        filas_mostrar = rows[:n_head] + [["..."] * len(header)] + rows[-n_tail:]
    elif max_filas is not None:
        filas_mostrar = rows[:max_filas]
    else:
        filas_mostrar = rows

    # Anchos de columna
    col_widths = [len(h) for h in header]
    for r in filas_mostrar:
        for i, val in enumerate(r):
            if i < len(col_widths):
                col_widths[i] = max(col_widths[i], len(str(val)))

    # Imprimir Markdown
    linea_h = "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(header)) + " |"
    linea_sep = "| " + " | ".join("-" * col_widths[i] for i in range(len(header))) + " |"
    print(linea_h)
    print(linea_sep)
    for r in filas_mostrar:
        fila_str = "| " + " | ".join(str(r[i] if i < len(r) else "").ljust(col_widths[i]) for i in range(len(header))) + " |"
        print(fila_str)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        ruta = Path(sys.argv[1])
        formatear_tabla_csv(ruta)
