"""
Ejecucion completa de notebooks/analisis.ipynb con nbclient.
"""

from pathlib import Path
import nbformat
from nbclient import NotebookClient

def main():
    nb_path = Path("notebooks/analisis.ipynb")
    print(f"Leyendo {nb_path}...")
    with open(nb_path, encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    client = NotebookClient(nb, timeout=600, kernel_name="python3")
    print("Ejecutando todas las celdas de analisis.ipynb...")
    client.execute()

    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    print("analisis.ipynb ejecutado y persistido con exito!")

if __name__ == "__main__":
    main()
