from pathlib import Path
from PIL import Image

dir_anim = Path("informe/animaciones")
archivos = sorted(dir_anim.glob("*.gif"))
print(f"Total de GIFs encontrados: {len(archivos)}")
print(f"{'Archivo':<38} | {'Frames':^8} | {'Dimensiones':^13} | {'Tamano':>12} | {'< 10 MB':^9}")
print("-" * 90)
for p in archivos:
    tam_kb = p.stat().st_size / 1024.0
    tam_mb = tam_kb / 1024.0
    with Image.open(p) as img:
        frames = getattr(img, "n_frames", 1)
        dims = f"{img.width}x{img.height}"
    cumple = "SÍ (OK)" if tam_mb < 10.0 else "NO"
    print(f"{p.name:<38} | {frames:^8} | {dims:^13} | {tam_kb:>9.1f} KB | {cumple:^9}")
