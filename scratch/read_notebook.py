import json

with open('notebooks/analisis_comparativo.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb.get('cells', [])):
    source = ''.join(cell.get('source', []))
    print(f"=== Cell {i} ({cell.get('cell_type')}) ===")
    print(source)
