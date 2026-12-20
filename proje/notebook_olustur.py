"""analiz.py dosyasını '# %%' işaretlerinden bölerek enerji_tahmin.ipynb notebook'unu üretir ve çalıştırır."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
src = (ROOT / "analiz.py").read_text(encoding="utf-8")
cells = []
for block in src.split("# %%")[1:]:
    if block.startswith(" [markdown]"):
        text = block[len(" [markdown]"):].strip("\n")
        md = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in text.splitlines())
        cells.append(nbformat.v4.new_markdown_cell(md))
    else:
        cells.append(nbformat.v4.new_code_cell(block.strip("\n")))
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
nbformat.write(nb, ROOT / "enerji_tahmin.ipynb")
print("Notebook yazıldı.")
