"""Genera susurro.ico: burbuja de diálogo con ondas suaves (dibujado a 1024 px y reducido)."""
from pathlib import Path
from PIL import Image, ImageDraw

S = 1024
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
# fondo: cuadrado redondeado oscuro
d.rounded_rectangle((40, 40, S - 40, S - 40), radius=220, fill=(24, 27, 34, 255))
# burbuja de diálogo
d.rounded_rectangle((170, 220, 854, 700), radius=200, fill=(46, 196, 182, 255))
d.polygon([(300, 640), (250, 840), (470, 690)], fill=(46, 196, 182, 255))
# ondas del susurro (arcos) dentro de la burbuja
cx, cy = 360, 460
d.ellipse((cx - 38, cy - 38, cx + 38, cy + 38), fill=(16, 40, 38, 255))
for i, r in enumerate((115, 200, 285)):
    d.arc((cx - r, cy - r, cx + r, cy + r), start=-42, end=42, fill=(16, 40, 38, 255 - i * 55), width=42)
out = Path(__file__).with_name("susurro.ico")
img.save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
img.resize((256, 256), Image.LANCZOS).save(Path(__file__).with_name("susurro.png"))
print("ok", out)
