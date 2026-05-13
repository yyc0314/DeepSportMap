import fitz, os, sys
src = r"C:\Dev\SPORTS TECHNOLOGY\final_project\DeepSportMap.pdf"
out = r"C:\Dev\SPORTS TECHNOLOGY\final_project\_pages"
os.makedirs(out, exist_ok=True)
doc = fitz.open(src)
print(f"pages={len(doc)}")
for i, page in enumerate(doc):
    pix = page.get_pixmap(dpi=180)
    p = os.path.join(out, f"page_{i+1:02d}.png")
    pix.save(p)
    print(p)
