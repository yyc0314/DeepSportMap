import fitz, os, sys
src = sys.argv[1] if len(sys.argv) > 1 else "SoccerNet 2024 Challenges Results.pdf"
out = sys.argv[2] if len(sys.argv) > 2 else "_pages"
os.makedirs(out, exist_ok=True)
doc = fitz.open(src)
print(f"pages={len(doc)}")
for i, page in enumerate(doc):
    pix = page.get_pixmap(dpi=180)
    p = os.path.join(out, f"page_{i+1:02d}.png")
    pix.save(p)
    print(p)
