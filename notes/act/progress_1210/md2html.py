import markdown, sys
src, out = sys.argv[1], sys.argv[2]
body = markdown.markdown(open(src, encoding="utf-8").read(), extensions=["tables", "sane_lists"])
css = """
@page { size: A4; margin: 16mm 15mm; }
body { font-family: "Microsoft JhengHei", "Noto Sans CJK TC", sans-serif; font-size: 10pt; line-height: 1.55; color: #191919; }
h1 { font-size: 17pt; margin: 0 0 4pt; }
h2 { font-size: 12.5pt; margin: 16pt 0 6pt; padding-bottom: 2pt; border-bottom: 1px solid #c2c2c2; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 8pt; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #d4d4d4; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #f3f3f3; }
code { font-family: Consolas, monospace; font-size: 8.5pt; background: #f3f3f3; padding: 0 2px; }
img { width: 82%; display: block; margin: 4pt auto; }
li { margin: 2pt 0; }
p { margin: 4pt 0; }
"""
open(out, "w", encoding="utf-8").write(f'<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>ACT x Toy Blocks 進度報告</title><style>{css}</style></head><body>{body}</body></html>')
