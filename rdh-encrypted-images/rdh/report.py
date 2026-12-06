"""Self-contained HTML report (open in any browser) showing every step."""
import base64
import html
import io
import numpy as np
from PIL import Image

CSS = """
body{font-family:Segoe UI,Arial,sans-serif;background:#f4f6fa;color:#1d2433;margin:0}
header{background:#1f3a68;color:#fff;padding:28px 40px}
header h1{margin:0 0 6px;font-size:26px} header p{margin:0;opacity:.85}
main{max-width:1150px;margin:24px auto;padding:0 20px}
section{background:#fff;border-radius:10px;padding:22px 26px;margin-bottom:22px;
box-shadow:0 1px 4px rgba(0,0,0,.08)}
h2{margin-top:0;color:#1f3a68;font-size:20px}
.badge{display:inline-block;background:#1f3a68;color:#fff;border-radius:50%;width:28px;
height:28px;text-align:center;line-height:28px;margin-right:8px;font-size:15px}
.imgs{display:flex;flex-wrap:wrap;gap:16px;margin:14px 0}
figure{margin:0;text-align:center;font-size:13px;color:#444}
figure img{display:block;width:240px;image-rendering:pixelated;border:1px solid #ccc}
figure img.hist{width:300px;image-rendering:auto}
table{border-collapse:collapse;margin-top:8px}
td,th{border:1px solid #d5d9e2;padding:6px 12px;font-size:14px;text-align:left}
th{background:#eef1f7}
.ok{color:#0a7d33;font-weight:600}.bad{color:#b3261e;font-weight:600}
pre{background:#10151f;color:#d6e2ff;padding:12px;border-radius:6px;overflow-x:auto}
"""


def _b64(arr):
    buf = io.BytesIO()
    Image.fromarray(np.asarray(arr).astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class Report:
    def __init__(self, title, subtitle):
        self.title, self.subtitle, self.parts, self.n = title, subtitle, [], 0

    def section(self, title, text="", images=(), table=(), code=""):
        self.n += 1
        h = [f'<section><h2><span class="badge">{self.n}</span>{html.escape(title)}</h2>']
        if text:
            h.append(f"<p>{text}</p>")
        if images:
            h.append('<div class="imgs">')
            for cap, arr, *kind in images:
                cls = ' class="hist"' if kind and kind[0] == "hist" else ""
                h.append(f'<figure><img{cls} src="data:image/png;base64,{_b64(arr)}">'
                         f"<figcaption>{html.escape(cap)}</figcaption></figure>")
            h.append("</div>")
        if table:
            h.append("<table>")
            for k, v in table:
                h.append(f"<tr><th>{html.escape(str(k))}</th><td>{v}</td></tr>")
            h.append("</table>")
        if code:
            h.append(f"<pre>{html.escape(code)}</pre>")
        h.append("</section>")
        self.parts.append("".join(h))

    def save(self, path):
        doc = (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(self.title)}"
               f"</title><style>{CSS}</style></head><body><header><h1>{html.escape(self.title)}</h1>"
               f"<p>{html.escape(self.subtitle)}</p></header><main>{''.join(self.parts)}</main></body></html>")
        with open(path, "w", encoding="utf-8") as f:
            f.write(doc)
