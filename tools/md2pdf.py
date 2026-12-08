#!/usr/bin/env python3
"""把技术文档 Markdown 转成 PDF（不依赖 pandoc / markdown 库，用本机 Chrome 无头打印）。

只支持本仓库文档用到的子集：标题、段落、列表、表格、代码块、引用、图片、粗体、行内代码、链接。

    python3 tools/md2pdf.py docs/技术文档.md docs/技术文档.pdf
"""

import html
import os
import re
import shutil
import subprocess
import sys
import tempfile

CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: "Noto Sans CJK SC","PingFang SC","HarmonyOS Sans SC","Microsoft YaHei",sans-serif;
       font-size: 10.5pt; line-height: 1.6; color: #212529; }
h1 { font-size: 19pt; border-bottom: 2px solid #343a40; padding-bottom: 4px; }
h2 { font-size: 14.5pt; border-bottom: 1px solid #ced4da; padding-bottom: 3px; margin-top: 22px; page-break-after: avoid; }
h3 { font-size: 12pt; margin-top: 16px; page-break-after: avoid; }
table { border-collapse: collapse; margin: 8px 0; font-size: 9.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #adb5bd; padding: 3px 7px; vertical-align: top; }
th { background: #f1f3f5; }
pre { background: #f8f9fa; border: 1px solid #dee2e6; padding: 7px 9px; font-size: 8.8pt; line-height: 1.4;
      white-space: pre-wrap; page-break-inside: avoid; }
code { font-family: "JetBrains Mono","DejaVu Sans Mono",monospace; background: #f1f3f5; padding: 0 3px; font-size: 9pt; }
pre code { background: none; padding: 0; }
blockquote { border-left: 4px solid #adb5bd; margin: 8px 0; padding: 2px 10px; color: #495057; background: #f8f9fa; }
img { max-width: 100%; display: block; margin: 8px auto; page-break-inside: avoid; }
hr { border: none; border-top: 1px solid #dee2e6; margin: 16px 0; }
"""


def inline(s, base):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", lambda m: f"<code>{m.group(1)}</code>", s)
    s = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)",
               lambda m: f'<img alt="{m.group(1)}" src="file://{os.path.abspath(os.path.join(base, m.group(2)))}">', s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    return s


def convert(md, base):
    lines = md.split("\n")
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = i + 1
            buf = []
            while j < len(lines) and not lines[j].startswith("```"):
                buf.append(lines[j])
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(buf)) + "</code></pre>")
            i = j + 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)", ln)
        if m:
            n = len(m.group(1))
            out.append(f"<h{n}>{inline(m.group(2), base)}</h{n}>")
            i += 1
            continue
        if ln.strip() == "---":
            out.append("<hr>")
            i += 1
            continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
            body = [r for r in cells[2:]] if len(cells) > 1 and re.match(r"^[\s:|-]+$", rows[1]) else cells[1:]
            t = "<table><tr>" + "".join(f"<th>{inline(c, base)}</th>" for c in cells[0]) + "</tr>"
            for r in body:
                t += "<tr>" + "".join(f"<td>{inline(c, base)}</td>" for c in r) + "</tr>"
            out.append(t + "</table>")
            continue
        if ln.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].startswith(">"):
                buf.append(inline(lines[i].lstrip("> ").rstrip(), base))
                i += 1
            out.append("<blockquote>" + "<br>".join(buf) + "</blockquote>")
            continue
        m = re.match(r"^(\s*)([*-]|\d+\.)\s+(.*)", ln)
        if m:
            ordered = m.group(2)[0].isdigit()
            tag = "ol" if ordered else "ul"
            items = []
            while i < len(lines):
                m2 = re.match(r"^(\s*)([*-]|\d+\.)\s+(.*)", lines[i])
                if m2:
                    items.append(m2.group(3))
                elif lines[i].startswith("  ") and lines[i].strip() and items:
                    items[-1] += "\n" + lines[i].strip()
                else:
                    break
                i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x, base)}</li>" for x in items) + f"</{tag}>")
            continue
        if not ln.strip():
            i += 1
            continue
        buf = []
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|```|\||>|\s*([*-]|\d+\.)\s)", lines[i]) \
                and lines[i].strip() != "---":
            buf.append(lines[i].strip())
            i += 1
        out.append("<p>" + inline(" ".join(buf), base) + "</p>")
    return "\n".join(out)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    base = os.path.dirname(os.path.abspath(src))
    with open(src, encoding="utf-8") as f:
        body = convert(f.read(), base)
    doc = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        sys.exit("需要 Chrome/Chromium")
    with tempfile.TemporaryDirectory() as tmp:
        page = os.path.join(tmp, "doc.html")
        with open(page, "w", encoding="utf-8") as f:
            f.write(doc)
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--allow-file-access-from-files", f"--user-data-dir={tmp}/profile",
                        f"--print-to-pdf={os.path.abspath(dst)}", "file://" + page],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    print("PDF ->", dst)


if __name__ == "__main__":
    main()
