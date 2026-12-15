"""Console + HTML reporting.

Each step creates a StepReport: everything it prints is also recorded, result tables are
saved as CSV, figures as PNG, and a JSON summary goes to outputs/metrics/.
build_html() stitches the summaries into outputs/report.html.
"""
from __future__ import annotations

import base64
import html
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import plots


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


class StepReport:
    def __init__(self, step_id: str, title: str, slides: str = "", lab: str = ""):
        C.ensure_dirs()
        plots.setup()
        self.step_id = step_id
        self.t0 = time.time()
        self.data = {"step": step_id, "title": title, "slides": slides, "lab": lab,
                     "lines": [], "figures": [], "tables": [], "metrics": {}}
        bar = "=" * 78
        print(f"\n{bar}\n{step_id.upper()}  {title}")
        if slides or lab:
            print(f"(slides {slides}{' | ' + lab if lab else ''})")
        print(bar)

    def say(self, text: str = "") -> None:
        print(text)
        self.data["lines"].append(text)

    def table(self, df: pd.DataFrame, name: str, caption: str, show: bool = True,
              float_fmt: str = "{:.4f}", index: bool = True, max_rows: int = 40) -> None:
        path = C.TABLE_DIR / f"{self.step_id}_{name}.csv"
        df.to_csv(path, index=index)
        if show:
            print(f"\n[{caption}]")
            with pd.option_context("display.width", 160, "display.max_columns", 30):
                print(df.head(max_rows).to_string(index=index, float_format=float_fmt.format))
        self.data["tables"].append({"file": path.name, "caption": caption, "index": index,
                                    "float_fmt": float_fmt, "max_rows": max_rows})

    def figure(self, fig, name: str, caption: str) -> None:
        path = plots.save(fig, f"{self.step_id}_{name}")
        print(f"[figure] {path.relative_to(C.ROOT) if C.ROOT in path.parents else path}")
        self.data["figures"].append({"file": path.name, "caption": caption})

    def metric(self, **values) -> None:
        self.data["metrics"].update(values)

    def done(self) -> dict:
        self.data["seconds"] = round(time.time() - self.t0, 1)
        with open(C.METRIC_DIR / f"{self.step_id}.json", "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, default=_jsonable, ensure_ascii=False)
        print(f"-- {self.step_id} finished in {self.data['seconds']} s")
        return self.data


def load_metrics(step_id: str) -> dict:
    path = C.METRIC_DIR / f"{step_id}.json"
    if not path.exists():
        raise SystemExit(f"{path.name} not found: run the earlier steps first (python run_all.py).")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- HTML report
_CSS = """
:root{--bg:#f9f9f7;--card:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e1e0d9;--accent:#2a78d6}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:0 0 2px}
.sub{color:var(--ink2);margin:0 0 24px}.tag{color:var(--muted);font-size:13px;margin:0 0 14px}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px 22px;margin:18px 0}
pre{white-space:pre-wrap;background:#f3f2ef;border-radius:8px;padding:12px 14px;font-size:12.5px;
line-height:1.45;overflow-x:auto;margin:10px 0}
figure{margin:16px 0}figure img{max-width:100%;height:auto;border-radius:6px}
figcaption{color:var(--ink2);font-size:13px;margin-top:6px}
.tbl{overflow-x:auto;margin:12px 0}.tbl p{color:var(--ink2);font-size:13px;margin:0 0 6px}
table{border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{padding:4px 10px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}thead th{color:var(--ink2);font-weight:600}
nav a{color:var(--accent);text-decoration:none;margin-right:12px;font-size:13px;white-space:nowrap}
"""


def _table_html(spec: dict) -> str:
    path = C.TABLE_DIR / spec["file"]
    if not path.exists():
        return ""
    df = pd.read_csv(path, index_col=0 if spec.get("index", True) else None)
    fmt = spec.get("float_fmt", "{:.4f}")
    body = df.head(spec.get("max_rows", 40)).to_html(
        float_format=lambda v: fmt.format(v), border=0, na_rep="–")
    return f'<div class="tbl"><p>{html.escape(spec["caption"])}</p>{body}</div>'


def _figure_html(spec: dict) -> str:
    path = C.FIG_DIR / spec["file"]
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f'<figure><img alt="{html.escape(spec["caption"])}" src="data:image/png;base64,{b64}">'
            f'<figcaption>{html.escape(spec["caption"])}</figcaption></figure>')


def build_html(path: Path | None = None) -> Path:
    path = path or (C.OUT_DIR / "report.html")
    steps = []
    for f in sorted(C.METRIC_DIR.glob("s*.json")):
        with open(f, encoding="utf-8") as fh:
            steps.append(json.load(fh))
    nav = " ".join(f'<a href="#{s["step"]}">{html.escape(s["step"])}</a>' for s in steps)
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>IDS Case Study Report</title><style>{_CSS}</style></head><body><main>",
             "<h1>IDS Case Study — run report</h1>",
             f"<p class='sub'>AIC211 Chapter 9 · NSL-KDD · generated {time.strftime('%Y-%m-%d %H:%M')}</p>",
             f"<nav>{nav}</nav>"]
    for s in steps:
        tag = " · ".join(x for x in (f"slides {s['slides']}" if s.get("slides") else "", s.get("lab", "")) if x)
        parts.append(f"<section id='{s['step']}'><h2>{html.escape(s['step'].upper())} — "
                     f"{html.escape(s['title'])}</h2><p class='tag'>{html.escape(tag)} · {s.get('seconds', '?')} s</p>")
        if s["lines"]:
            parts.append("<pre>" + html.escape("\n".join(s["lines"])) + "</pre>")
        parts.extend(_figure_html(fg) for fg in s["figures"])
        parts.extend(_table_html(tb) for tb in s["tables"])
        parts.append("</section>")
    parts.append("</main></body></html>")
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
