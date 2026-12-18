"""Build results/index.html: one page with every table and figure in results/.

Images and the large CSV files are linked, not embedded, so keep index.html inside results/
(open it from there or copy the whole folder). Re-run after scripts/organize_results.py.

Usage: python scripts/build_results_html.py
"""

import html
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MAX_INLINE_ROWS = 40

GROUPS = [
    ("01_segmentation_baselines", "Segmentacja bazowa", "Notebooki 02, 03, 08. 2D U-Net, Attention U-Net, nnU-Net i 3D U-Net."),
    ("02_modality_synthesis_t1ce", "Synteza T1CE", "Notebooki 04, 05, 11, 12. U-Net, pix2pix, diffusion i ResViT generują T1CE z trzech pozostałych sekwencji."),
    ("03_uncertainty_and_3d", "Niepewność i 3D", "Notebooki 06, 07. Analiza niepewności i wizualizacje wolumenów."),
    ("04_rare_classes_and_transplant", "Rzadkie klasy i przeszczep guza", "Notebooki 09, 10. Syntetyczne rzadkie klasy i tumour transplant."),
    ("05_missing_modality", "Brakująca modalność (główny eksperyment)", "Notebooki 13 i 14. Czy opłaca się generować brakującą sekwencję, czy lepiej uczyć model od razu na trzech?"),
]
MODALITIES = ["T1CE", "FLAIR", "T1", "T2", "T1CE_notebook13"]

CSS = """
:root{--bg:#fff;--fg:#1c1c1a;--mut:#6b6b66;--line:#e3e3de;--card:#f7f7f4;--acc:#2a78d6}
@media (prefers-color-scheme:dark){:root{--bg:#171715;--fg:#ecece8;--mut:#9a9a94;--line:#33332f;--card:#201f1d;--acc:#6aa7ee}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,Segoe UI,Roboto,sans-serif}
header,main{max-width:1180px;margin:0 auto;padding:0 20px}header{padding-top:36px}
h1{font-size:28px;margin:0 0 6px}h2{font-size:22px;margin:44px 0 6px;padding-top:14px;border-top:1px solid var(--line)}
h3{font-size:17px;margin:28px 0 8px}h4{font-size:14px;margin:18px 0 6px;color:var(--mut);font-weight:600}
p.lead{color:var(--mut);margin:0 0 12px;max-width:80ch}nav{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0 6px;position:sticky;top:0;background:var(--bg);padding:8px 0;z-index:3}
nav a{padding:5px 12px;border:1px solid var(--line);border-radius:999px;color:var(--fg);text-decoration:none;font-size:13px}nav a:hover{border-color:var(--acc);color:var(--acc)}
a{color:var(--acc)}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px}
figure img{width:100%;height:auto;display:block;border-radius:4px;background:#fff}figcaption{font-size:12px;color:var(--mut);margin-top:6px;word-break:break-all}
figure.wide{grid-column:1/-1}.tablewrap{overflow-x:auto;margin:6px 0 12px}
table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}th,td{padding:4px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{font-weight:600;color:var(--mut);position:sticky;top:0;background:var(--bg)}td:first-child,th:first-child,td.l,th.l{text-align:left}
details{margin:8px 0}summary{cursor:pointer;color:var(--mut);font-size:13px}.note{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin:12px 0;font-size:14px}
.badge{display:inline-block;margin-left:4px;padding:0 6px;border:1px solid var(--line);border-radius:999px;color:var(--mut);font-size:11px}ul.files{margin:4px 0 10px;padding-left:20px;font-size:13px;color:var(--mut)}.small{font-size:12px;color:var(--mut)}
"""


def esc(x) -> str:
    return html.escape(str(x))


def rel(p: Path) -> str:
    return p.relative_to(RES).as_posix()


def fmt(v) -> str:
    if isinstance(v, float):
        s = f"{v:.3f}"
        return s[1:] if s == "-0.000" else s
    return esc(v)


def df_table(df: pd.DataFrame, shade=None) -> str:
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c, v in r.items():
            style = shade(c, v) if shade else ""
            cells.append(f"<td{style}>{fmt(v)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def csv_block(path: Path) -> str:
    df = pd.read_csv(path)
    link = f'<a href="{rel(path)}">{esc(path.name)}</a>'
    info = f"{len(df)} wierszy × {len(df.columns)} kolumn"
    if len(df) <= MAX_INLINE_ROWS:
        return f"<h4>{link} <span class='small'>({info})</span></h4>{df_table(df)}"
    return f"<details><summary>{link}: {info}, tylko do pobrania</summary><div class='small'>Podgląd pierwszych 8 wierszy</div>{df_table(df.head(8))}</details>"


REDRAWN_PREFIXES = ("baselines_", "pipeline_", "diffusion11_t1ce_curves", "resvit12_t1ce_curves", "synth09_gan_curves",
                    "synth09_training_curves", "synth09_test_dice", "transplant10_training_curves", "transplant10_test_dice",
                    "modalnosci_")
REDRAWN_SUFFIXES = ("_training_curves.png", "_test_dice.png", "segsynth14_summary.png")


def is_redrawn(name: str) -> bool:
    return name.startswith(REDRAWN_PREFIXES) or name.endswith(REDRAWN_SUFFIXES)


def figures(paths) -> str:
    out = []
    for p in paths:
        cls = ' class="wide"' if any(k in p.name for k in ("examples", "training_curves", "test_dice", "summary")) else ""
        badge = "" if is_redrawn(p.name) else ' <span class="badge">stary styl: wymaga ponownego uruchomienia notebooka</span>'
        out.append(f'<figure{cls}><a href="{rel(p)}"><img loading="lazy" src="{rel(p)}" alt="{esc(p.stem)}"></a><figcaption>{esc(p.name)}{badge}</figcaption></figure>')
    return f'<div class="grid">{"".join(out)}</div>'


def folder_content(folder: Path) -> str:
    figs = sorted((folder / "figures").glob("*.png")) if (folder / "figures").exists() else []
    other = sorted((folder / "figures").glob("*.html")) if (folder / "figures").exists() else []
    csvs = sorted((folder / "tables").glob("*.csv")) if (folder / "tables").exists() else []
    parts = []
    if figs:
        parts.append(figures(figs))
    if other:
        parts.append("<h4>Interaktywne wizualizacje 3D</h4><ul class='files'>" + "".join(f'<li><a href="{rel(p)}">{esc(p.name)}</a></li>' for p in other) + "</ul>")
    parts.extend(csv_block(c) for c in csvs)
    return "".join(parts)


def shade_summary(col: str, v) -> str:
    if not isinstance(v, float):
        return ""
    if col == "gap R-M":
        a = min(abs(v) / 0.4, 1) * 0.75
        return f' style="background:rgba(214,60,50,{a:.2f})"'
    if col.endswith("- M"):
        a = min(abs(v) / 0.1, 1) * 0.75
        rgb = "42,120,214" if v > 0 else "235,104,52"
        return f' style="background:rgba({rgb},{a:.2f})"'
    return ""


def missing_modality_section() -> str:
    base = RES / "05_missing_modality"
    parts = []
    summ = base / "summary_all_modalities" / "tables" / "segsynth14_summary.csv"
    if summ.exists():
        s = pd.read_csv(summ)
        s["missing"] = pd.Categorical(s["missing"], ["T1CE", "FLAIR", "T1", "T2"], ordered=True)
        s["region"] = pd.Categorical(s["region"], ["WT", "TC", "ET", "RC"], ordered=True)
        s = s.sort_values(["missing", "region"]).reset_index(drop=True)
        s["region"] = s["region"].astype(str)
        s["missing"] = s["missing"].astype(str)
        parts.append("<h3>Zestawienie wszystkich modalności</h3>")
        parts.append(
            "<p class='lead'>Dice na zbiorze testowym (pacjenci, u których region występuje). <b>R</b>: cztery prawdziwe sekwencje. <b>M</b>: trzy sekwencje, bez brakującej. "
            "<b>gap R-M</b>: ile Dice traci się bez modalności (czerwień). <b>S … − M</b>: czy segmenter z syntetyczną modalnością jest lepszy (niebieski) czy gorszy (pomarańczowy) od M.</p>"
        )
        parts.append(df_table(s, shade_summary))
        parts.append(
            "<div class='note'><b>Wniosek.</b> Zwykle nie opłaca się generować brakującej sekwencji. Przy T1CE synteza <b>pogarsza</b> TC i ET (od −0,01 do −0,10 Dice). "
            "Przy FLAIR pomaga tylko w WT (około +0,03). Przy T1 i T2 różnice mieszczą się w granicach szumu. "
            "<br><span class='small'>To 2 ziarna losowe i niewielu pacjentów z ET (151) i RC (157). Różnic rzędu 0,01 nie testowano pod kątem istotności.</span></div>"
        )
        fig = base / "summary_all_modalities" / "segsynth14_summary.png"
        if fig.exists():
            parts.append(figures([fig]))
    for m in MODALITIES:
        folder = base / m
        if not folder.exists():
            continue
        title = {"T1CE_notebook13": "T1CE, notebook 13 (starszy bieg, ResViT 10 epok)"}.get(m, f"Brakuje {m}")
        parts.append(f"<h3 id='mm-{m.lower()}'>{esc(title)}</h3>")
        parts.append(folder_content(folder))
    return "".join(parts)


def build() -> str:
    nav = "".join(f'<a href="#{g}">{esc(t)}</a>' for g, t, _ in GROUPS) + '<a href="#thesis_figures">Rysunki do pracy</a>'
    body = []
    for g, title, desc in GROUPS:
        folder = RES / g
        if not folder.exists():
            continue
        body.append(f"<h2 id='{g}'>{esc(title)}</h2><p class='lead'>{esc(desc)}</p>")
        body.append(missing_modality_section() if g == "05_missing_modality" else folder_content(folder))
    tf = RES / "thesis_figures"
    if tf.exists():
        items = sorted(tf.glob("*.png"))
        pdfs = "".join(f'<li><a href="{rel(p)}">{esc(p.name)}</a></li>' for p in sorted(tf.glob("*.pdf")))
        body.append("<h2 id='thesis_figures'>Rysunki do pracy</h2><p class='lead'>Przykładowy przekrój osiowy w czterech sekwencjach (T1, T1CE, T2, FLAIR). Wersje PDF do LaTeX-a poniżej.</p>")
        body.append(figures(items) + f"<ul class='files'>{pdfs}</ul>")
    n = sum(1 for p in RES.rglob("*") if p.is_file())
    return (
        "<!doctype html><html lang='pl'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>BraTS: wyniki</title><style>{CSS}</style></head><body><header><h1>BraTS 2024: wyniki eksperymentów</h1>"
        f"<p class='lead'>Segmentacja guzów glejowych i brakująca modalność. {n} plików w <code>results/</code>. Strona jest generowana skryptem <code>scripts/build_results_html.py</code>.</p>"
        "<div class='note'><b>Protokół.</b> Dice i HD95 liczone są wszędzie tak samo: po pacjentach, na całych wolumenach testowych, dla regionów WT, TC, ET i RC "
        "(konwencja BraTS dla pustych masek). Tabele podają średnią po pacjentach, u których region występuje w masie referencyjnej. "
        "Szczegóły i różnice w budżecie treningu: <a href='../docs/evaluation_protocol.md'>docs/evaluation_protocol.md</a>.</div>"
        f"<nav>{nav}</nav></header><main>{''.join(body)}</main></body></html>"
    )


if __name__ == "__main__":
    out = RES / "index.html"
    out.write_text(build(), encoding="utf-8")
    print("written", out, f"{out.stat().st_size / 1024:.0f} kB")
