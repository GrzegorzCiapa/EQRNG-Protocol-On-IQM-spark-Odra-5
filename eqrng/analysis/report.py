"""Tabele LaTeX (styl pracy), wykresy PDF, headline.json, archiwum danych."""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .nist_tests import ALPHA, IMPLEMENTED, SKIPPED  # noqa: E402

LATEX_PREAMBLE_NOTE = ("% Wymaga: \\usepackage[table]{xcolor} oraz \\definecolor{tabnaglowek}{gray}{0.85}\n"
                       "% Wygenerowane automatycznie z danych pomiarowych – nie edytować ręcznie.\n")

ROLE_LABELS = {"parzystosc": "parzystość", "sterujacy": "sterujący"}


def role_label(s: str) -> str:
    return ROLE_LABELS.get(s, s)


# Formatowanie liczb ---------------------------------------------------------------

def fnum(x, digits: int = 4) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}".replace(",", "\\,")
    return f"{x:.{digits}f}".replace(".", "{,}")


def fpct(x, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{100 * x:.{digits}f}".replace(".", "{,}") + "\\,\\%"


def fci(d: dict, digits: int = 4, pct: bool = False) -> str:
    if not d or d.get("n", 1) == 0 or d.get("p") is None or (isinstance(d.get("p"), float) and math.isnan(d["p"])):
        return "--"
    f = (lambda v: fpct(v, digits - 2)) if pct else (lambda v: fnum(v, digits))
    return f"{f(d['p'])} [{f(d['lo'])}; {f(d['hi'])}]"


def fp(p) -> str:
    if p is None:
        return "--"
    if p < 1e-4:
        m, e = f"{p:.2e}".split("e")
        return f"${m.replace('.', '{,}')}\\cdot 10^{{{int(e)}}}$"
    return fnum(p, 4)


def tex_escape(s: str) -> str:
    return (str(s).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%")
            .replace("&", "\\&").replace("#", "\\#"))


def latex_table(caption: str, label: str, header: list[str], rows: list[list[str]], colspec: str | None = None,
                note: str | None = None, size: str = "\\small") -> str:
    ncol = len(header)
    colspec = colspec or ("|l|" + "c|" * (ncol - 1))
    lines = [LATEX_PREAMBLE_NOTE.rstrip(), "\\begin{table}[htbp]", "\\centering", size,
             f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\begin{{tabular}}{{{colspec}}}", "\\hline",
             "\\rowcolor{tabnaglowek} " + " & ".join(header) + " \\\\ \\hline"]
    for r in rows:
        lines.append(" & ".join(r) + " \\\\ \\hline")
    lines.append("\\end{tabular}")
    if note:
        lines.append(f"\\par\\smallskip{{\\footnotesize {note}}}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


# headline.json ----------------------------------------------------------------------

class Headline:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, key: str, value, unit: str, source_file: str, function: str, description: str = "") -> None:
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        self.items.append({"key": key, "value": value, "unit": unit, "description": description,
                           "source": {"file": source_file, "function": function}})

    def write(self, path: Path, meta: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
        campaigns = existing.get("campaigns", {})
        campaigns[meta["campaign"]] = {"meta": meta, "values": self.items}
        doc = {"note": "Wszystkie liczby wyliczone z zapisanych danych pomiarowych przez run_analysis.py.",
               "campaigns": campaigns}
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")


# Tabele ------------------------------------------------------------------------------

def tests_note() -> str:
    skipped = "; ".join(f"{k}: {v}" for k, v in SKIPPED.items())
    return (f"Wybrane testy oparte na NIST SP 800-22, $\\alpha = 0{{,}}01$. Zaimplementowane: "
            f"{tex_escape(', '.join(IMPLEMENTED))}. Pominięte: {tex_escape(skipped)}. "
            "„poza zakresem” – warunek stosowalności niespełniony, nie liczony do zaliczonych.")


def battery_table(batteries: dict[str, list[dict]], caption: str, label: str) -> str:
    names = list(batteries)
    labels: list[str] = []
    test_of: dict[str, str] = {}
    grouped = {"Random Excursions Variant", "Random Excursions"}
    order_tests = []
    for nm in names:
        for e in batteries[nm]:
            if e["test"] not in order_tests:
                order_tests.append(e["test"])
            if e["test"] in grouped:
                continue
            for lab in e["ps"]:
                if lab not in labels:
                    labels.append(lab)
                    test_of[lab] = e["test"]
    rows = []
    for t in order_tests:
        if t in grouped:
            cells = []
            for nm in names:
                e = next((x for x in batteries[nm] if x["test"] == t), None)
                if e is None or not e["applicable"]:
                    cells.append("poza zakresem")
                else:
                    ps = list(e["ps"].values())
                    cells.append(f"min {fp(min(ps))}; {sum(p < ALPHA for p in ps)}/{len(ps)} $<\\alpha$")
            rows.append([tex_escape(t)] + cells)
            continue
        labs = [lab for lab in labels if test_of[lab] == t]
        if not labs:
            labs = [None]
        for lab in labs:
            cells = []
            for nm in names:
                e = next((x for x in batteries[nm] if x["test"] == t), None)
                if e is None or not e["applicable"] or lab is None or lab not in e["ps"]:
                    cells.append("poza zakresem")
                else:
                    p = e["ps"][lab]
                    s = fp(p)
                    cells.append(f"\\textbf{{{s}}}" if p < ALPHA else s)
            rows.append([tex_escape(lab or t)] + cells)
    head = ["Test"] + [tex_escape(n) for n in names]
    return latex_table(caption, label, head, rows, "|l|" + "c|" * len(names),
                       note=tests_note() + " Pogrubione: $p < 0{,}01$.", size="\\scriptsize")


# Wykresy -------------------------------------------------------------------------------

def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return path.name


def plot_bias_per_qubit(pooled: dict, path: Path, title: str) -> str:
    qubits = list(pooled)
    x = np.arange(len(qubits))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    series = [("H", "kontrola H", "o"), ("EQ_all", "EQ – wszystkie strzały", "s"),
              ("EQ_accepted", "EQ – przyjęte", "D"), ("pred", "przewidywanie z odczytu", "^")]
    for j, (key, lab, mk) in enumerate(series):
        ys = [pooled[q][key]["p"] for q in qubits]
        lo = [pooled[q][key]["p"] - pooled[q][key]["lo"] for q in qubits]
        hi = [pooled[q][key]["hi"] - pooled[q][key]["p"] for q in qubits]
        ax.errorbar(x + (j - 1.5) * 0.12, np.array(ys) * 100, yerr=np.array([lo, hi]) * 100, fmt=mk, capsize=3,
                    label=lab)
    ax.axhline(50, color="k", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(qubits)
    ax.set_xlabel("Kubit fizyczny")
    ax.set_ylabel("Udział jedynek [%]")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_confusion(rep: dict, path: Path) -> str:
    conf = np.array(rep["confusion"])
    n = len(rep["active"])
    labs = [format(k, f"0{n}b")[::-1] for k in range(2 ** n)]
    w = max(6.4, 1.0 + 0.45 * 2 ** n)
    h = max(4.8, 0.8 + 0.4 * 2 ** n)
    fig, ax = plt.subplots(figsize=(w, h))
    im = ax.imshow(conf, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(2 ** n))
    ax.set_yticks(range(2 ** n))
    ax.set_xticklabels(labs, rotation=90, fontsize=7)
    ax.set_yticklabels(labs, fontsize=7)
    ax.set_xlabel("Stan zmierzony (" + ",".join(rep["active"]) + ")")
    ax.set_ylabel("Stan przygotowany")
    ax.set_title(f"Macierz błędów odczytu P(zmierzony | przygotowany), {rep['config']}", fontsize=10, pad=8)
    fig.colorbar(im, ax=ax, label="Prawdopodobieństwo [–]")
    return _save(fig, path)


def plot_qb5_trace(trace: dict, path: Path) -> str:
    panels = [("by_physical_qubit_as_control", "wg kubitu fizycznego (sterujący)"),
              ("by_circuit_role", "wg roli w obwodzie"),
              ("by_cnot_position", "wg pozycji w kolejności CNOT"),
              ("by_random_role_stream", "wg losowej roli (przyjęte słowa)")]
    panels = [(k, t) for k, t in panels if trace.get(k)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (key, title) in zip(axes, panels):
        d = trace[key]
        names = list(d)
        disp_names = [role_label(k) for k in names]
        vals = [(0.5 - d[k]["p"]) * 100 for k in names]
        err = [[(d[k]["hi"] - d[k]["p"]) * 100 for k in names], [(d[k]["p"] - d[k]["lo"]) * 100 for k in names]]
        ax.bar(range(len(names)), vals, yerr=err, capsize=3, color="tab:blue")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(disp_names, rotation=30, ha="right", fontsize=8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Niedobór jedynek 50% − udział [p.p.]")
    return _save(fig, path)


def plot_qber(reports: list[dict], path: Path) -> str:
    ids = []
    for r in reports:
        order = r.get("description", {}).get("cnot_order", [])
        short = "→".join(q.replace("QB", "") for q in order)
        ids.append(f"{r['config']} ({short})" if short else r["config"])
    obs = [r["qber"]["observed"]["p"] * 100 for r in reports]
    err = [[(r["qber"]["observed"]["p"] - r["qber"]["observed"]["lo"]) * 100 for r in reports],
           [(r["qber"]["observed"]["hi"] - r["qber"]["observed"]["p"]) * 100 for r in reports]]
    ro = [r["qber"]["model_readout_odd"] * 100 for r in reports]
    tot = [(r["qber"]["model_total"] * 100) if r["qber"]["model_total"] is not None else np.nan for r in reports]
    x = np.arange(len(ids))
    fig, ax = plt.subplots(figsize=(max(6.5, 0.7 * len(ids) + 2), 4.2))
    ax.errorbar(x, obs, yerr=err, fmt="o", capsize=3, label="zmierzony QBER")
    ax.plot(x, ro, "s", mfc="none", label="model: sam odczyt")
    ax.plot(x, tot, "^", mfc="none", label=r"model: odczyt + $\sum\varepsilon_{\mathrm{CZ}}$")
    ax.set_xticks(x)
    ax.set_xticklabels(ids, rotation=35, ha="right", fontsize=8)
    ax.set_xlabel("Konfiguracja (kolejność kubitów sterujących QB w CNOT)")
    ax.set_ylabel("QBER (słowa nieparzyste) [%]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_histogram(labels: list[str], counts: np.ndarray, ideal: np.ndarray, path: Path, title: str) -> str:
    N = counts.sum()
    fig, ax = plt.subplots(figsize=(max(6, 0.35 * len(labels) + 2), 4))
    even = [lab.count("1") % 2 == 0 for lab in labels]
    ax.bar(range(len(labels)), counts / N * 100, color=["tab:green" if e else "tab:red" for e in even])
    ax.plot(range(len(labels)), ideal * 100, "k_", ms=14, label="ideał")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_xlabel("Słowo (bity kubitów używanych rosnąco wg numeru fizycznego)")
    ax.set_ylabel("Udział strzałów [%]")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def plot_batch_times(timing: dict, path: Path) -> str:
    bt = timing.get("batch_times", [])
    x = [b["batch_index"] for b in bt]
    fig, ax = plt.subplots(figsize=(max(6, 0.12 * len(x) + 3), 4))
    ax.plot(x, [b["submit_to_result_s"] for b in bt], "o-", ms=3, label="wysłanie → wynik")
    ax.plot(x, [b["queue_s"] if b["queue_s"] is not None else np.nan for b in bt], "s", ms=3,
            label="wysłanie → RUNNING")
    ax.plot(x, [b["server_execution_s"] if b["server_execution_s"] is not None else np.nan for b in bt], "^", ms=3,
            label="wykonanie (serwer)")
    ax.set_xlabel("Numer paczki")
    ax.set_ylabel("Czas [s]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_autocorr(serial: dict, path: Path) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    ax = axes[0]
    names = list(serial.get("acf", {}))
    w = 0.8 / max(len(names), 1)
    for j, nm in enumerate(names):
        a = serial["acf"][nm]
        k = np.arange(1, len(a["values"]) + 1)
        ax.bar(k + (j - len(names) / 2) * w, a["values"], w, label=nm)
    if names:
        band = max(serial["acf"][nm]["band_95"] for nm in names)
        ax.axhline(band, color="r", ls="--", lw=1, label="przedział 95%")
        ax.axhline(-band, color="r", ls="--", lw=1)
    ax.set_xlabel("Opóźnienie [bity]")
    ax.set_ylabel("Autokorelacja [–]")
    ax.legend(fontsize=7, ncol=3)
    ax = axes[1]
    cc = serial.get("ccf_S_pub_S_priv_1")
    if cc:
        ax.bar(cc["lags"], cc["values"], 0.8, color="tab:green", label="S_pub – S_priv_1")
        ax.axhline(cc["band_95"], color="r", ls="--", lw=1, label="przedział 95%")
        ax.axhline(-cc["band_95"], color="r", ls="--", lw=1)
        ax.legend(fontsize=8)
    ax.set_xlabel("Opóźnienie [bity]")
    ax.set_ylabel("Korelacja wzajemna [–]")
    return _save(fig, path)


# Archiwum dla promotora -------------------------------------------------------------------

def make_data_archive(paths: list[Path], out_zip: Path, base: Path) -> dict:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for root in paths:
            for p in sorted(root.rglob("*")):
                if p.is_file() and not p.name.endswith((".env", ".tmp")) and "secrets" not in p.parts:
                    z.write(p, p.relative_to(base))
                    n += 1
    h = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    (out_zip.parent / (out_zip.name + ".sha256")).write_text(f"{h}  {out_zip.name}\n", encoding="utf-8")
    return {"zip": str(out_zip), "files": n, "sha256": h}
