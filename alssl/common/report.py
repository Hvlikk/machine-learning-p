"""Tabele i wykresy z zapisanych wyników - bez ponownego liczenia (7.3)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DATASETS
from .data import load_embeddings, preprocess
from .metrics import labels_to_reach, normalized_auc
from .stats import friedman, holm, paired_wilcoxon

# paleta domyślna (sprawdzona pod kątem daltonizmu); wybór losowy zawsze szary
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

GROUPS = {
    "Niepewność": ["least_confidence", "margin", "entropy"],
    "Różnorodność / reprezentatywność": ["coreset", "typiclust"],
    "Łączące i autorska": ["density", "badge", "typimargin"],
}
LABELS = {
    "random": "losowy", "least_confidence": "least conf.", "margin": "margin",
    "entropy": "entropia", "coreset": "core-set", "typiclust": "TypiClust",
    "density": "gęstościowa", "badge": "BADGE", "typimargin": "TypiMargin (autorska)",
}


def _load(folder, key):
    runs = {}
    for path in sorted(folder.glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        runs.setdefault(r[key], {})[r["seed"]] = r
    return runs


def _auc_table(dataset, cfg):
    runs = _load(Path(cfg.results_dir) / dataset / "al", "strategy")
    table = {}
    for s, by_seed in runs.items():
        table[s] = {seed: normalized_auc([h["n"] for h in r["history"]],
                                         [h["accuracy"] for h in r["history"]])
                    for seed, r in by_seed.items()}
    return runs, table


def best_al_strategy(dataset, cfg):
    """Najlepsza strategia (poza losową i autorską) wg średniego AUC."""
    _, auc = _auc_table(dataset, cfg)
    names = [s for s in auc if s not in ("random", "typimargin")]
    return max(names, key=lambda s: np.mean(list(auc[s].values()))) if names else None


def _pm(values, scale=100):
    v = np.asarray(values, float) * scale
    return f"{v.mean():.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:.2f}"


def _md(df):
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows]) + "\n"


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=8)


def _band(ax, x, values, color, label, **kw):
    mean, std = values.mean(0), values.std(0)
    ax.plot(x, mean, color=color, linewidth=2, label=label, **kw)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)


def _curves(runs, key="accuracy"):
    out = {}
    for name, by_seed in runs.items():
        seeds = sorted(by_seed)
        x = np.array([h["n"] for h in by_seed[seeds[0]]["history"]])
        out[name] = (x, np.array([[h[key] for h in by_seed[s]["history"]] for s in seeds]))
    return out


def _save(fig, out, name):
    fig.savefig(out / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_al(runs, upper, out):
    for key, title, fname in (("accuracy", "Dokładność na teście [%]", "al_krzywe_accuracy.png"),
                              ("macro_f1", "Macro-F1 na teście [%]", "al_krzywe_f1.png"),
                              ("coverage", "Średnia odległość puli do L", "al_pokrycie.png")):
        curves = _curves(runs, key)
        scale = 1 if key == "coverage" else 100
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
        for ax, (group, names) in zip(axes, GROUPS.items()):
            _style(ax)
            if "random" in curves:
                x, v = curves["random"]
                _band(ax, x, v * scale, GRAY, LABELS["random"])
            for name, color in zip(names, (BLUE, ORANGE, AQUA)):
                if name in curves:
                    x, v = curves[name]
                    _band(ax, x, v * scale, color, LABELS[name])
            if key != "coverage":
                ax.axhline(upper[key] * 100, color=INK, linewidth=1, linestyle=(0, (4, 3)),
                           label="pełne etykiety")
            ax.set_title(group, fontsize=10, color=INK)
            ax.set_xlabel("liczba etykiet", fontsize=9, color=MUTED)
            ax.legend(frameon=False, fontsize=8, loc="upper right" if key == "coverage" else "lower right")
        axes[0].set_ylabel(title, fontsize=9, color=MUTED)
        _save(fig, out, fname)


def _plot_auc(auc, out):
    names = sorted(auc, key=lambda s: np.mean(list(auc[s].values())))
    means = [100 * np.mean(list(auc[s].values())) for s in names]
    stds = [100 * np.std(list(auc[s].values()), ddof=1) if len(auc[s]) > 1 else 0 for s in names]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(names) + 1))
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    pos = np.arange(len(names))
    # punkty zamiast słupków: oś nie zaczyna się od zera
    ax.errorbar(means, pos, xerr=stds, fmt="none", ecolor="#bbbbbb", linewidth=2)
    colors = [GRAY if s == "random" else ORANGE if s == "typimargin" else BLUE for s in names]
    ax.scatter(means, pos, s=70, c=colors, zorder=3)
    for m, sd, p in zip(means, stds, pos):
        ax.annotate(f"{m:.2f}", (m + sd, p), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_yticks(pos, [LABELS[s] for s in names])
    ax.margins(x=0.12)
    ax.set_xlabel("znormalizowane AUC dokładności [%] (średnia ± odch. std.)",
                  fontsize=9, color=MUTED)
    _save(fig, out, "al_auc.png")


def _plot_ssl(ssl, out):
    curves = _curves(ssl)
    panels = {"Losowy zbiór L": ""}
    panels.update({f"L wybrany przez {LABELS[s]}": f"{s}+" for s in LABELS
                   if f"{s}+self_training" in curves})
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.8),
                             sharey=True, squeeze=False)
    for ax, (title, prefix) in zip(axes[0], panels.items()):
        _style(ax)
        for kind, color, label in (("supervised", GRAY, "tylko L (nadzorowany)"),
                                   ("self_training", BLUE, "samouczenie, próg tau"),
                                   ("balanced", ORANGE, "zbalansowane top-k (autorskie)")):
            if prefix + kind in curves:
                x, v = curves[prefix + kind]
                _band(ax, x, v * 100, color, label, marker="o", markersize=5)
        ax.set_xscale("log")
        ax.set_xticks(x, [str(n) for n in x])
        ax.minorticks_off()
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("liczba prawdziwych etykiet n", fontsize=9, color=MUTED)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0][0].set_ylabel("Dokładność na teście [%]", fontsize=9, color=MUTED)
    _save(fig, out, "ssl_krzywe.png")


def _plot_embeddings(dataset, cfg, tuned, runs, out, seed=0, sample=4000):
    """Rzut t-SNE podzbioru puli z próbkami wybranymi przez strategie (6.4)."""
    from sklearn.manifold import TSNE

    shown = [s for s in ("random", "margin", "coreset", "typiclust", "badge", "typimargin")
             if s in runs and seed in runs[s]]
    if not shown:
        return
    X = load_embeddings(dataset, cfg.embeddings_dir)["X_train"]
    X, _ = preprocess(X, [], tuned["preprocess"])
    picked = {s: np.array(runs[s][seed]["selected"][:100]) for s in shown}
    background = np.random.default_rng(0).choice(len(X), min(sample, len(X)), replace=False)
    idx = np.unique(np.concatenate([background, *picked.values()]))
    xy = TSNE(n_components=2, random_state=0, init="pca",
              perplexity=30).fit_transform(X[idx])
    pos = {i: k for k, i in enumerate(idx)}
    bg = [pos[i] for i in background]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, s in zip(axes.flat, shown):
        ax.scatter(*xy[bg].T, s=3, c="#d4d4d4", linewidths=0)
        sel = [pos[i] for i in picked[s]]
        ax.scatter(*xy[sel].T, s=22, c=BLUE, edgecolors="white", linewidths=0.6)
        ax.set_title(f"{LABELS[s]}: pierwsze 100 etykiet", fontsize=10, color=INK)
    _save(fig, out, "tsne_wybor.png")


def make_report(dataset, cfg):
    res = Path(cfg.results_dir) / dataset
    out = Path(cfg.report_dir) / f"wyniki_{dataset}"
    out.mkdir(parents=True, exist_ok=True)
    ds = DATASETS[dataset]
    upper = json.loads((res / "upper_bound.json").read_text(encoding="utf-8"))
    tuned = json.loads((res / "tuned.json").read_text(encoding="utf-8"))
    runs, auc = _auc_table(dataset, cfg)
    ssl = _load(res / "ssl", "method")
    text = [f"# Tabele wyników: {dataset}\n",
            f"Przekształcenie: {tuned['preprocess']}, C={tuned['C']}, "
            f"tau={tuned['tau']}, top-k={tuned['topk']}. Górna granica: "
            f"accuracy {100 * upper['accuracy']:.2f}%, macro-F1 {100 * upper['macro_f1']:.2f}%.\n"]

    # --- AL ---
    threshold = 0.9 * upper["accuracy"]
    order = sorted(auc, key=lambda s: -np.mean(list(auc[s].values())))
    seeds_of = {s: sorted(set(auc[s]) & set(auc.get("random", {}))) for s in order}
    others = [s for s in order if s != "random"]
    p_raw = [paired_wilcoxon([auc[s][k] for k in seeds_of[s]],
                             [auc["random"][k] for k in seeds_of[s]]) for s in others]
    pvals = dict(zip(others, zip(p_raw, holm(p_raw))))
    rows = []
    for s in order:
        hist = [runs[s][k]["history"] for k in sorted(runs[s])]
        reach = [labels_to_reach([h["n"] for h in r], [h["accuracy"] for h in r], threshold)
                 for r in hist]
        hit = [v for v in reach if v is not None]
        times = [h["select_time"] for r in hist for h in r if "select_time" in h]
        rows.append({
            "strategia": LABELS[s], "AUC [%]": _pm(list(auc[s].values())),
            "acc@100 [%]": _pm([h["accuracy"] for r in hist for h in r if h["n"] == 100]),
            f"acc@{ds.budget} [%]": _pm([r[-1]["accuracy"] for r in hist]),
            f"macro-F1@{ds.budget} [%]": _pm([r[-1]["macro_f1"] for r in hist]),
            "etykiet do progu (mediana)": (f"{int(np.median(hit))} ({len(hit)}/{len(reach)})"
                                           if hit else f"- (0/{len(reach)})"),
            "p Wilcoxon vs losowy": "-" if s == "random" else f"{pvals[s][0]:.4f}",
            "p (Holm)": "-" if s == "random" else f"{pvals[s][1]:.4f}",
            "entropia klas": f"{np.mean([r[-1]['class_entropy'] for r in hist]):.3f}",
            "min/kl.": f"{np.mean([r[-1]['class_min'] for r in hist]):.1f}",
            "pokrycie": f"{np.mean([r[-1]['coverage'] for r in hist]):.3f}",
            "czas wyboru [s]": f"{np.mean(times):.3f}",
        })
    table = pd.DataFrame(rows)
    table.to_csv(out / "al.csv", index=False)
    text += [f"\n## AL\n\nPróg dla liczby etykiet: 90% górnej granicy = {100 * threshold:.2f}%.\n",
             _md(table)]
    common = sorted(set.intersection(*[set(v) for v in auc.values()]))
    if len(auc) > 2 and len(common) > 2:
        p = friedman([[auc[s][k] for k in common] for s in auc])
        text.append(f"\nTest Friedmana (AUC, {len(auc)} strategii, {len(common)} ziaren): p = {p:.2e}\n")

    # accuracy w punktach pomiarowych
    rows = []
    for s in order:
        hist = [runs[s][k]["history"] for k in sorted(runs[s])]
        rows.append({"strategia": LABELS[s], **{
            f"n={n}": _pm([h["accuracy"] for r in hist for h in r if h["n"] == n])
            for n in ds.n_points}})
    text += ["\n## AL: accuracy [%] w punktach pomiarowych\n\n", _md(pd.DataFrame(rows))]

    # --- SSL ---
    if ssl:
        rows, pseudo, tests = [], [], []
        for name, by_seed in ssl.items():
            hist = [by_seed[k]["history"] for k in sorted(by_seed)]
            rows.append({"metoda": name, **{
                f"n={n}": _pm([r[i]["accuracy"] for r in hist]) for i, n in enumerate(ds.n_points)}})
            if "pseudo_count" in hist[0][0]:
                row = {"metoda": name}
                for i, n in enumerate(ds.n_points):
                    acc = [r[i]["pseudo_accuracy"] for r in hist if r[i]["pseudo_accuracy"] is not None]
                    count = np.mean([r[i]["pseudo_count"] for r in hist])
                    row[f"n={n}"] = f"{count:.0f} / {100 * np.mean(acc):.1f}%" if acc else "0 / -"
                pseudo.append(row)
                base = name.rsplit("self_training", 1)[0].rsplit("balanced", 1)[0] + "supervised"
                if base in ssl:
                    seeds = sorted(set(by_seed) & set(ssl[base]))
                    row = {"metoda": name, "względem": base}
                    for i, n in enumerate(ds.n_points):
                        a = [by_seed[k]["history"][i]["accuracy"] for k in seeds]
                        b = [ssl[base][k]["history"][i]["accuracy"] for k in seeds]
                        row[f"n={n}"] = (f"{100 * (np.mean(a) - np.mean(b)):+.2f} pp "
                                         f"(p={paired_wilcoxon(a, b):.3f})")
                    tests.append(row)
        acc = pd.DataFrame(rows)
        acc.to_csv(out / "ssl.csv", index=False)
        text += ["\n## SSL: accuracy [%]\n\n", _md(acc),
                 "\n## Pseudoetykiety: liczba / odsetek poprawnych\n\n", _md(pd.DataFrame(pseudo)),
                 "\n## Zysk względem uczenia nadzorowanego na tym samym L (Wilcoxon)\n\n",
                 _md(pd.DataFrame(tests))]
        _plot_ssl(ssl, out)

    # --- dobór hiperparametrów ---
    grid = pd.DataFrame([{"parametr": r["kind"], "wartość": r["value"],
                          "val accuracy [%]": f"{100 * r['val_acc']:.2f}",
                          "śr. liczba pseudoetykiet": f"{r['pseudo_count']:.0f}"}
                         for r in tuned["ssl_grid"]])
    clf = pd.DataFrame([{"przekształcenie": r["preprocess"], "C": r["C"],
                         "val accuracy [%]": f"{100 * r['val_acc']:.2f}"} for r in tuned["clf_grid"]])
    text += ["\n## Dobór na walidacji: klasyfikator\n\n", _md(clf),
             "\n## Dobór na walidacji: SSL\n\n", _md(grid)]

    (out / "tabele.md").write_text("".join(text), encoding="utf-8")
    _plot_al(runs, upper, out)
    _plot_auc(auc, out)
    _plot_embeddings(dataset, cfg, tuned, runs, out)
    print(f"Raport zapisany w {out}")
