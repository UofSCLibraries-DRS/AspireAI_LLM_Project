#!/usr/bin/env python3
"""Build the M14 Markdown report and figures from saved ranking CSVs."""

import csv
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

os.environ.setdefault("MPLCONFIGDIR", "/tmp/m14-report-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = ROOT / "evaluation/rag/reports/m14"
ASSETS = REPORT_DIR / "M14_Report_assets"
RUNS = ("M14_greedy", "M14_greedy_pages")
BASE = "Llama-3.1-8B-Instruct"
BEST = "e2.no MLP.r16"
RAGS = ("No RAG", "Naive", "BM25", "Hybrid RRF", "HyDE answer", "HyDE document")
RAG_IDS = (None, "naive", "keyword-bm25", "hybrid-rrf", "hyde-answer", "hyde-document")
COLORS = ("#777777", "#4477AA", "#228833", "#EEAA33", "#AA3377", "#66AABB")
METRICS = (
    ("BERTScore_f1", "BERT F1"),
    ("BLEU", "BLEU"),
    ("JSD", "JSD"),
    ("Jaccard", "Jaccard"),
    ("Levenshtein", "Levenshtein"),
    ("ROUGE_rouge1", "ROUGE-1"),
    ("ROUGE_rouge2", "ROUGE-2"),
    ("ROUGE_rougeL", "ROUGE-L"),
    ("SentenceTransformerCosine", "Cosine"),
    ("SequenceMatcher", "SequenceMatcher"),
)


def method_parts(model_id):
    if model_id.endswith(")"):
        model, rag_id = model_id.rsplit(" (", 1)
        rag = RAGS[RAG_IDS.index(rag_id[:-1])]
    else:
        model, rag = model_id, "No RAG"
    model = model.replace("meta-llama/Meta-Llama-3.1-8B-Instruct", BASE)
    model = model.replace("M14.meta.", "").replace("no_MLP", "no MLP")
    return model, rag


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        ]
    )


def build():
    ASSETS.mkdir(parents=True, exist_ok=True)
    raw, summaries = {}, {}
    for run in RUNS:
        path = ROOT / "evaluation/rag/results" / run / "model_rankings.csv"
        with path.open() as stream:
            raw[run] = list(csv.DictReader(stream))
        groups = defaultdict(list)
        for row in raw[run]:
            groups[row["model_id"]].append(row)
        assert len(groups) == 48
        summary = []
        for model_id, rows in groups.items():
            assert {r["subset"] for r in rows} == {
                "answer_ideal",
                "answer_ideal_agg",
                "answer_short",
                "answer_short_agg",
            }
            assert len(rows) == 4 and all(int(r["components"]) == 10 for r in rows)
            model, rag = method_parts(model_id)
            item = dict(model_id=model_id, model=model, rag=rag)
            item["Average Rank"] = mean(
                float(r["average_component_rank"]) for r in rows
            )
            for metric, label in METRICS:
                item[label] = mean(float(r[f"mean_{metric}"]) for r in rows)
            summary.append(item)
        summaries[run] = sorted(
            summary, key=lambda r: (r["Average Rank"], r["model_id"])
        )

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    models = sorted({r["model"] for r in summaries[RUNS[0]]})
    fig, axes = plt.subplots(2, 1, figsize=(12, 12), layout="constrained")
    for ax, run in zip(axes, RUNS):
        lookup = {(r["model"], r["rag"]): r["Average Rank"] for r in summaries[run]}
        grid = [[lookup[(model, rag)] for rag in RAGS] for model in models]
        mesh = ax.imshow(grid, cmap="YlGnBu_r", vmin=1, vmax=48, aspect="auto")
        ax.set_xticks(range(6), RAGS)
        ax.set_yticks(range(8), models)
        ax.set_xlabel("RAG type")
        ax.set_ylabel("LLM model")
        ax.set_title(run)
        for i, row in enumerate(grid):
            for j, value in enumerate(row):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white" if value < 25 else "#222222",
                )
    fig.colorbar(mesh, ax=axes, label="Average rank (lower is better)", shrink=0.8)
    fig.savefig(ASSETS / "model_rag_matrix.png", dpi=170)
    plt.close(fig)

    for run, rows in summaries.items():
        fig, ax = plt.subplots(figsize=(12, 16), layout="constrained")
        ax.barh(
            range(48),
            [r["Average Rank"] for r in rows],
            color=[COLORS[RAGS.index(r["rag"])] for r in rows],
        )
        ax.set_yticks(
            range(48), [f"{r['model']} / {r['rag']}" for r in rows], fontsize=9
        )
        ax.invert_yaxis()
        ax.set_xlim(0, 50)
        ax.set_xlabel("Average rank (lower is better; best method at top)")
        ax.set_title(run)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        for i, row in enumerate(rows):
            ax.text(
                row["Average Rank"] + 0.35,
                i,
                f"{row['Average Rank']:.2f}",
                va="center",
                fontsize=8,
            )
        ax.legend(
            handles=[Patch(color=c, label=r) for c, r in zip(COLORS, RAGS)],
            loc="upper right",
            fontsize=8,
        )
        fig.savefig(ASSETS / f"{run}_sorted_bars.png", dpi=170)
        plt.close(fig)

    columns = ["Run", "Method Name", "Average Rank", *[label for _, label in METRICS]]
    with (ASSETS / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for run, rows in summaries.items():
            for row in rows:
                writer.writerow(
                    [
                        run,
                        row["model_id"],
                        row["Average Rank"],
                        *[row[label] for _, label in METRICS],
                    ]
                )

    def group_means(run, key):
        groups = defaultdict(list)
        for r in summaries[run]:
            groups[r[key]].append(r["Average Rank"])
        return sorted(((mean(v), k) for k, v in groups.items()))

    tldr_methods = [(BEST, "BM25"), (BASE, "BM25"), (BASE, "No RAG")]
    tldr_rows = []
    for model, rag in tldr_methods:
        cells = [f"{model} / {rag}"]
        for run in RUNS:
            pos, row = next(
                (i, r)
                for i, r in enumerate(summaries[run], 1)
                if (r["model"], r["rag"]) == (model, rag)
            )
            cells.append(f"{row['Average Rank']:.2f} (#{pos} of 48)")
        tldr_rows.append(cells)

    text = [
        "# M14 Experiments",
        "",
        "## TL;DR",
        "",
        f"- **{BEST} + BM25** is #1 in `M14_greedy` and #3 in `M14_greedy_pages`.",
        f"- It ranks far above {BASE}, with or without RAG.",
        f"- Adding BM25 RAG to untuned {BASE} does not help.",
        "",
        table(["Method", *[f"{run} Average Rank" for run in RUNS]], tldr_rows),
        "",
        "Average Rank: lower is better (see Scoring).",
        "",
        "## What was done",
        "",
        f"- 8 LLMs: 7 M14 LoRA fine-tunes of {BASE}, plus untuned {BASE}.",
        "- 6 RAG types: No RAG, Naive (vector), BM25 (keyword), Hybrid RRF, HyDE answer, HyDE document.",
        "- Top 3 retrieved chunks. Greedy decoding (temperature 0).",
        "- 2 runs, 48 model–RAG combos each:",
        "  - `M14_greedy`: default database.",
        "  - `M14_greedy_pages`: pages database, no `passage: ` prefix for HyDE.",
        "- Model labels: `e2.no MLP.r16` = 2 epochs, MLP layers not tuned, LoRA rank 16.",
        "",
        "## Scoring",
        "",
        "- 10 metrics × 4 reference answer sets (ideal, ideal_agg, short, short_agg) = 40 rankings.",
        "- Each ranking orders the 48 combos (1 = best).",
        "- **Average Rank** = mean of the 40 ranks. Lower is better.",
        "- Ranks are within a run. Do not compare ranks across runs.",
        "",
        "## Best results",
        "",
    ]
    best_rows = []
    for run, rows in summaries.items():
        best = rows[0]
        best_rows.append(
            [run, f"{best['model']} / {best['rag']}", f"{best['Average Rank']:.2f}"]
        )
    text += [
        table(["Run", "Best method", "Average Rank"], best_rows),
        "",
        "Takeaways (mean Average Rank across rows/columns of the matrix):",
        "",
    ]
    for run in RUNS:
        rag_means, model_means = group_means(run, "rag"), group_means(run, "model")
        text.append(
            f"- `{run}`: best RAG type {rag_means[0][1]} (mean {rag_means[0][0]:.1f}); "
            f"No RAG mean {dict((k, v) for v, k in rag_means)['No RAG']:.1f}. "
            f"Best model {model_means[0][1]} (mean {model_means[0][0]:.1f}); "
            f"{BASE} mean {dict((k, v) for v, k in model_means)[BASE]:.1f}."
        )
    text += [
        f"- On average, every RAG type beats No RAG, and every fine-tuned model beats {BASE}.",
        "",
        "## Model × RAG matrix",
        "",
        "Cells show Average Rank. Lower is better.",
        "",
        "![Average rank for each LLM model and RAG type](M14_Report_assets/model_rag_matrix.png)",
        "",
        "## Sorted bar graphs",
        "",
        "Best at top. Color = RAG type.",
        "",
    ]
    for run in RUNS:
        text += [
            f"![{run}: all methods sorted by average rank](M14_Report_assets/{run}_sorted_bars.png)",
            "",
        ]
    text += [
        "## All results",
        "",
        "Sorted by Average Rank. Metrics are means over the 4 answer sets; higher is better. "
        "Cosine = SentenceTransformer cosine. JSD = 1 − Jensen–Shannon distance.",
        "",
    ]
    for run, rows in summaries.items():
        text += [f"### {run}", ""]
        text.append(
            table(
                columns[1:],
                [
                    [
                        f"{r['model']} / {r['rag']}",
                        f"{r['Average Rank']:.2f}",
                        *[f"{r[label]:.3f}" for _, label in METRICS],
                    ]
                    for r in rows
                ],
            )
        )
        text.append("")
    (REPORT_DIR / "M14_Report.md").write_text("\n".join(text))
    print("Created M14_Report.md, 3 figures, and summary.csv")


if __name__ == "__main__":
    build()
