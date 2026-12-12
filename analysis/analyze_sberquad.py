import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median
from urllib.request import urlretrieve
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

URL = "https://huggingface.co/datasets/kuznetsoffandrey/sberquad/resolve/refs%2Fconvert%2Fparquet/sberquad/train/0000.parquet"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, help="Локальный файл обучающей выборки")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = args.parquet
        if path is None:
            path = Path(tmp) / "train.parquet"
            urlretrieve(URL, path)
        rows = pq.read_table(path, columns=["question", "context", "answers"]).to_pylist()

    frequencies = Counter(r["context"] for r in rows)
    answers = [r["answers"]["text"][0] for r in rows if r["answers"]["text"]]
    panels = [
        ("Длина вопроса", "Слов в вопросе", [len(r["question"].split()) for r in rows], 15, "Число вопросов"),
        ("Длина ответа", "Слов в первом ответе", [len(a.split()) for a in answers], 10, "Число ответов"),
        ("Повторное использование абзацев", "Вопросов на один абзац", list(frequencies.values()), 10, "Число абзацев"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    fig.suptitle(f"SberQuAD • обучающая выборка • {len(rows):,} примеров".replace(",", " "), fontsize=18)
    for ax, (title, xlabel, values, limit, ylabel), color in zip(axes, panels, ["#316b96", "#268478", "#995139"]):
        counts = Counter(min(v, limit) for v in values)
        start = min(counts)
        ticks = list(range(start, limit + 1))
        ax.bar(ticks, [counts[i] for i in ticks], color=color)
        ax.set_xticks(ticks, [str(i) if i < limit else f"{limit}+" for i in ticks])
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        print(f"{title}: n={len(values)}, median={median(values)}, max={max(values)}")
    output = Path(__file__).with_name("sberquad_train.png")
    fig.savefig(output, dpi=150)
    plt.close(fig)

    labels = ["Слов в вопросе", "Слов в ответе", "Слов в абзаце", "Вопросов на абзац"]
    samples = [
        (len(row["question"].split()), len(row["answers"]["text"][0].split()),
         len(row["context"].split()), frequencies[row["context"]])
        for row in rows if row["answers"]["text"] and row["answers"]["text"][0].strip()
    ]
    matrices = [
        ("covariance", "Выборочная ковариация", np.cov(samples, rowvar=False, ddof=1), "Blues", None, None),
        ("correlation", "Корреляция Пирсона", np.corrcoef(samples, rowvar=False), "RdBu", -1, 1),
    ]
    for name, title, matrix, cmap, low, high in matrices:
        save_matrix(output.parent, name, title, matrix, labels, len(samples), cmap, low, high)


def save_matrix(directory, name, title, matrix, labels, count, cmap, low, high):
    with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["Признак", *labels])
        for label, values in zip(labels, matrix):
            writer.writerow([label, *values])

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    image = ax.imshow(matrix, cmap=cmap, vmin=low, vmax=high)
    ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title(f"{title} SberQuAD\n{count:,} вопросов".replace(",", " "))
    if name == "correlation":
        fig.colorbar(image, ax=ax, label="Коэффициент Пирсона")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                color="white" if max(image.cmap(image.norm(value))[:3]) < 0.65 else "black")
    fig.savefig(directory / f"{name}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
