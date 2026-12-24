"""Лабораторная работа № 3. Основы статистики и визуализации данных.

Установка библиотек: python -m pip install numpy pandas scikit-learn matplotlib plotly
Запуск: python lab3.py
Таблицы выводятся в консоль, данные и рисунки сохраняются рядом со скриптом.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Сохраняем рисунки без открытия окон.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.datasets import load_iris

folder = Path(__file__).resolve().parent
plots = folder / "plots"
plots.mkdir(exist_ok=True)

# 1. Подготовка данных
rng = np.random.default_rng(67)
A = rng.normal(0, 1, 1000)
B = rng.uniform(-3, 3, 1000)
C = np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)])
rng.shuffle(C)
samples = pd.DataFrame({"A": A, "B": B, "C": C})
samples.to_csv(folder / "samples.csv", index=False)

data = load_iris(as_frame=True)
features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
iris = data.data.copy()
iris.columns = features
iris["species"] = pd.Series(data.target_names[data.target], dtype="string")
counts = iris.groupby("species").size()
print("Первые пять строк Iris\n", iris.head().to_string(index=False))
print("Размер таблицы:", iris.shape)
print(pd.DataFrame({"Тип": iris.dtypes, "Пропуски": iris.isna().sum()}))
print("Число растений по видам\n", counts)

# 2. Описательная статистика
def summary(frame):
    stats = frame.describe().T
    stats = stats.rename(columns={"25%": "Q1", "50%": "median", "75%": "Q3"})
    stats["count"] = stats["count"].astype(int)
    stats["R"] = stats["max"] - stats["min"]
    stats["IQR"] = stats["Q3"] - stats["Q1"]
    return stats[["count", "min", "max", "mean", "median", "std", "Q1", "Q3", "R", "IQR"]]


synthetic_stats = summary(samples)
iris_stats = summary(iris[features])
lengths = {name: group["petal_length"].to_numpy()
           for name, group in iris.groupby("species")}
by_species = summary(pd.DataFrame(lengths))
for title, table in [("Выборки", synthetic_stats), ("Iris, см", iris_stats),
                     ("Длина лепестка по видам, см", by_species)]:
    print(title)
    print(table.round(4).to_string())

ordered = np.sort(A)
print("Первые пять значений A:", ordered[:5])
print("Последние пять значений A:", ordered[-5:])
print("Наибольшее стандартное отклонение:", synthetic_stats["std"].idxmax())
print("Наибольший IQR в Iris:", iris_stats["IQR"].idxmax())

# 3. Графики Matplotlib и Plotly
colors = ["#25639B", "#C05A17", "#248065"]
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "figure.titlesize": 13})


def save(fig, name):
    fig.savefig(plots / (name + ".png"), dpi=200)
    plt.close(fig)


# 3.1. Одинаковые границы для всех трёх выборок
edges = np.linspace(samples.min().min(), samples.max().max(), 21)
fig, axes = plt.subplots(1, 3, figsize=(9, 3.3), sharex=True, sharey=True,
                         layout="constrained")
for ax, name in zip(axes, samples):
    x = samples[name]
    ax.hist(x, bins=edges, color="#93B6D1", edgecolor="white")
    ax.axvline(x.mean(), color="#BF3A27", lw=2.8, label="Среднее")
    ax.axvline(x.median(), color="black", ls="--", lw=1.6, label="Медиана")
    ax.set_title("Выборка " + name)
    ax.set_xlim(edges[0], edges[-1])
axes[0].set_ylabel("Число наблюдений")
axes[1].legend(loc="upper left", frameon=False, fontsize=9)
fig.supxlabel("Значение", fontsize=11)
fig.suptitle("Распределения A, B и C при 20 общих интервалах")
save(fig, "01_samples")

# 3.2. Меняем только число интервалов
fig, axes = plt.subplots(1, 3, figsize=(9, 3.15), sharex=True, layout="constrained")
for ax, bins in zip(axes, [5, 15, 40]):
    ax.hist(C, bins=bins, range=(C.min(), C.max()), color=colors[0], edgecolor="white")
    ax.set_title(f"{bins} интервалов")
    ax.set_xlim(C.min(), C.max())
axes[0].set_ylabel("Число наблюдений")
fig.supxlabel("Значение", fontsize=11)
fig.suptitle("Влияние числа интервалов на гистограмму C")
save(fig, "02_bins")

# 3.3. Частоты категорий
fig, ax = plt.subplots(figsize=(8, 2.85), layout="constrained")
bars = ax.bar(counts.index, counts, width=0.6, color=colors)
labels = [f"{n} ({n / len(iris):.1%})".replace(".", ",") for n in counts]
ax.bar_label(bars, labels=labels, padding=3)
ax.set(ylim=(0, counts.max() * 1.28), title="Состав набора Iris по видам",
       xlabel="Вид ириса", ylabel="Число растений")
save(fig, "03_species")

# 3.4. Границы усов задаются правилом 1,5 IQR
fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
ax.boxplot(list(lengths.values()), whis=1.5,
           medianprops={"color": "#B23922", "linewidth": 2})
ax.set_xticks([1, 2, 3], list(lengths))
ax.set(xlabel="Вид ириса", ylabel="Длина лепестка, см",
       title="Распределение длины лепестка по видам")
save(fig, "04_boxplot")

# 3.5. Диаграмма рассеяния в обеих библиотеках
title = "Связь длины и ширины лепестка"
xlabel, ylabel = "Длина лепестка, см", "Ширина лепестка, см"
fig, ax = plt.subplots(figsize=(8, 3.25), layout="constrained")
scatter = go.Figure()
for (name, group), color in zip(iris.groupby("species"), colors):
    x, y = group["petal_length"], group["petal_width"]
    ax.scatter(x, y, label=name, s=30, color=color, alpha=0.75)
    scatter.add_trace(go.Scatter(x=x, y=y, mode="markers", name=name,
                                 marker=dict(color=color, size=9, opacity=0.75),
                                 hovertemplate="Длина %{x:.1f} см<br>Ширина %{y:.1f} см"))
ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
ax.legend(frameon=False, loc="upper left")
save(fig, "05_scatter")
scatter.update_layout(title=title, xaxis_title=xlabel, yaxis_title=ylabel,
                      template="plotly_white", legend_title_text="Вид ириса")
scatter.write_html(plots / "05_scatter.html", include_plotlyjs=True)

# 3.6–3.7. Корреляции только четырёх измерений
corr = iris[features].corr(method="pearson")
print("Матрица корреляций Пирсона\n", corr.round(4).to_string())
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
pair = upper.abs().stack().idxmax()
print("Максимум |r| вне диагонали:", pair, "r =", corr.loc[pair])

title = "Корреляции Пирсона между измерениями Iris"
short = ["Длина чашелистика", "Ширина чашелистика", "Длина лепестка", "Ширина лепестка"]
heat = go.Figure(go.Heatmap(
    z=corr.to_numpy(), x=short, y=short, zmin=-1, zmax=1, colorscale="RdBu",
    texttemplate="%{z:.2f}", colorbar=dict(title="r"),
    hovertemplate="%{x}<br>%{y}<br>r = %{z:.4f}<extra></extra>"))
heat.update_layout(title=title, xaxis_title="Признак, см", yaxis_title="Признак, см",
                   template="plotly_white", yaxis_autorange="reversed")
heat.update_xaxes(automargin=True)
heat.update_yaxes(automargin=True)
heat.write_html(plots / "06_correlation.html", include_plotlyjs=True)

fig, ax = plt.subplots(figsize=(8.6, 3.6), layout="constrained")
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
ax.set_xticks(range(4), [s.replace(" ", "\n") for s in short])
ax.set_yticks(range(4), short)
ax.set(title=title, xlabel="Признак, см", ylabel="Признак, см")
for i in range(4):
    for j in range(4):
        r = corr.iloc[i, j]
        ax.text(j, i, f"{r:.2f}".replace(".", ","), ha="center", va="center",
                color="white" if abs(r) > 0.55 else "black")
fig.colorbar(im, ax=ax, label="r", ticks=[-1, -0.5, 0, 0.5, 1])
save(fig, "06_correlation")

# 3.8. Эмпирическая функция F(x) равна доле значений, не превышающих x
def plot_ecdf(groups, title, xlabel, filename, threshold=None):
    fig, ax = plt.subplots(figsize=(8.6, 3.9), layout="constrained")
    left = min(min(x) for x in groups.values()) - 0.2
    right = max(max(x) for x in groups.values()) + 0.2
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    if threshold is not None:
        ax.axvline(threshold, color="gray", ls=":", lw=1.5)
    for (name, x), color, marker in zip(groups.items(), colors, ["o", "s", "^"]):
        values, freq = np.unique(x, return_counts=True)
        fractions = freq.cumsum() / len(x)
        median = np.median(x)
        label = f"{name}, медиана {median:.3f}".replace(".", ",")
        ax.step(np.r_[left, values, right], np.r_[0, fractions, 1],
                where="post", label=label, color=color, lw=1.7, zorder=3, clip_on=False)
        # Отметка пересечения уровня 0,5 с горизонтальным отрезком или скачком.
        ax.plot(median, 0.5, marker, color=color, ms=6, zorder=4)
        print(name, "медиана =", round(median, 4), "F(m-) =", np.mean(x < median),
              "F(m) =", np.mean(x <= median))
    ax.set(title=title, xlabel=xlabel, ylabel="Накопленная доля",
           xlim=(left, right), ylim=(0, 1), yticks=[0, 0.25, 0.5, 0.75, 1])
    anchor = (0.19, 0.97) if threshold is not None else (0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=anchor, fontsize=9, frameon=False)
    save(fig, filename)


plot_ecdf(dict(samples.items()), "Эмпирические функции распределения A, B и C",
          "Значение", "07_ecdf_samples")
plot_ecdf(lengths, "Эмпирические функции распределения длины лепестка",
          "Длина лепестка, см", "08_ecdf_iris", threshold=4)
for name, x in lengths.items():
    k = np.count_nonzero(x <= 4)
    print(f"{name}: длина не более 4 см у {k} из {len(x)} растений ({k/len(x):.0%})")

# 4. Наблюдения и гипотеза приведены в отчёте.

# 5. Бутстреп для versicolor. Используем тот же генератор, что и в п. 1.
species = "versicolor"
x = lengths[species]
n = len(x)
original = [x.mean(), np.median(x)]
resamples = rng.choice(x, size=(1000, n), replace=True)
boot = pd.DataFrame({"mean": resamples.mean(axis=1),
                     "median": np.median(resamples, axis=1)})
boot.to_csv(folder / "bootstrap.csv", index=False, float_format="%.6f")
print("Исходные среднее и медиана, см:", *original)
print("Результаты бутстрепа, см\n", boot.agg(["mean", "std", "min", "max"]))
print("Сильнее меняется:", boot.std().idxmax())

fig, axes = plt.subplots(1, 2, figsize=(9, 3.75), sharex=True, layout="constrained")
step = 0.025
edges = np.arange(boot.min().min() - step / 2, boot.max().max() + step, step)
for ax, col, value, label in zip(axes, boot, original, ["Среднее", "Медиана"]):
    ax.hist(boot[col], bins=edges, color="#93B6D1", edgecolor="white")
    ax.axvline(value, color="#B23922", lw=2,
               label=f"Исх. {value:.2f} см".replace(".", ","))
    ax.set(xlabel="Длина лепестка, см", title=label, xlim=(edges[0], edges[-1]))
    ax.legend(loc="upper left", fontsize=10)
axes[0].set_ylabel("Число выборок")
fig.suptitle("Бутстреп длины лепестка versicolor (1000 повторов)")
save(fig, "09_bootstrap")
