"""Pictures: maps in local meters, and a page of the worst photos."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import geo  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, LINE = "#191919", "#666666", "#c9c9c9"


def _area(title):
    fig, ax = plt.subplots(figsize=(12, 4.6), dpi=130, layout="constrained")
    o = geo.load_outline()
    ax.fill(o[:, 0], o[:, 1], facecolor="#f5f5f5", edgecolor=LINE, lw=1, zorder=0)
    ax.set_aspect("equal")
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel("meters east", color=INK2)
    ax.set_ylabel("meters north", color=INK2)
    ax.tick_params(colors=INK2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return fig, ax


def _finish(fig, ax, path):
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncols=4, frameon=False, labelcolor=INK2)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def locations_map(df, path):
    """Where the train, validation and test photos were taken (GPS labels)."""
    fig, ax = _area("Photo locations by split (GPS labels)")
    _, pins = geo.load_stations()
    ax.scatter(*pins.T, marker="+", s=45, color=INK2, lw=1, label="station pins", zorder=1)
    for split, color, mark in (("train", BLUE, "o"), ("val", ORANGE, "s"), ("test", AQUA, "^")):
        p = df[df.split == split]
        ax.scatter(p.east_m, p.north_m, s=38, color=color, marker=mark, edgecolor="white", lw=.8,
                   label=f"{split} ({len(p)})", zorder=2)
    _finish(fig, ax, path)


def prediction_map(table, path, split):
    """A line from every true location to the model's answer."""
    true = geo.degrees_to_meters(table[["latitude", "longitude"]].to_numpy())
    pred = geo.degrees_to_meters(table[["pred_latitude", "pred_longitude"]].to_numpy())
    fig, ax = _area(f"True and predicted locations, {split}: median error {table.error_m.median():.1f} m")
    ax.plot(*np.stack([true, pred]).transpose(2, 0, 1), color=LINE, lw=1, zorder=1)
    ax.scatter(*true.T, s=38, color=BLUE, edgecolor="white", lw=.8, label="true (GPS)", zorder=2)
    ax.scatter(*pred.T, s=38, color=ORANGE, marker="s", edgecolor="white", lw=.8, label="predicted", zorder=3)
    _finish(fig, ax, path)


def worst_photos(table, photos, path, n=8):
    order = table.error_m.to_numpy().argsort()[::-1][:n]
    fig, axes = plt.subplots(2, 4, figsize=(12, 8.6), dpi=80, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, order):
        ax.imshow(photos[int(i)][::2, ::2])
        r = table.iloc[int(i)]
        ax.set_title(f"{r.error_m:.0f} m off  ·  {r.zone}, {r.condition}\n{r.image_name}", fontsize=8, color=INK)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
