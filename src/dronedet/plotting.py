"""README figures for GitHub's light and dark themes, the paper's figures, and the tracking GIF.

Two models are compared throughout: MobileNetV3 in blue, ResNet-50 in orange
(the first two slots of a palette checked for colour-vision deficiency on both
backgrounds). Legends are always shown and bars carry their values.
"""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .labels import CLASSES  # noqa: E402

THEMES = {
    "light": {"surface": "#ffffff", "text": "#0b0b0b", "muted": "#52514e", "grid": "#e8e7e3",
              "series": ["#2a78d6", "#eb6834", "#1baf7a"]},
    "dark": {"surface": "#0d1117", "text": "#ffffff", "muted": "#c3c2b7", "grid": "#262b33",
             "series": ["#3987e5", "#d95926", "#199e70"]},
}
THEMES["paper"] = THEMES["light"]   # light colours, larger text, vector PDF (paper/ shrinks figures to column width)
MODEL_NAMES = {"mobilenet": "MobileNetV3", "resnet50": "ResNet-50"}
_TEXT_SCALE = {"paper": 1.45}
_LABEL_SCALE = {"paper": 1.25}   # bar value labels: smaller, so neighbouring labels never touch


def _apply(theme):
    th = THEMES[theme]
    k = _TEXT_SCALE.get(theme, 1.0)
    plt.rcParams.update({
        "figure.facecolor": th["surface"], "axes.facecolor": th["surface"], "savefig.facecolor": th["surface"],
        "text.color": th["text"], "axes.labelcolor": th["muted"], "axes.edgecolor": th["grid"],
        "xtick.color": th["muted"], "ytick.color": th["muted"], "axes.grid": True, "grid.color": th["grid"],
        "axes.axisbelow": True, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10 * k, "axes.titlesize": 11 * k, "axes.titleweight": "bold", "legend.frameon": False,
        "pdf.fonttype": 42,
    })
    return dict(th, label_size=8.5 * _LABEL_SCALE.get(theme, 1.0))


def _save(fig, out_dir, stem, theme):
    out_dir.mkdir(parents=True, exist_ok=True)
    if theme == "paper":
        fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    else:
        fig.savefig(out_dir / f"{stem}_{theme}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _bars(ax, groups, series, values, th, fmt="{:.2f}"):
    """Grouped bars: values[s][g]. 2 px surface gap between bars, values written above each."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for s, name in enumerate(series):
        pos = x - 0.4 + width * (s + 0.5)
        bars = ax.bar(pos, values[s], width * 0.94, color=th["series"][s], label=name, edgecolor=th["surface"],
                      linewidth=1.0)
        for b, v in zip(bars, values[s]):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, fmt.format(v), ha="center", va="bottom",
                        fontsize=th["label_size"], color=th["text"])
    ax.set_xticks(x, groups)
    ax.grid(axis="x", visible=False)


def leakage(results, out_dir, theme):
    """results: {"frames": map50, "videos": map50, "sessions": map50}"""
    th = _apply(theme)
    labels = {"frames": "Random frames", "videos": "Random clips", "sessions": "Whole sessions"}
    order = [k for k in ("frames", "videos", "sessions") if k in results]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    bars = ax.bar([labels[k] for k in order], [results[k] for k in order], 0.6, color=th["series"][0])
    for b, k in zip(bars, order):
        ax.text(b.get_x() + b.get_width() / 2, results[k] + 0.01, f"{results[k]:.3f}", ha="center", va="bottom",
                color=th["text"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("test mAP50")
    ax.set_title("Same model and training budget, three splits", loc="left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, out_dir, "leakage", theme)


def by_distance(evaluation, out_dir, theme):
    th = _apply(theme)
    models = [m for m in ("mobilenet", "resnet50") if m in evaluation]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    panels = [("All test frames", "all"), ("By sensor", ("sensor=visible", "sensor=infrared")),
              ("By distance", ("distance=close", "distance=medium", "distance=distant"))]
    for ax, (title, keys) in zip(axes, panels):
        keys = (keys,) if isinstance(keys, str) else keys
        names = [k.split("=")[-1] if k != "all" else "all" for k in keys]
        values = [[evaluation[m]["frames"][k]["map50"] for k in keys] for m in models]
        _bars(ax, names, [MODEL_NAMES[m] for m in models], values, th)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1.1)
    axes[0].set_ylabel("mAP50")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), labelcolor=th["text"])
    _save(fig, out_dir, "map_by_sensor_distance", theme)


def per_class(evaluation, out_dir, theme):
    th = _apply(theme)
    models = [m for m in ("mobilenet", "resnet50") if m in evaluation]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    values = [[evaluation[m]["frames"]["all"][str(c)]["ap50"] if str(c) in evaluation[m]["frames"]["all"]
               else evaluation[m]["frames"]["all"][c]["ap50"] for c in range(len(CLASSES))] for m in models]
    _bars(ax, [c.lower() for c in CLASSES], [MODEL_NAMES[m] for m in models], values, th)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("AP50")
    ax.set_title("Per-class average precision, test sessions", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), labelcolor=th["text"])
    _save(fig, out_dir, "ap_per_class", theme)


def tracking_effect(evaluation, model, out_dir, theme, n_drone=None):
    """Left: per-frame F1 with and without tracking. Right: the per-clip "is there a drone?" alarm,
    on drone clips (should fire) and on all other clips (should not)."""
    th = _apply(theme)
    v = evaluation[model]["video"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1, 1]})
    modes, names = ("raw", "tracked"), ["Detections only", "With tracking"]
    sensors = ("visible", "infrared")
    _bars(axes[0], [f"{s} ({v[s]['clips']} clips)" for s in sensors], names,
          [[v[s][m]["f1"] for s in sensors] for m in modes], th)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_ylabel("F1")
    axes[0].set_title("Per frame: boxes right or wrong", loc="left")
    a = v["all"]
    labels = ["drone clips flagged", "other clips flagged"]
    if n_drone is not None:
        labels = [f"drone clips flagged\n(of {n_drone})", f"other clips flagged\n(of {a['clips'] - n_drone})"]
    _bars(axes[1], labels, names,
          [[100 * a[m]["drone_detection_rate"], 100 * a[m]["false_alarm_rate"]] for m in modes], th, fmt="{:.0f}%")
    axes[1].set_ylim(0, 110)
    axes[1].set_ylabel("% of test clips")
    axes[1].set_title("Per clip: is there a drone?", loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=2, labelcolor=th["text"])
    _save(fig, out_dir, "tracking_effect", theme)


COLORS_BGR = {"DRONE": (52, 104, 235), "BIRD": (122, 175, 27), "AIRPLANE": (214, 120, 42), "HELICOPTER": (0, 161, 237)}


def tracking_gif(clips, out_path, seconds=6.0, fps=15, tile=(400, 320)):
    """clips: list of (title, video_path, per-frame reported tracks). Writes a 2x2 GIF montage."""
    from PIL import Image

    caps = [cv2.VideoCapture(str(p)) for _, p, _ in clips]
    step = 30 // fps
    frames = []
    for f in range(int(seconds * 30)):
        tiles = []
        for (title, _, tracks), cap in zip(clips, caps):
            ok, img = cap.read()
            if not ok:
                img = np.zeros((tile[1], tile[0], 3), np.uint8)
            if f % step:
                continue
            sx, sy = tile[0] / img.shape[1], tile[1] / img.shape[0]
            img = cv2.resize(img, tile, interpolation=cv2.INTER_AREA)
            drone = False
            for tid, box, label, score in (tracks[f] if f < len(tracks) else []):
                name = CLASSES[label]
                drone |= name == "DRONE"
                x0, y0, x1, y1 = (np.array(box) * [sx, sy, sx, sy]).round().astype(int)
                pad = 4
                cv2.rectangle(img, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad), COLORS_BGR[name], 2)
                # filled tag in the class colour: large enough to survive the GIF's 256-colour palette
                text = f"#{tid} {name.lower()}"
                (tw, th_), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                ty = max(y0 - pad - 2, th_ + 6)
                cv2.rectangle(img, (x0 - pad - 1, ty - th_ - 5), (x0 - pad + tw + 5, ty + 1), COLORS_BGR[name], -1)
                cv2.putText(img, text, (x0 - pad + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1,
                            cv2.LINE_AA)
            cv2.rectangle(img, (0, 0), (tile[0], 22), (20, 20, 20), -1)
            cv2.putText(img, title, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            if drone:
                cv2.putText(img, "DRONE ALERT", (tile[0] - 108, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            COLORS_BGR["DRONE"], 1, cv2.LINE_AA)
            tiles.append(img)
        if f % step == 0:
            grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
            rgb = Image.fromarray(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB))
            frames.append(rgb.quantize(colors=192, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0,
                   optimize=True)
