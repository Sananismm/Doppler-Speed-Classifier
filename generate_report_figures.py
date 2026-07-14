from pathlib import Path
import math
import shutil

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


PROJECT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = PROJECT_DIR / "figures"
METRICS_DIR = PROJECT_DIR / "metrics"
TRAINING_LOG = METRICS_DIR / "epoch_log.csv"
PREDICTIONS_CSV = METRICS_DIR / "raw_iq_predictions.csv"
PREDICTIONS_PNG = METRICS_DIR / "raw_iq_predictions.png"
DEFAULT_INPUT_CSV = (
    PROJECT_DIR
    / "doppler_iq_csv_outputs_normal"
    / "medium"
    / "medium_iq_interleaved.csv"
)

CLASS_NAMES = [
    "stationary",
    "very_low",
    "low",
    "medium",
    "high",
    "very_high",
]

CLASS_LABELS = {
    "stationary": "stationary",
    "very_low": "very low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "very_high": "very high",
}

PALETTE = {
    "ink": (29, 36, 51),
    "muted": (91, 101, 122),
    "line": (195, 203, 218),
    "light": (244, 247, 251),
    "blue": (36, 99, 235),
    "teal": (13, 148, 136),
    "green": (34, 151, 83),
    "orange": (245, 158, 11),
    "red": (220, 38, 38),
    "purple": (124, 58, 237),
    "white": (255, 255, 255),
}

CLASS_COLORS = [
    (70, 96, 180),
    (17, 139, 137),
    (45, 163, 92),
    (222, 151, 46),
    (205, 82, 55),
    (128, 76, 184),
]


def font(size, bold=False):
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
    ]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


FONT_TITLE = font(42, bold=True)
FONT_SUBTITLE = font(24)
FONT_HEAD = font(24, bold=True)
FONT_BODY = font(22)
FONT_SMALL = font(18)
FONT_TINY = font(15)


def text_size(draw, text, fnt):
    bbox = draw.textbbox((0, 0), text, font=fnt)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_centered_text(draw, box, text, fnt, fill=PALETTE["ink"]):
    x1, y1, x2, y2 = box
    w, h = text_size(draw, text, fnt)
    draw.text((x1 + (x2 - x1 - w) / 2, y1 + (y2 - y1 - h) / 2), text, font=fnt, fill=fill)


def wrap_text(draw, text, fnt, max_width):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if text_size(draw, candidate, fnt)[0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_wrapped_text(draw, xy, text, fnt, max_width, fill=PALETTE["ink"], spacing=6):
    x, y = xy
    for line in wrap_text(draw, text, fnt, max_width):
        draw.text((x, y), line, font=fnt, fill=fill)
        y += text_size(draw, line, fnt)[1] + spacing
    return y


def rounded_box(draw, box, fill, outline=PALETTE["line"], radius=18, width=2):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def draw_arrow(draw, start, end, color=PALETTE["muted"], width=4):
    draw.line([start, end], fill=color, width=width)
    sx, sy = start
    ex, ey = end
    angle = math.atan2(ey - sy, ex - sx)
    head_len = 15
    spread = math.radians(26)
    p1 = (
        ex - head_len * math.cos(angle - spread),
        ey - head_len * math.sin(angle - spread),
    )
    p2 = (
        ex - head_len * math.cos(angle + spread),
        ey - head_len * math.sin(angle + spread),
    )
    draw.polygon([end, p1, p2], fill=color)


def figure_canvas(title, subtitle=None, size=(1800, 1150)):
    img = Image.new("RGB", size, PALETTE["white"])
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, size[0], 96), fill=(238, 243, 250))
    draw.text((70, 28), title, font=FONT_TITLE, fill=PALETTE["ink"])
    if subtitle:
        draw.text((70, 102), subtitle, font=FONT_SUBTITLE, fill=PALETTE["muted"])
    return img, draw


def infer_packet_shape():
    if not DEFAULT_INPUT_CSV.exists():
        return 8192, 2
    sample = pd.read_csv(DEFAULT_INPUT_CSV, nrows=1)
    values_per_row = int(sample.shape[1])
    return values_per_row // 2, 2


def save(img, filename):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    img.save(path, quality=95)
    return path


def generate_architecture_figure():
    samples, channels = infer_packet_shape()
    img, draw = figure_canvas(
        "Figure 1. Proposed 1D CNN Architecture",
        "Raw interleaved I/Q packets are reshaped into two signal channels and classified into six speed classes.",
    )

    blocks = [
        ("Input", f"{samples} samples x {channels} channels"),
        ("Conv Block 1", "Conv1D 32 filters, BN, pool"),
        ("Conv Block 2", "Conv1D 64 filters, BN, pool"),
        ("Conv Block 3", "Conv1D 96 filters, BN, pool"),
        ("Conv Block 4", "Conv1D 128 filters, BN, pool"),
        ("Global Pool", "Global average pooling"),
        ("Dense Head", "Dense 96, dropout"),
        ("Output", "Softmax: 6 speed classes"),
    ]
    fills = [
        (229, 239, 255),
        (232, 245, 252),
        (232, 245, 252),
        (232, 245, 252),
        (232, 245, 252),
        (234, 250, 241),
        (252, 244, 232),
        (245, 238, 255),
    ]

    x0, y0 = 70, 300
    gap = 28
    box_w, box_h = 185, 160
    for idx, ((head, body), fill) in enumerate(zip(blocks, fills)):
        x = x0 + idx * (box_w + gap)
        box = (x, y0, x + box_w, y0 + box_h)
        rounded_box(draw, box, fill=fill)
        draw_centered_text(draw, (x + 12, y0 + 24, x + box_w - 12, y0 + 58), head, FONT_HEAD)
        draw_wrapped_text(
            draw,
            (x + 18, y0 + 76),
            body,
            FONT_SMALL,
            box_w - 36,
            fill=PALETTE["muted"],
            spacing=5,
        )
        if idx < len(blocks) - 1:
            draw_arrow(
                draw,
                (x + box_w + 2, y0 + box_h // 2),
                (x + box_w + gap - 4, y0 + box_h // 2),
            )

    notes = [
        ("Regularization", "Gaussian noise, L2 weight decay, spatial dropout, dense dropout"),
        ("Adaptive learning", "ReduceLROnPlateau lowers the learning rate when validation loss stalls"),
        ("Overfit control", "Early stopping restores the best validation-loss weights"),
    ]
    x = 210
    for idx, (head, body) in enumerate(notes):
        y = 610 + idx * 125
        rounded_box(draw, (x, y, 1590, y + 88), fill=PALETTE["light"], radius=14)
        draw.text((x + 28, y + 18), head, font=FONT_HEAD, fill=PALETTE["ink"])
        draw.text((x + 310, y + 22), body, font=FONT_BODY, fill=PALETTE["muted"])

    draw.text(
        (70, 1065),
        "Speed classes: stationary, very low, low, medium, high, very high",
        font=FONT_SMALL,
        fill=PALETTE["muted"],
    )
    return save(img, "figure_1_1d_cnn_architecture.png")


def generate_preprocessing_figure():
    samples, channels = infer_packet_shape()
    img, draw = figure_canvas(
        "Figure 2. Raw I/Q Preprocessing Pipeline",
        "Each CSV row is converted into a normalized two-channel tensor before model inference.",
    )

    steps = [
        ("CSV row", "I0, Q0, I1, Q1, ..."),
        ("Split channels", "I samples and Q samples"),
        ("Clean values", "Replace invalid entries with 0"),
        ("Remove DC", "Subtract packet mean from I and Q"),
        ("Normalize RMS", "Scale packet by signal energy"),
        ("CNN tensor", f"{samples} x {channels} input"),
        ("Prediction", "Class probabilities and top class"),
    ]

    x_positions = [110, 350, 610, 860, 1110, 1360, 1570]
    y = 430
    for idx, (head, body) in enumerate(steps):
        x = x_positions[idx]
        box_w = 190 if idx < 6 else 160
        box_h = 142
        fill = (232, 245, 252) if idx < 5 else ((234, 250, 241) if idx == 5 else (245, 238, 255))
        rounded_box(draw, (x, y, x + box_w, y + box_h), fill=fill)
        draw_centered_text(draw, (x + 10, y + 20, x + box_w - 10, y + 52), head, FONT_HEAD)
        draw_wrapped_text(draw, (x + 18, y + 72), body, FONT_SMALL, box_w - 36, fill=PALETTE["muted"])
        if idx < len(steps) - 1:
            draw_arrow(draw, (x + box_w + 8, y + 71), (x_positions[idx + 1] - 10, y + 71))

    formula_box = (300, 690, 1500, 870)
    rounded_box(draw, formula_box, fill=PALETTE["light"], radius=14)
    draw.text((330, 720), "Normalization used for each packet", font=FONT_HEAD, fill=PALETTE["ink"])
    draw.text(
        (330, 770),
        "RMS = sqrt(mean(I^2 + Q^2));   I = I / RMS;   Q = Q / RMS",
        font=FONT_BODY,
        fill=PALETTE["muted"],
    )
    draw.text(
        (330, 815),
        "This keeps the classifier focused on Doppler pattern rather than absolute signal amplitude.",
        font=FONT_SMALL,
        fill=PALETTE["muted"],
    )

    draw.text(
        (70, 1065),
        "Metadata is used only for labels and split auditing, not as model input.",
        font=FONT_SMALL,
        fill=PALETTE["muted"],
    )
    return save(img, "figure_2_preprocessing_pipeline.png")


def plot_axes(draw, box, x_label, y_label, y_min, y_max, y_ticks=5):
    x1, y1, x2, y2 = box
    draw.rectangle(box, outline=PALETTE["line"], width=2)
    for i in range(y_ticks + 1):
        y = y2 - (y2 - y1) * i / y_ticks
        value = y_min + (y_max - y_min) * i / y_ticks
        draw.line((x1, y, x2, y), fill=(230, 235, 244), width=1)
        draw.text((x1 - 62, y - 10), f"{value:.2f}", font=FONT_TINY, fill=PALETTE["muted"])
    draw.text(((x1 + x2) / 2 - 42, y2 + 34), x_label, font=FONT_SMALL, fill=PALETTE["muted"])
    draw.text((x1 - 85, y1 - 38), y_label, font=FONT_SMALL, fill=PALETTE["muted"])


def scale_points(values, box, y_min, y_max):
    x1, y1, x2, y2 = box
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        xs = np.array([(x1 + x2) / 2])
    else:
        xs = np.linspace(x1, x2, len(values))
    ys = y2 - (values - y_min) / max(y_max - y_min, 1e-12) * (y2 - y1)
    return list(zip(xs.tolist(), ys.tolist()))


def draw_line_plot(draw, values, box, y_min, y_max, color, label):
    pts = scale_points(values, box, y_min, y_max)
    if len(pts) > 1:
        draw.line(pts, fill=color, width=4, joint="curve")
    for x, y in pts:
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline=PALETTE["white"])
    return pts


def generate_training_curves_figure():
    if not TRAINING_LOG.exists():
        raise FileNotFoundError(f"Missing training log: {TRAINING_LOG}")

    history = pd.read_csv(TRAINING_LOG).dropna(how="all")
    if history.empty:
        raise RuntimeError("Training log is empty.")

    img, draw = figure_canvas(
        "Figure 3. Training Accuracy and Loss",
        "Training history shows convergence and validation behavior across epochs.",
    )

    acc_box = (165, 245, 830, 810)
    loss_box = (1020, 245, 1685, 810)
    plot_axes(draw, acc_box, "Epoch", "Accuracy", 0.0, 1.05)
    plot_axes(draw, loss_box, "Epoch", "Loss", 0.0, max(0.4, float(history[["loss", "val_loss"]].max().max()) * 1.1))

    train_acc = history["accuracy"].to_numpy(dtype=float)
    val_acc = history["val_accuracy"].to_numpy(dtype=float)
    train_loss = history["loss"].to_numpy(dtype=float)
    val_loss = history["val_loss"].to_numpy(dtype=float)
    max_loss = max(0.4, float(np.max([train_loss.max(), val_loss.max()])) * 1.1)

    draw_line_plot(draw, train_acc, acc_box, 0.0, 1.05, PALETTE["blue"], "Training accuracy")
    draw_line_plot(draw, val_acc, acc_box, 0.0, 1.05, PALETTE["green"], "Validation accuracy")
    draw_line_plot(draw, train_loss, loss_box, 0.0, max_loss, PALETTE["orange"], "Training loss")
    draw_line_plot(draw, val_loss, loss_box, 0.0, max_loss, PALETTE["red"], "Validation loss")

    legends = [
        (220, 870, PALETTE["blue"], "Training accuracy"),
        (490, 870, PALETTE["green"], "Validation accuracy"),
        (1090, 870, PALETTE["orange"], "Training loss"),
        (1340, 870, PALETTE["red"], "Validation loss"),
    ]
    for x, y, color, label in legends:
        draw.line((x, y + 12, x + 45, y + 12), fill=color, width=5)
        draw.text((x + 58, y), label, font=FONT_SMALL, fill=PALETTE["ink"])

    best_epoch = int(history["val_loss"].idxmin()) + 1
    best_val_loss = float(history["val_loss"].min())
    best_val_acc = float(history.loc[history["val_loss"].idxmin(), "val_accuracy"])
    summary = (
        f"Epochs: {len(history)}    Best epoch: {best_epoch}    "
        f"Best val accuracy: {best_val_acc:.4f}    Best val loss: {best_val_loss:.4f}"
    )
    rounded_box(draw, (245, 965, 1555, 1045), fill=PALETTE["light"], radius=14)
    draw_centered_text(draw, (265, 975, 1535, 1035), summary, FONT_BODY, fill=PALETTE["ink"])
    return save(img, "figure_3_training_accuracy_loss.png")


def generate_prediction_summary_figure():
    if not PREDICTIONS_CSV.exists():
        if PREDICTIONS_PNG.exists():
            FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            target = FIGURES_DIR / "figure_4_prediction_summary.png"
            shutil.copy2(PREDICTIONS_PNG, target)
            return target
        raise FileNotFoundError(f"Missing predictions CSV: {PREDICTIONS_CSV}")

    predictions = pd.read_csv(PREDICTIONS_CSV)
    if predictions.empty:
        raise RuntimeError("Predictions CSV is empty.")

    img, draw = figure_canvas(
        "Figure 4. Prediction Summary",
        "The model predicts the speed class of each raw I/Q packet and reports confidence.",
    )

    row_indices = predictions["row_index"].to_numpy(dtype=float)
    pred_ids = predictions["predicted_class_id"].to_numpy(dtype=int)
    confidence = predictions["confidence"].to_numpy(dtype=float)
    labels = [CLASS_LABELS[name] for name in CLASS_NAMES]

    scatter_box = (190, 240, 1160, 610)
    conf_box = (190, 735, 1160, 1030)
    bar_box = (1280, 320, 1665, 910)

    draw.rectangle(scatter_box, outline=PALETTE["line"], width=2)
    draw.text((70, 205), "Predicted class", font=FONT_SMALL, fill=PALETTE["muted"])
    class_y = {}
    for idx, label in enumerate(labels):
        y = scatter_box[3] - idx / max(len(CLASS_NAMES) - 1, 1) * (scatter_box[3] - scatter_box[1])
        class_y[idx] = y
        draw.line((scatter_box[0], y, scatter_box[2], y), fill=(230, 235, 244), width=1)
        draw.text((70, y - 10), label, font=FONT_TINY, fill=PALETTE["muted"])
    draw.text(
        ((scatter_box[0] + scatter_box[2]) / 2 - 48, scatter_box[3] + 34),
        "Packet row",
        font=FONT_SMALL,
        fill=PALETTE["muted"],
    )

    max_points = 1400
    if len(predictions) > max_points:
        sample_idx = np.linspace(0, len(predictions) - 1, max_points).astype(int)
    else:
        sample_idx = np.arange(len(predictions))

    x_min, x_max = float(row_indices.min()), float(row_indices.max())
    x_span = max(x_max - x_min, 1.0)
    for i in sample_idx:
        x = scatter_box[0] + (row_indices[i] - x_min) / x_span * (scatter_box[2] - scatter_box[0])
        y = class_y.get(int(pred_ids[i]), scatter_box[3])
        color = CLASS_COLORS[pred_ids[i] % len(CLASS_COLORS)]
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)

    plot_axes(draw, conf_box, "Packet row", "Confidence", 0.0, 1.05, y_ticks=5)
    rolling_window = min(50, max(1, len(confidence) // 10))
    rolling = pd.Series(confidence).rolling(rolling_window, min_periods=1).mean().to_numpy(dtype=float)
    conf_points = []
    for idx, value in enumerate(rolling):
        x = conf_box[0] + (row_indices[idx] - x_min) / x_span * (conf_box[2] - conf_box[0])
        y = conf_box[3] - value / 1.05 * (conf_box[3] - conf_box[1])
        conf_points.append((x, y))
    if len(conf_points) > 1:
        draw.line(conf_points, fill=PALETTE["teal"], width=4)

    counts = (
        predictions["predicted_class_name"]
        .value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
        .to_numpy(dtype=int)
    )
    rounded_box(draw, (1210, 210, 1730, 1010), fill=PALETTE["light"], radius=16)
    draw.text((1270, 240), "Class distribution", font=FONT_HEAD, fill=PALETTE["ink"])
    max_count = max(int(counts.max()), 1)
    bar_h = 38
    gap = 50
    for idx, count in enumerate(counts):
        y = bar_box[1] + idx * (bar_h + gap)
        color = CLASS_COLORS[idx]
        label = CLASS_LABELS[CLASS_NAMES[idx]]
        draw.text((bar_box[0], y + 7), label, font=FONT_TINY, fill=PALETTE["muted"])
        bar_x = bar_box[0] + 125
        max_bar_w = bar_box[2] - bar_x - 60
        width = max_bar_w * count / max_count
        draw.rounded_rectangle(
            (bar_x, y, bar_x + max(width, 2), y + bar_h),
            radius=10,
            fill=color,
        )
        draw.text((bar_box[2] - 45, y + 7), str(count), font=FONT_TINY, fill=PALETTE["ink"])

    majority_idx = int(np.argmax(counts))
    summary = (
        f"Rows predicted: {len(predictions)}    Majority class: "
        f"{CLASS_LABELS[CLASS_NAMES[majority_idx]]}    "
        f"Mean confidence: {float(np.mean(confidence)):.4f}"
    )
    draw_centered_text(draw, (155, 1060, 1670, 1120), summary, FONT_BODY, fill=PALETTE["ink"])
    return save(img, "figure_4_prediction_summary.png")


def main():
    generated = [
        generate_architecture_figure(),
        generate_preprocessing_figure(),
        generate_training_curves_figure(),
        generate_prediction_summary_figure(),
    ]
    print("Generated figures:")
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
