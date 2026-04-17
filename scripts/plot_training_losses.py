import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt


LOSS_PATTERN = re.compile(
    r"Epoch \[(?P<epoch>\d+)/(?P<total_epochs>\d+)\] "
    r"loss : (?P<loss>[-+0-9.eE]+), "
    r"loss_l1 : (?P<loss_l1>[-+0-9.eE]+), "
    r"loss_l2 : (?P<loss_l2>[-+0-9.eE]+)"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract loss values from a training log and plot loss, L1, and L2 in separate figures."
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path("log_22_4_train"),
        help="Training log file to parse.",
    )
    parser.add_argument(
        "--csv-file",
        type=Path,
        default=None,
        help="Optional output CSV path. Defaults to <log-file>_losses.csv.",
    )
    parser.add_argument(
        "--plot-file",
        type=Path,
        default=None,
        help="Optional base output image path. Defaults to <log-file>_{loss,loss_l1,loss_l2}.png.",
    )
    return parser.parse_args()


def extract_loss_rows(log_path):
    text = log_path.read_text(errors="replace")
    rows = []
    seen_epochs = set()

    for match in LOSS_PATTERN.finditer(text):
        epoch = int(match.group("epoch"))
        if epoch in seen_epochs:
            continue
        seen_epochs.add(epoch)
        rows.append(
            {
                "epoch": epoch,
                "total_epochs": int(match.group("total_epochs")),
                "loss": float(match.group("loss")),
                "loss_l1": float(match.group("loss_l1")),
                "loss_l2": float(match.group("loss_l2")),
            }
        )

    rows.sort(key=lambda row: row["epoch"])
    return rows


def write_csv(rows, csv_path):
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "total_epochs", "loss", "loss_l1", "loss_l2"])
        writer.writeheader()
        writer.writerows(rows)


def build_plot_paths(log_file, plot_file):
    if plot_file is None:
        base_dir = log_file.parent
        base_name = log_file.name
    else:
        base_dir = plot_file.parent
        base_name = plot_file.stem

    return {
        "loss": base_dir / f"{base_name}_loss.png",
        "loss_l1": base_dir / f"{base_name}_loss_l1.png",
        "loss_l2": base_dir / f"{base_name}_loss_l2.png",
    }


def plot_metric(rows, plot_path, key, label, title):
    epochs = [row["epoch"] for row in rows]
    values = [row[key] for row in rows]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, values, label=label, linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss Value (log scale)")
    plt.yscale("log")
    plt.title(f"{title} (Log Scale)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close()


def main():
    args = parse_args()
    if not args.log_file.exists():
        raise FileNotFoundError(f"Log file not found: {args.log_file}")

    csv_path = args.csv_file or args.log_file.with_name(f"{args.log_file.name}_losses.csv")
    plot_paths = build_plot_paths(args.log_file, args.plot_file)

    rows = extract_loss_rows(args.log_file)
    if not rows:
        raise ValueError(f"No epoch loss lines matching the expected format were found in {args.log_file}")

    write_csv(rows, csv_path)
    plot_metric(rows, plot_paths["loss"], "loss", "Loss", title=f"Loss Curve: {args.log_file.name}")
    plot_metric(rows, plot_paths["loss_l1"], "loss_l1", "L1 Loss", title=f"L1 Loss Curve: {args.log_file.name}")
    plot_metric(rows, plot_paths["loss_l2"], "loss_l2", "L2 Loss", title=f"L2 Loss Curve: {args.log_file.name}")

    print(f"Parsed {len(rows)} epochs from {args.log_file}")
    print(f"Wrote CSV: {csv_path}")
    print(f"Wrote plot: {plot_paths['loss']}")
    print(f"Wrote plot: {plot_paths['loss_l1']}")
    print(f"Wrote plot: {plot_paths['loss_l2']}")


if __name__ == "__main__":
    main()
