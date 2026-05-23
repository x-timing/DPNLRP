"""Record and plot top-k privacy neuron traces."""

import csv
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


class TopKNeuronTraceRecorder:
    """Append-only recorder for per-step, per-layer top-k neuron scores."""

    def __init__(
        self,
        output_dir,
        run_name,
        num_layers,
        top_k_ratio,
        score_reduce,
        privacy_type,
        normalize_for_plot="per_layer",
        plot_after_train=True,
        plot_top_n_per_step=100,
        plot_score_transform="log1p",
        vmax_percentile=99,
        marker_size=1.5,
        marker_alpha=0.75,
        cmap="Blues",
    ):
        self.output_dir = output_dir
        self.run_name = run_name
        self.num_layers = int(num_layers)
        self.top_k_ratio = float(top_k_ratio)
        self.score_reduce = score_reduce
        self.privacy_type = privacy_type
        self.normalize_for_plot = normalize_for_plot
        self.plot_after_train = bool(plot_after_train)
        self.plot_top_n_per_step = plot_top_n_per_step
        self.plot_score_transform = plot_score_transform
        self.vmax_percentile = float(vmax_percentile)
        self.marker_size = float(marker_size)
        self.marker_alpha = float(marker_alpha)
        self.cmap = cmap
        self.records_written = 0
        self.privacy_steps_written = 0

        self.tracking_dir = os.path.join(output_dir, "tracking")
        self.figure_dir = os.path.join(output_dir, "figures")
        os.makedirs(self.tracking_dir, exist_ok=True)
        os.makedirs(self.figure_dir, exist_ok=True)

        self.csv_path = os.path.join(self.tracking_dir, "topk_trace.csv")
        self.metadata_path = os.path.join(self.tracking_dir, "metadata.json")
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "trace_step",
                "optimizer_step",
                "batch_idx",
                "layer",
                "rank",
                "neuron_id",
                "score",
                "num_privacy_tokens",
            ])

        self._write_metadata()

    def _write_metadata(self):
        payload = {
            "run_name": self.run_name,
            "num_layers": self.num_layers,
            "top_k_ratio": self.top_k_ratio,
            "score_reduce": self.score_reduce,
            "privacy_type": self.privacy_type,
            "records_written": self.records_written,
            "privacy_steps_written": self.privacy_steps_written,
            "topk_trace_csv": self.csv_path,
            "figure_dir": self.figure_dir,
            "normalize_for_plot": self.normalize_for_plot,
            "plot_after_train": self.plot_after_train,
            "plot_top_n_per_step": self.plot_top_n_per_step,
            "plot_score_transform": self.plot_score_transform,
            "vmax_percentile": self.vmax_percentile,
            "marker_size": self.marker_size,
            "marker_alpha": self.marker_alpha,
        }
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def record(self, optimizer_step, batch_idx, topk_by_layer, num_privacy_tokens):
        if num_privacy_tokens <= 0:
            return
        if not topk_by_layer:
            return

        rows = []
        trace_step = self.privacy_steps_written
        for layer_idx, layer_topk in enumerate(topk_by_layer):
            indices = layer_topk["indices"].detach().cpu().tolist()
            scores = layer_topk["scores"].detach().cpu().tolist()
            order = sorted(range(len(indices)), key=lambda i: scores[i], reverse=True)
            for rank, item_idx in enumerate(order, start=1):
                rows.append([
                    trace_step,
                    int(optimizer_step),
                    int(batch_idx),
                    int(layer_idx),
                    int(rank),
                    int(indices[item_idx]),
                    float(scores[item_idx]),
                    int(num_privacy_tokens),
                ])

        if not rows:
            return

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        self.records_written += len(rows)
        self.privacy_steps_written += 1

    def _normalize(self, values, mode):
        values = np.asarray(values, dtype=np.float32)
        if self.plot_score_transform == "log1p":
            values = np.log1p(np.maximum(values, 0))
            transform_label = "log1p, "
        elif self.plot_score_transform == "none":
            transform_label = ""
        else:
            raise ValueError(
                f"Unsupported plot_score_transform={self.plot_score_transform!r}; expected 'none' or 'log1p'"
            )

        if mode == "none":
            if self.plot_score_transform == "log1p":
                return values, "Privacy Relevance Score (log1p raw)"
            return values, "Privacy Relevance Score (raw)"

        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return np.zeros_like(values, dtype=np.float32), "Privacy Relevance Score (normalized)"
        vmin = float(np.min(finite))
        vmax = float(np.percentile(finite, self.vmax_percentile))
        if vmax <= vmin:
            vmax = float(np.max(finite))
        if vmax <= vmin:
            return np.zeros_like(values, dtype=np.float32), "Privacy Relevance Score (normalized)"
        clipped = np.clip(values, vmin, vmax)
        normalized = (clipped - vmin) / (vmax - vmin)
        label = f"Privacy Relevance Score ({transform_label}normalized, p{self.vmax_percentile:g} clip)"
        return normalized.astype(np.float32, copy=False), label

    def plot_heatmaps(self):
        if self.privacy_steps_written == 0 or not os.path.exists(self.csv_path):
            print("No privacy top-k trace records were written; skipping heatmap plotting.")
            return

        by_layer = defaultdict(list)
        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                by_layer[int(row["layer"])].append(row)

        for layer_idx in range(self.num_layers):
            rows = by_layer.get(layer_idx, [])
            if not rows:
                continue

            if self.plot_top_n_per_step is not None:
                top_n = int(self.plot_top_n_per_step)
                if top_n > 0:
                    rows = [row for row in rows if int(row["rank"]) <= top_n]
                if not rows:
                    continue

            x_steps = np.array([int(row["optimizer_step"]) for row in rows], dtype=np.int64)
            y_neurons = np.array([int(row["neuron_id"]) for row in rows], dtype=np.int64)
            scores = np.array([float(row["score"]) for row in rows], dtype=np.float32)
            display_scores, colorbar_label = self._normalize(scores, self.normalize_for_plot)

            fig, ax = plt.subplots(figsize=(8, 6), dpi=200)
            scatter = ax.scatter(
                x_steps,
                y_neurons,
                c=display_scores,
                marker="s",
                s=self.marker_size,
                linewidths=0,
                alpha=self.marker_alpha,
                cmap=self.cmap,
                vmin=0 if self.normalize_for_plot != "none" else None,
                vmax=1 if self.normalize_for_plot != "none" else None,
                rasterized=True,
            )
            ax.set_title(f"Layer {layer_idx} Top-K Privacy Relevance Trace")
            ax.set_xlabel("Training Steps")
            ax.set_ylabel("Neuron Index")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
            ax.margins(x=0.02, y=0.02)

            cbar = fig.colorbar(scatter, ax=ax)
            cbar.set_label(colorbar_label)
            fig.tight_layout()
            out_path = os.path.join(self.figure_dir, f"layer_{layer_idx:02d}_topk_heatmap.png")
            fig.savefig(out_path)
            plt.close(fig)

        self._write_metadata()

    def close(self):
        self._write_metadata()
        if self.plot_after_train:
            self.plot_heatmaps()
