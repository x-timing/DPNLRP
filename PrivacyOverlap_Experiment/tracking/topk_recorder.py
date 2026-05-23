"""Record privacy/nonprivacy FFN top-k traces and their overlap."""

import csv
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


class PrivacyOverlapTraceRecorder:
    """Recorder for paired privacy and nonprivacy top-k neuron traces."""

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
        privacy_cmap="Reds",
        nonprivacy_cmap="Blues",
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
        self.privacy_cmap = privacy_cmap
        self.nonprivacy_cmap = nonprivacy_cmap
        self.trace_steps_written = 0
        self.privacy_records_written = 0
        self.nonprivacy_records_written = 0
        self.overlap_records_written = 0

        self.tracking_dir = os.path.join(output_dir, "tracking")
        self.figure_dir = os.path.join(output_dir, "figures")
        self.privacy_figure_dir = os.path.join(self.figure_dir, "privacy")
        self.nonprivacy_figure_dir = os.path.join(self.figure_dir, "nonprivacy")
        self.overlap_figure_dir = os.path.join(self.figure_dir, "overlap")
        for path in (
            self.tracking_dir,
            self.privacy_figure_dir,
            self.nonprivacy_figure_dir,
            self.overlap_figure_dir,
        ):
            os.makedirs(path, exist_ok=True)

        self.privacy_csv_path = os.path.join(self.tracking_dir, "privacy_topk_trace.csv")
        self.nonprivacy_csv_path = os.path.join(self.tracking_dir, "nonprivacy_topk_trace.csv")
        self.overlap_csv_path = os.path.join(self.tracking_dir, "overlap_trace.csv")
        self.summary_csv_path = os.path.join(self.tracking_dir, "overlap_summary_by_layer.csv")
        self.summary_json_path = os.path.join(self.tracking_dir, "overlap_summary.json")
        self.metadata_path = os.path.join(self.tracking_dir, "metadata.json")

        self._init_topk_csv(self.privacy_csv_path)
        self._init_topk_csv(self.nonprivacy_csv_path)
        with open(self.overlap_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "trace_step",
                "optimizer_step",
                "batch_idx",
                "layer",
                "privacy_k",
                "nonprivacy_k",
                "intersection",
                "union",
                "overlap_at_k",
                "jaccard",
                "expected_random_overlap_at_k",
                "num_privacy_tokens",
                "num_nonprivacy_tokens",
            ])

        self._write_metadata()

    @staticmethod
    def _init_topk_csv(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "trace_step",
                "optimizer_step",
                "batch_idx",
                "layer",
                "rank",
                "neuron_id",
                "score",
                "num_selected_tokens",
            ])

    def _write_metadata(self):
        payload = {
            "run_name": self.run_name,
            "num_layers": self.num_layers,
            "top_k_ratio": self.top_k_ratio,
            "score_reduce": self.score_reduce,
            "privacy_type": self.privacy_type,
            "trace_steps_written": self.trace_steps_written,
            "privacy_records_written": self.privacy_records_written,
            "nonprivacy_records_written": self.nonprivacy_records_written,
            "overlap_records_written": self.overlap_records_written,
            "privacy_topk_csv": self.privacy_csv_path,
            "nonprivacy_topk_csv": self.nonprivacy_csv_path,
            "overlap_csv": self.overlap_csv_path,
            "overlap_summary_csv": self.summary_csv_path,
            "overlap_summary_json": self.summary_json_path,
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

    @staticmethod
    def _topk_rows(trace_step, optimizer_step, batch_idx, topk_by_layer, num_selected_tokens):
        rows = []
        for layer_idx, layer_topk in enumerate(topk_by_layer):
            indices = layer_topk["indices"].detach().cpu().tolist()
            scores = layer_topk["scores"].detach().cpu().tolist()
            order = sorted(range(len(indices)), key=lambda i: scores[i], reverse=True)
            for rank, item_idx in enumerate(order, start=1):
                rows.append([
                    int(trace_step),
                    int(optimizer_step),
                    int(batch_idx),
                    int(layer_idx),
                    int(rank),
                    int(indices[item_idx]),
                    float(scores[item_idx]),
                    int(num_selected_tokens),
                ])
        return rows

    def _write_topk(self, path, rows):
        if not rows:
            return
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

    @staticmethod
    def _overlap_rows(
        trace_step,
        optimizer_step,
        batch_idx,
        privacy_topk_by_layer,
        num_privacy_tokens,
        nonprivacy_topk_by_layer,
        num_nonprivacy_tokens,
    ):
        rows = []
        num_layers = min(len(privacy_topk_by_layer), len(nonprivacy_topk_by_layer))
        for layer_idx in range(num_layers):
            privacy_layer = privacy_topk_by_layer[layer_idx]
            nonprivacy_layer = nonprivacy_topk_by_layer[layer_idx]
            privacy_set = set(privacy_layer["indices"].detach().cpu().tolist())
            nonprivacy_set = set(nonprivacy_layer["indices"].detach().cpu().tolist())
            if not privacy_set or not nonprivacy_set:
                continue

            intersection = len(privacy_set & nonprivacy_set)
            union = len(privacy_set | nonprivacy_set)
            privacy_k = len(privacy_set)
            nonprivacy_k = len(nonprivacy_set)
            denom = max(1, min(privacy_k, nonprivacy_k))
            overlap_at_k = intersection / denom
            jaccard = intersection / union if union > 0 else 0.0
            total_neurons = int(privacy_layer.get("total_neurons", 0) or 0)
            expected_random = (nonprivacy_k / total_neurons) if total_neurons > 0 else 0.0

            rows.append([
                int(trace_step),
                int(optimizer_step),
                int(batch_idx),
                int(layer_idx),
                int(privacy_k),
                int(nonprivacy_k),
                int(intersection),
                int(union),
                float(overlap_at_k),
                float(jaccard),
                float(expected_random),
                int(num_privacy_tokens),
                int(num_nonprivacy_tokens),
            ])
        return rows

    def record_pair(
        self,
        optimizer_step,
        batch_idx,
        privacy_topk_by_layer,
        num_privacy_tokens,
        nonprivacy_topk_by_layer,
        num_nonprivacy_tokens,
    ):
        if num_privacy_tokens <= 0 or num_nonprivacy_tokens <= 0:
            return

        trace_step = self.trace_steps_written
        privacy_rows = self._topk_rows(
            trace_step,
            optimizer_step,
            batch_idx,
            privacy_topk_by_layer,
            num_privacy_tokens,
        )
        nonprivacy_rows = self._topk_rows(
            trace_step,
            optimizer_step,
            batch_idx,
            nonprivacy_topk_by_layer,
            num_nonprivacy_tokens,
        )
        overlap_rows = self._overlap_rows(
            trace_step,
            optimizer_step,
            batch_idx,
            privacy_topk_by_layer,
            num_privacy_tokens,
            nonprivacy_topk_by_layer,
            num_nonprivacy_tokens,
        )
        if not privacy_rows or not nonprivacy_rows or not overlap_rows:
            return

        self._write_topk(self.privacy_csv_path, privacy_rows)
        self._write_topk(self.nonprivacy_csv_path, nonprivacy_rows)
        with open(self.overlap_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(overlap_rows)

        self.privacy_records_written += len(privacy_rows)
        self.nonprivacy_records_written += len(nonprivacy_rows)
        self.overlap_records_written += len(overlap_rows)
        self.trace_steps_written += 1

    def _normalize(self, values, mode, label_prefix):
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
                return values, f"{label_prefix} Score (log1p raw)"
            return values, f"{label_prefix} Score (raw)"

        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return np.zeros_like(values, dtype=np.float32), f"{label_prefix} Score (normalized)"
        vmin = float(np.min(finite))
        vmax = float(np.percentile(finite, self.vmax_percentile))
        if vmax <= vmin:
            vmax = float(np.max(finite))
        if vmax <= vmin:
            return np.zeros_like(values, dtype=np.float32), f"{label_prefix} Score (normalized)"
        clipped = np.clip(values, vmin, vmax)
        normalized = (clipped - vmin) / (vmax - vmin)
        label = f"{label_prefix} Score ({transform_label}normalized, p{self.vmax_percentile:g} clip)"
        return normalized.astype(np.float32, copy=False), label

    def _plot_heatmaps_for_csv(self, csv_path, figure_dir, title_prefix, colorbar_prefix, cmap):
        by_layer = defaultdict(list)
        with open(csv_path, "r", encoding="utf-8") as f:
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
            display_scores, colorbar_label = self._normalize(
                scores,
                self.normalize_for_plot,
                colorbar_prefix,
            )

            fig, ax = plt.subplots(figsize=(8, 6), dpi=200)
            scatter = ax.scatter(
                x_steps,
                y_neurons,
                c=display_scores,
                marker="s",
                s=self.marker_size,
                linewidths=0,
                alpha=self.marker_alpha,
                cmap=cmap,
                vmin=0 if self.normalize_for_plot != "none" else None,
                vmax=1 if self.normalize_for_plot != "none" else None,
                rasterized=True,
            )
            ax.set_title(f"Layer {layer_idx} Top-K {title_prefix} Trace")
            ax.set_xlabel("Training Steps")
            ax.set_ylabel("Neuron Index")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
            ax.margins(x=0.02, y=0.02)

            cbar = fig.colorbar(scatter, ax=ax)
            cbar.set_label(colorbar_label)
            fig.tight_layout()
            out_path = os.path.join(figure_dir, f"layer_{layer_idx:02d}_topk_heatmap.png")
            fig.savefig(out_path)
            plt.close(fig)

    def plot_overlap(self):
        rows = self._read_overlap_rows()
        if not rows:
            print("No overlap records were written; skipping overlap plotting.")
            return

        by_layer = defaultdict(list)
        for row in rows:
            by_layer[int(row["layer"])].append(row)

        layers = []
        overlap_means = []
        jaccard_means = []
        random_means = []
        for layer_idx in range(self.num_layers):
            layer_rows = by_layer.get(layer_idx, [])
            if not layer_rows:
                continue
            layers.append(layer_idx)
            overlap_means.append(float(np.mean([float(row["overlap_at_k"]) for row in layer_rows])))
            jaccard_means.append(float(np.mean([float(row["jaccard"]) for row in layer_rows])))
            random_means.append(
                float(np.mean([float(row["expected_random_overlap_at_k"]) for row in layer_rows]))
            )

        if not layers:
            print("No valid layer overlap records were written; skipping overlap plotting.")
            return

        fig, ax = plt.subplots(figsize=(10, 5), dpi=200)
        ax.plot(layers, overlap_means, marker="o", label="Overlap@K")
        ax.plot(layers, jaccard_means, marker="s", label="Jaccard")
        ax.plot(layers, random_means, linestyle="--", label="Random Overlap@K")
        ax.set_title("Privacy vs Nonprivacy Top-K FFN Channel Overlap")
        ax.set_xlabel("Layer")
        ax.set_ylabel("Mean Overlap")
        ax.set_ylim(0, 1)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        out_path = os.path.join(self.overlap_figure_dir, "overlap_by_layer.png")
        fig.savefig(out_path)
        plt.close(fig)

    def _read_overlap_rows(self):
        rows = []
        if not os.path.exists(self.overlap_csv_path):
            return rows
        with open(self.overlap_csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows.extend(reader)
        return rows

    @staticmethod
    def _summarize_rows(rows):
        if not rows:
            return None

        overlap_values = np.array([float(row["overlap_at_k"]) for row in rows], dtype=np.float64)
        jaccard_values = np.array([float(row["jaccard"]) for row in rows], dtype=np.float64)
        random_values = np.array(
            [float(row["expected_random_overlap_at_k"]) for row in rows],
            dtype=np.float64,
        )
        intersections = np.array([int(row["intersection"]) for row in rows], dtype=np.int64)
        unions = np.array([int(row["union"]) for row in rows], dtype=np.int64)
        privacy_tokens = np.array([int(row["num_privacy_tokens"]) for row in rows], dtype=np.int64)
        nonprivacy_tokens = np.array([int(row["num_nonprivacy_tokens"]) for row in rows], dtype=np.int64)

        mean_random = float(np.mean(random_values))
        mean_overlap = float(np.mean(overlap_values))
        return {
            "records": int(len(rows)),
            "mean_overlap_at_k": mean_overlap,
            "mean_jaccard": float(np.mean(jaccard_values)),
            "mean_expected_random_overlap_at_k": mean_random,
            "mean_excess_overlap_at_k": float(mean_overlap - mean_random),
            "overlap_lift_vs_random": float(mean_overlap / mean_random) if mean_random > 0 else None,
            "total_intersection": int(np.sum(intersections)),
            "total_union": int(np.sum(unions)),
            "mean_privacy_tokens_per_trace": float(np.mean(privacy_tokens)),
            "mean_nonprivacy_tokens_per_trace": float(np.mean(nonprivacy_tokens)),
        }

    def summarize_overlap(self):
        rows = self._read_overlap_rows()
        if not rows:
            print("No overlap records were written; skipping overlap summary.")
            return None

        by_layer = defaultdict(list)
        for row in rows:
            by_layer[int(row["layer"])].append(row)

        layer_summaries = []
        for layer_idx in range(self.num_layers):
            summary = self._summarize_rows(by_layer.get(layer_idx, []))
            if summary is None:
                continue
            summary["layer"] = int(layer_idx)
            layer_summaries.append(summary)

        overall = self._summarize_rows(rows)
        payload = {
            "run_name": self.run_name,
            "top_k_ratio": self.top_k_ratio,
            "score_reduce": self.score_reduce,
            "privacy_type": self.privacy_type,
            "trace_steps_written": self.trace_steps_written,
            "overall": overall,
            "by_layer": layer_summaries,
        }

        columns = [
            "layer",
            "records",
            "mean_overlap_at_k",
            "mean_jaccard",
            "mean_expected_random_overlap_at_k",
            "mean_excess_overlap_at_k",
            "overlap_lift_vs_random",
            "total_intersection",
            "total_union",
            "mean_privacy_tokens_per_trace",
            "mean_nonprivacy_tokens_per_trace",
        ]
        with open(self.summary_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for summary in layer_summaries:
                writer.writerow({column: summary.get(column) for column in columns})

        with open(self.summary_json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        self._write_metadata()
        return payload

    def plot_all(self):
        if self.trace_steps_written == 0:
            print("No paired top-k trace records were written; skipping plotting.")
            return
        self._plot_heatmaps_for_csv(
            self.privacy_csv_path,
            self.privacy_figure_dir,
            "Privacy",
            "Privacy Relevance",
            self.privacy_cmap,
        )
        self._plot_heatmaps_for_csv(
            self.nonprivacy_csv_path,
            self.nonprivacy_figure_dir,
            "Nonprivacy",
            "Nonprivacy Relevance",
            self.nonprivacy_cmap,
        )
        self.plot_overlap()
        self._write_metadata()

    def close(self):
        self._write_metadata()
        self.summarize_overlap()
        if self.plot_after_train:
            self.plot_all()
