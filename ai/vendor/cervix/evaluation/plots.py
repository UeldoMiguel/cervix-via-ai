"""Figuras de avaliacao: calibracao, varredura de limiar e painel geral."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.calibration import calibration_curve as sk_calibration_curve
from sklearn.metrics import (
    auc, average_precision_score, confusion_matrix, precision_recall_curve,
    roc_curve,
)

from .metrics import binary_metrics

def plot_calibration_curve(
    targets: np.ndarray,
    probabilities: np.ndarray,
    output_dir: Path,
    val_targets: np.ndarray | None = None,
    val_probs: np.ndarray | None = None,
) -> None:
    
    if len(np.unique(targets)) < 2:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Calibração perfeita")
    if val_targets is not None and val_probs is not None and len(np.unique(val_targets)) == 2:
        prob_true_v, prob_pred_v = sk_calibration_curve(val_targets, val_probs, n_bins=10, strategy="quantile")
        ax.plot(prob_pred_v, prob_true_v, marker="o", linewidth=2, color="tab:blue", label="Validação")
        ax.fill_between(prob_pred_v, prob_true_v, prob_pred_v, alpha=0.10, color="tab:blue")
    prob_true, prob_pred = sk_calibration_curve(targets, probabilities, n_bins=10, strategy="quantile")
    ax.plot(prob_pred, prob_true, marker="s", linewidth=2, color="tab:orange", label="Teste")
    ax.fill_between(prob_pred, prob_true, prob_pred, alpha=0.10, color="tab:orange")
    ax.set_xlabel("Probabilidade predita")
    ax.set_ylabel("Frequência observada")
    ax.set_title("Curva de Calibração (Reliability Diagram) — Validação vs Teste")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "calibration_curve.png", dpi=200)
    plt.show()
    plt.close()

    # versão interativa
    fig_go = go.Figure()
    fig_go.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                line=dict(dash="dash"), name="Perfeito"))
    if val_targets is not None and val_probs is not None and len(np.unique(val_targets)) == 2:
        fig_go.add_trace(go.Scatter(x=prob_pred_v.tolist(), y=prob_true_v.tolist(),
                                    mode="lines+markers", name="Validação"))
    fig_go.add_trace(go.Scatter(x=prob_pred.tolist(), y=prob_true.tolist(),
                                mode="lines+markers", name="Teste"))
    fig_go.update_layout(title="Curva de Calibração — Validação vs Teste",
                         xaxis_title="Probabilidade predita",
                         yaxis_title="Frequência observada")
    fig_go.write_html(output_dir / "calibration_curve.html")


def plot_threshold_sweep(
    targets: np.ndarray,
    probabilities: np.ndarray,
    best_threshold: float,
    output_dir: Path,
    val_targets: np.ndarray | None = None,
    val_probs: np.ndarray | None = None,
) -> None:
    
    if len(np.unique(targets)) < 2:
        return
    thresholds = np.arange(0.05, 0.951, 0.01)
    f1s, senss, specs = [], [], []
    for t in thresholds:
        m = binary_metrics(targets, probabilities, float(t))
        f1s.append(m["f1"])
        senss.append(m["sensitivity_recall"])
        specs.append(m["specificity"])

    has_val_sweep = val_targets is not None and val_probs is not None and len(np.unique(val_targets)) == 2
    if has_val_sweep:
        f1s_v, senss_v, specs_v = [], [], []
        for t in thresholds:
            m = binary_metrics(val_targets, val_probs, float(t))
            f1s_v.append(m["f1"])
            senss_v.append(m["sensitivity_recall"])
            specs_v.append(m["specificity"])
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        for ax, (f1_data, sens_data, spec_data), title in zip(
            axes,
            [(f1s_v, senss_v, specs_v), (f1s, senss, specs)],
            ["Validação", "Teste"],
        ):
            ax.plot(thresholds, f1_data,   linewidth=2, label="F1")
            ax.plot(thresholds, sens_data, linewidth=2, label="Sensibilidade (Recall)")
            ax.plot(thresholds, spec_data, linewidth=2, label="Especificidade")
            ax.axvline(best_threshold, color="black", linestyle="--",
                       label=f"Threshold ótimo ({best_threshold:.2f})")
            ax.set_xlabel("Threshold"); ax.set_ylabel("Valor da métrica")
            ax.set_title(f"Métricas × Threshold — {title}")
            ax.legend(); ax.grid(alpha=0.3)
        plt.suptitle("Métricas × Threshold — Validação vs Teste", fontsize=14)
    else:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(thresholds, f1s,   linewidth=2, label="F1")
        ax.plot(thresholds, senss, linewidth=2, label="Sensibilidade (Recall)")
        ax.plot(thresholds, specs, linewidth=2, label="Especificidade")
        ax.axvline(best_threshold, color="black", linestyle="--",
                   label=f"Threshold ótimo ({best_threshold:.2f})")
        ax.set_xlabel("Threshold"); ax.set_ylabel("Valor da métrica")
        ax.set_title("Métricas × Threshold — Teste")
        ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "threshold_sweep.png", dpi=200)
    plt.show()
    plt.close()

    # interativo
    fig_go = go.Figure()
    if has_val_sweep:
        fig_go.add_trace(go.Scatter(x=thresholds.tolist(), y=f1s_v,   mode="lines", name="F1 (Val)", line=dict(dash="dot")))
        fig_go.add_trace(go.Scatter(x=thresholds.tolist(), y=senss_v, mode="lines", name="Sens. (Val)", line=dict(dash="dot")))
        fig_go.add_trace(go.Scatter(x=thresholds.tolist(), y=specs_v, mode="lines", name="Spec. (Val)", line=dict(dash="dot")))
    fig_go.add_trace(go.Scatter(x=thresholds.tolist(), y=f1s,   mode="lines", name="F1 (Teste)"))
    fig_go.add_trace(go.Scatter(x=thresholds.tolist(), y=senss, mode="lines", name="Sensibilidade (Teste)"))
    fig_go.add_trace(go.Scatter(x=thresholds.tolist(), y=specs, mode="lines", name="Especificidade (Teste)"))
    fig_go.add_vline(x=best_threshold, line_dash="dash", annotation_text=f"Threshold={best_threshold:.2f}")
    fig_go.update_layout(title="Métricas × Threshold — Validação vs Teste",
                         xaxis_title="Threshold", yaxis_title="Métrica")
    fig_go.write_html(output_dir / "threshold_sweep.html")


def generate_plots(
    history: list[dict],
    case_targets: np.ndarray,
    case_probabilities: np.ndarray,
    output_dir: str | Path,
    threshold: float = 0.50,
    results: dict | None = None,
    val_targets: np.ndarray | None = None,
    val_probs: np.ndarray | None = None,
) -> None:
    output_dir = Path(output_dir)

    # --- Progresso de treino ---
    history_df = pd.DataFrame(history)
    losses     = history_df["train_loss"].tolist()
    val_aucs   = [h["val_case_metrics"].get("roc_auc", float("nan")) for h in history]
    val_f1s    = [h["val_case_metrics"].get("f1",      float("nan")) for h in history]
    val_senss  = [h["val_case_metrics"].get("sensitivity_recall", float("nan")) for h in history]
    val_specs  = [h["val_case_metrics"].get("specificity",        float("nan")) for h in history]
    tr_aucs    = [h.get("train_case_metrics", {}).get("roc_auc", float("nan")) for h in history]
    tr_f1s     = [h.get("train_case_metrics", {}).get("f1",      float("nan")) for h in history]
    tr_senss   = [h.get("train_case_metrics", {}).get("sensitivity_recall", float("nan")) for h in history]
    tr_specs   = [h.get("train_case_metrics", {}).get("specificity",        float("nan")) for h in history]
    epochs_ax  = range(1, len(history) + 1)
    has_tr     = any(np.isfinite(v) for v in tr_aucs)

    # painel 2×3: Loss | AUC | F1 / Sens | Spec | (vazio)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # linha 0 — Loss
    axes[0, 0].plot(epochs_ax, losses, marker="o", linewidth=2, color="tab:red", label="Treino")
    axes[0, 0].set_title("Training Loss"); axes[0, 0].set_xlabel("Época"); axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend()

    # linha 0 — AUC
    if has_tr:
        axes[0, 1].plot(epochs_ax, tr_aucs, marker="o", linewidth=2, color="tab:red",  label="Treino")
    axes[0, 1].plot(epochs_ax, val_aucs, marker="s", linewidth=2, color="tab:blue",  label="Validação")
    if results and "test" in results:
        _v = results["test"]["case_level"].get("roc_auc")
        if _v is not None and np.isfinite(_v):
            axes[0, 1].axhline(_v, color="tab:orange", linestyle="--", linewidth=2, label=f"Teste ({_v:.3f})")
    axes[0, 1].set_title("ROC-AUC por Época"); axes[0, 1].set_xlabel("Época"); axes[0, 1].grid(alpha=0.3)
    axes[0, 1].legend()

    # linha 0 — F1
    if has_tr:
        axes[0, 2].plot(epochs_ax, tr_f1s, marker="o", linewidth=2, color="tab:red",   label="Treino")
    axes[0, 2].plot(epochs_ax, val_f1s, marker="^", linewidth=2, color="tab:green", label="Validação")
    if results and "test" in results:
        _v = results["test"]["case_level"].get("f1")
        if _v is not None and np.isfinite(_v):
            axes[0, 2].axhline(_v, color="tab:orange", linestyle="--", linewidth=2, label=f"Teste ({_v:.3f})")
    axes[0, 2].set_title("F1 por Época"); axes[0, 2].set_xlabel("Época"); axes[0, 2].grid(alpha=0.3)
    axes[0, 2].legend()

    # linha 1 — Sensibilidade
    if has_tr:
        axes[1, 0].plot(epochs_ax, tr_senss, marker="o", linewidth=2, color="tab:red",    label="Treino")
    axes[1, 0].plot(epochs_ax, val_senss, marker="D", linewidth=2, color="tab:purple", label="Validação")
    if results and "test" in results:
        _v = results["test"]["case_level"].get("sensitivity_recall")
        if _v is not None and np.isfinite(_v):
            axes[1, 0].axhline(_v, color="tab:orange", linestyle="--", linewidth=2, label=f"Teste ({_v:.3f})")
    axes[1, 0].set_title("Sensibilidade por Época"); axes[1, 0].set_xlabel("Época"); axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend()

    # linha 1 — Especificidade
    if has_tr:
        axes[1, 1].plot(epochs_ax, tr_specs, marker="o", linewidth=2, color="tab:red",  label="Treino")
    axes[1, 1].plot(epochs_ax, val_specs, marker="P", linewidth=2, color="tab:cyan", label="Validação")
    if results and "test" in results:
        _v = results["test"]["case_level"].get("specificity")
        if _v is not None and np.isfinite(_v):
            axes[1, 1].axhline(_v, color="tab:orange", linestyle="--", linewidth=2, label=f"Teste ({_v:.3f})")
    axes[1, 1].set_title("Especificidade por Época"); axes[1, 1].set_xlabel("Época"); axes[1, 1].grid(alpha=0.3)
    axes[1, 1].legend()

    axes[1, 2].set_visible(False)

    plt.suptitle("Progresso de Treinamento — Treino / Validação / Teste (linha pontilhada)", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / "training_progress.png", dpi=200)
    plt.show()
    plt.close()

    # interativo: progresso de treinamento (2×3 subplots)
    epochs_list = list(epochs_ax)
    fig_tp = make_subplots(
        rows=2, cols=3,
        subplot_titles=[
            "Training Loss", "ROC-AUC por Época", "F1 por Época",
            "Sensibilidade por Época", "Especificidade por Época", "",
        ],
        vertical_spacing=0.18,
        horizontal_spacing=0.08,
    )

    # --- Loss (1,1) ---
    fig_tp.add_trace(go.Scatter(
        x=epochs_list, y=losses, mode="lines+markers",
        name="Loss (Treino)", line=dict(color="red"),
    ), row=1, col=1)

    # --- AUC (1,2) ---
    if has_tr:
        fig_tp.add_trace(go.Scatter(
            x=epochs_list, y=tr_aucs, mode="lines+markers",
            name="AUC (Treino)", line=dict(color="red"),
            legendgroup="treino", showlegend=True,
        ), row=1, col=2)
    fig_tp.add_trace(go.Scatter(
        x=epochs_list, y=val_aucs, mode="lines+markers",
        name="AUC (Val)", line=dict(color="blue"),
        legendgroup="val", showlegend=True,
    ), row=1, col=2)
    if results and "test" in results:
        _v = results["test"]["case_level"].get("roc_auc")
        if _v is not None and np.isfinite(_v):
            fig_tp.add_hline(y=_v, line_dash="dash", line_color="orange",
                             annotation_text=f"Teste AUC={_v:.3f}",
                             annotation_position="top right", row=1, col=2)

    # --- F1 (1,3) ---
    if has_tr:
        fig_tp.add_trace(go.Scatter(
            x=epochs_list, y=tr_f1s, mode="lines+markers",
            name="F1 (Treino)", line=dict(color="red"),
            legendgroup="treino", showlegend=False,
        ), row=1, col=3)
    fig_tp.add_trace(go.Scatter(
        x=epochs_list, y=val_f1s, mode="lines+markers",
        name="F1 (Val)", line=dict(color="green"),
        legendgroup="val", showlegend=False,
    ), row=1, col=3)
    if results and "test" in results:
        _v = results["test"]["case_level"].get("f1")
        if _v is not None and np.isfinite(_v):
            fig_tp.add_hline(y=_v, line_dash="dash", line_color="orange",
                             annotation_text=f"Teste F1={_v:.3f}",
                             annotation_position="top right", row=1, col=3)

    # --- Sensibilidade (2,1) ---
    if has_tr:
        fig_tp.add_trace(go.Scatter(
            x=epochs_list, y=tr_senss, mode="lines+markers",
            name="Sens. (Treino)", line=dict(color="red"),
            legendgroup="treino", showlegend=False,
        ), row=2, col=1)
    fig_tp.add_trace(go.Scatter(
        x=epochs_list, y=val_senss, mode="lines+markers",
        name="Sens. (Val)", line=dict(color="purple"),
        legendgroup="val", showlegend=False,
    ), row=2, col=1)
    if results and "test" in results:
        _v = results["test"]["case_level"].get("sensitivity_recall")
        if _v is not None and np.isfinite(_v):
            fig_tp.add_hline(y=_v, line_dash="dash", line_color="orange",
                             annotation_text=f"Teste Sens={_v:.3f}",
                             annotation_position="top right", row=2, col=1)

    # --- Especificidade (2,2) ---
    if has_tr:
        fig_tp.add_trace(go.Scatter(
            x=epochs_list, y=tr_specs, mode="lines+markers",
            name="Spec. (Treino)", line=dict(color="red"),
            legendgroup="treino", showlegend=False,
        ), row=2, col=2)
    fig_tp.add_trace(go.Scatter(
        x=epochs_list, y=val_specs, mode="lines+markers",
        name="Spec. (Val)", line=dict(color="cyan"),
        legendgroup="val", showlegend=False,
    ), row=2, col=2)
    if results and "test" in results:
        _v = results["test"]["case_level"].get("specificity")
        if _v is not None and np.isfinite(_v):
            fig_tp.add_hline(y=_v, line_dash="dash", line_color="orange",
                             annotation_text=f"Teste Spec={_v:.3f}",
                             annotation_position="top right", row=2, col=2)

    fig_tp.update_layout(
        title="Progresso de Treinamento — Treino / Validação / Teste (linha pontilhada)",
        height=700,
        showlegend=True,
    )
    fig_tp.write_html(output_dir / "training_progress.html")

    if len(np.unique(case_targets)) < 2:
        return   # sem métricas de ranking sem ambas as classes

    has_val = (val_targets is not None and val_probs is not None
               and len(np.unique(val_targets)) == 2)

    # --- ROC ---
    fpr, tpr, _ = roc_curve(case_targets, case_probabilities)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random")
    if has_val:
        fpr_v, tpr_v, _ = roc_curve(val_targets, val_probs)
        roc_auc_v = auc(fpr_v, tpr_v)
        ax.plot(fpr_v, tpr_v, linewidth=2, color="tab:blue", label=f"Validação (AUC = {roc_auc_v:.3f})")
    ax.plot(fpr, tpr, linewidth=2, color="tab:orange", label=f"Teste (AUC = {roc_auc:.3f})")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Validação vs Teste"); ax.legend(); ax.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=200)
    plt.show()
    plt.close()

    fig_roc = go.Figure([go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                    line=dict(dash="dash"), name="Random")])
    if has_val:
        fig_roc.add_trace(go.Scatter(x=fpr_v.tolist(), y=tpr_v.tolist(), mode="lines",
                                     name=f"Validação (AUC={roc_auc_v:.3f})"))
    fig_roc.add_trace(go.Scatter(x=fpr.tolist(), y=tpr.tolist(), mode="lines",
                                 name=f"Teste (AUC={roc_auc:.3f})"))
    fig_roc.update_layout(title="ROC Curve — Validação vs Teste",
                          xaxis_title="FPR", yaxis_title="TPR")
    fig_roc.write_html(output_dir / "roc_curve.html")

    # --- Precision-Recall ---
    precision, recall, _ = precision_recall_curve(case_targets, case_probabilities)
    ap = average_precision_score(case_targets, case_probabilities)

    fig, ax = plt.subplots(figsize=(7, 6))
    if has_val:
        precision_v, recall_v, _ = precision_recall_curve(val_targets, val_probs)
        ap_v = average_precision_score(val_targets, val_probs)
        ax.plot(recall_v, precision_v, linewidth=2, color="tab:blue", label=f"Validação (AP = {ap_v:.3f})")
    ax.plot(recall, precision, linewidth=2, color="tab:orange", label=f"Teste (AP = {ap:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — Validação vs Teste"); ax.legend(); ax.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "precision_recall.png", dpi=200)
    plt.show()
    plt.close()

    fig_pr = go.Figure()
    if has_val:
        fig_pr.add_trace(go.Scatter(x=recall_v.tolist(), y=precision_v.tolist(), mode="lines",
                                    name=f"Validação (AP={ap_v:.3f})"))
    fig_pr.add_trace(go.Scatter(x=recall.tolist(), y=precision.tolist(), mode="lines",
                                name=f"Teste (AP={ap:.3f})"))
    fig_pr.update_layout(title="Precision-Recall Curve — Validação vs Teste",
                         xaxis_title="Recall", yaxis_title="Precision")
    fig_pr.write_html(output_dir / "precision_recall.html")

    # --- Confusion Matrix ---
    preds_bin = (case_probabilities >= threshold).astype(int)
    cm_test = confusion_matrix(case_targets, preds_bin)

    def _draw_cm(ax, cm, title):
        im = ax.imshow(cm, cmap="Blues")
        plt.colorbar(im, ax=ax)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Negativo", "Positivo"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Negativo", "Positivo"])
        ax.set_xlabel("Predito"); ax.set_ylabel("Real"); ax.set_title(title)

    if has_val:
        val_preds_bin = (val_probs >= threshold).astype(int)
        cm_val = confusion_matrix(val_targets, val_preds_bin)
        fig, axes_cm = plt.subplots(1, 2, figsize=(12, 5))
        _draw_cm(axes_cm[0], cm_val,  "Confusion Matrix — Validação")
        _draw_cm(axes_cm[1], cm_test, "Confusion Matrix — Teste")
        plt.suptitle("Confusion Matrix — Validação vs Teste", fontsize=14)
    else:
        fig, ax_cm = plt.subplots(figsize=(6, 5))
        _draw_cm(ax_cm, cm_test, "Confusion Matrix — Teste")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=200)
    plt.show()
    plt.close()
    px.imshow(cm_test, text_auto=True, labels=dict(x="Predito", y="Real"),
              x=["Negativo", "Positivo"], y=["Negativo", "Positivo"],
              title="Confusion Matrix — Teste").write_html(output_dir / "confusion_matrix.html")

    # --- Calibração ---
    plot_calibration_curve(case_targets, case_probabilities, output_dir,
                           val_targets if has_val else None, val_probs if has_val else None)

    # --- Threshold sweep ---
    plot_threshold_sweep(case_targets, case_probabilities, threshold, output_dir,
                         val_targets if has_val else None, val_probs if has_val else None)

    # --- Dashboard de métricas: validação vs teste ---
    if results is not None and "val" in results and "test" in results:
        metric_names = ["Accuracy", "Balanced Acc", "Precision", "F1", "ROC-AUC", "AP"]
        keys = ["accuracy", "balanced_accuracy", "precision_ppv", "f1", "roc_auc", "average_precision"]
        val_vals  = [results["val"]["case_level"][k] for k in keys]
        test_vals = [results["test"]["case_level"][k] for k in keys]
        x = np.arange(len(metric_names))

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - 0.2, val_vals, 0.4, label="Validação", color="steelblue")
        ax.bar(x + 0.2, test_vals, 0.4, label="Teste", color="coral")
        for xi, (v, t) in zip(x, zip(val_vals, test_vals)):
            ax.text(xi - 0.2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
            ax.text(xi + 0.2, t + 0.01, f"{t:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(metric_names, rotation=25)
        ax.set_ylim(0, 1.1); ax.legend(); ax.grid(alpha=0.3)
        ax.set_title("Dashboard de Métricas — Validação vs Teste")
        plt.tight_layout()
        plt.savefig(output_dir / "metrics_dashboard.png", dpi=200)
        plt.savefig('comparacao_acuracia.png', dpi=150, bbox_inches='tight')
        plt.show()
        plt.close()

        # interativo
        fig_bar = go.Figure([
            go.Bar(name="Validação", x=metric_names, y=val_vals),
            go.Bar(name="Teste",     x=metric_names, y=test_vals),
        ])
        fig_bar.update_layout(barmode="group", title="Métricas Val vs Teste",
                              yaxis=dict(range=[0, 1.1]))
        fig_bar.write_html(output_dir / "metrics_dashboard.html")
