"""Relatorios de treino e metricas em ASCII no terminal."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc, average_precision_score, precision_recall_curve, roc_curve,
)

from .display import enable_windows_ansi

def _ascii_line_chart(
    values: list[float],
    title: str = "",
    color: str = "\033[91m",
    width: int = 56,
    height: int = 8,
    y_decimals: int = 3,
    markers: dict[int, str] | None = None,
) -> list[str]:
  
    R = "\033[0m"
    if not values:
        return []
    n = len(values)
    y_min, y_max = min(values), max(values)
    y_range = max(y_max - y_min, 1e-9)

    grid: list[list[str]] = [[" "] * width for _ in range(height)]

    def _col(i: int) -> int:
        return int(i / max(n - 1, 1) * (width - 1))

    def _row(v: float) -> int:
        return max(0, min(height - 1, height - 1 - int((v - y_min) / y_range * (height - 1))))

    prev_c, prev_r = None, None
    for i, v in enumerate(values):
        c, r = _col(i), _row(v)
        if prev_c is not None and prev_c != c:
            steps = c - prev_c
            for s in range(1, steps + 1):
                ic = prev_c + s
                ir = int(prev_r + (r - prev_r) * s / steps)
                ir = max(0, min(height - 1, ir))
                if 0 <= ic < width and grid[ir][ic] == " ":
                    grid[ir][ic] = color + "▓" + R
        char = (markers or {}).get(i, "●")
        star_color = "\033[93m" if char == "★" else color
        grid[r][c] = star_color + char + R
        prev_c, prev_r = c, r

    lines: list[str] = []
    if title:
        lines.append("  \033[1m" + title.center(width + 10) + R)

    for ri in range(height):
        y_val = y_max - (ri / max(height - 1, 1)) * y_range
        label = f"{y_val:.{y_decimals}f}"
        lines.append(f"  {label:>7} │" + "".join(grid[ri]))

    lines.append("         └" + "─" * width)
    ticks = min(7, n)
    lbl_row = [" "] * width
    for ti in range(ticks):
        pos = int(ti / max(ticks - 1, 1) * (width - 1))
        val = str(int(ti / max(ticks - 1, 1) * (n - 1)) + 1)
        for j, ch in enumerate(val):
            if pos + j < width:
                lbl_row[pos + j] = ch
    lines.append("          " + "".join(lbl_row) + "  época")
    return lines


def _ascii_scatter_chart(
    x_vals: list[float],
    y_vals: list[float],
    title: str = "",
    color: str = "\033[94m",
    width: int = 56,
    height: int = 10,
    x_label: str = "x",
    y_label: str = "y",
    diagonal: bool = False,
) -> list[str]:
    
    R = "\033[0m"
    if not x_vals or not y_vals:
        return []
    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)
    x_range = max(x_max - x_min, 1e-9)
    y_range = max(y_max - y_min, 1e-9)

    grid: list[list[str]] = [[" "] * width for _ in range(height)]

    def _c(x: float) -> int:
        return max(0, min(width - 1, int((x - x_min) / x_range * (width - 1))))

    def _r(y: float) -> int:
        return max(0, min(height - 1, height - 1 - int((y - y_min) / y_range * (height - 1))))

    if diagonal:
        dg = "\033[90m"
        for xi in range(width):
            t = xi / (width - 1)
            ri = _r(y_min + t * y_range)
            if grid[ri][xi] == " ":
                grid[ri][xi] = dg + "·" + R

    for i in range(len(x_vals)):
        c, r = _c(x_vals[i]), _r(y_vals[i])
        grid[r][c] = color + "●" + R
        if i > 0:
            pc, pr = _c(x_vals[i - 1]), _r(y_vals[i - 1])
            steps = max(abs(c - pc), abs(r - pr), 1)
            for s in range(1, steps):
                ic = int(pc + s * (c - pc) / steps)
                ir = int(pr + s * (r - pr) / steps)
                ic, ir = max(0, min(width - 1, ic)), max(0, min(height - 1, ir))
                if grid[ir][ic] == " ":
                    grid[ir][ic] = color + "▓" + R

    lines: list[str] = []
    if title:
        lines.append("  \033[1m" + title.center(width + 10) + R)

    for ri in range(height):
        y_val = y_max - (ri / max(height - 1, 1)) * y_range
        lines.append(f"  {y_val:.2f} │" + "".join(grid[ri]))

    lines.append("       └" + "─" * width)
    ticks = 5
    lbl_row = [" "] * width
    for ti in range(ticks):
        pos = int(ti / max(ticks - 1, 1) * (width - 1))
        val = f"{x_min + ti / max(ticks - 1, 1) * x_range:.2f}"
        for j, ch in enumerate(val):
            if pos + j < width:
                lbl_row[pos + j] = ch
    lines.append("        " + "".join(lbl_row))
    lines.append("        " + x_label.center(width))
    return lines


_ANSI_RE = re.compile(r"\033\[[0-9;]*m")


def _visual_len(s: str) -> int:
    return len(_ANSI_RE.sub("", s))


def _side_by_side(charts: list[list[str]], sep: str = "  ") -> list[str]:
    
    if not charts:
        return []
    max_rows = max(len(c) for c in charts)
    widths = [max((_visual_len(r) for r in c), default=0) for c in charts]
    result = []
    for i in range(max_rows):
        parts = []
        for j, chart in enumerate(charts):
            line = chart[i] if i < len(chart) else ""
            pad = widths[j] - _visual_len(line)
            parts.append(line + " " * max(0, pad))
        result.append(sep.join(parts))
    return result


def print_training_terminal(
    history: list[dict],
    best_epoch: int | None,
    case_targets: np.ndarray | None = None,
    case_probs: np.ndarray | None = None,
    threshold: float = 0.5,
) -> None:
 
    enable_windows_ansi()
    R = "\033[0m"
    LINE = "═" * 72

    # ── Tabela de melhores métricas ───────────────────────────────────────
    print(f"\n{LINE}")
    print("  MELHORES MÉTRICAS POR ÉPOCA")
    print(LINE)

    aucs   = [h["val_case_metrics"].get("roc_auc",              float("nan")) for h in history]
    f1s    = [h["val_case_metrics"].get("f1",                   float("nan")) for h in history]
    senss  = [h["val_case_metrics"].get("sensitivity_recall",   float("nan")) for h in history]
    specs  = [h["val_case_metrics"].get("specificity",          float("nan")) for h in history]
    losses = [h["train_loss"] for h in history]

    def _best(vals: list[float], hi: bool = True) -> tuple[int, float]:
        fn = max if hi else min
        valid = [(i, v) for i, v in enumerate(vals) if np.isfinite(v)]
        if not valid:
            return 0, float("nan")
        return fn(valid, key=lambda x: x[1])

    best_auc_ep,  best_auc_v  = _best(aucs)
    best_f1_ep,   best_f1_v   = _best(f1s)
    best_sens_ep, best_sens_v = _best(senss)
    best_spec_ep, best_spec_v = _best(specs)
    best_loss_ep, best_loss_v = _best(losses, hi=False)

    def _fmt_row(name: str, val: float, ep: int, extra: str) -> None:
        col = "\033[92m" if val >= 0.85 else "\033[93m" if val >= 0.70 else "\033[91m"
        print(f"  {name:<20} {col}{val:.4f}{R}  ← época {ep + 1:>3}    {extra}")

    _fmt_row("Melhor AUC-ROC",
             best_auc_v, best_auc_ep,
             f"F1={f1s[best_auc_ep]:.3f}  Sens={senss[best_auc_ep]:.3f}  Spec={specs[best_auc_ep]:.3f}")
    _fmt_row("Melhor F1",
             best_f1_v, best_f1_ep,
             f"AUC={aucs[best_f1_ep]:.3f}  Sens={senss[best_f1_ep]:.3f}  Spec={specs[best_f1_ep]:.3f}")
    _fmt_row("Melhor Sensibilidade",
             best_sens_v, best_sens_ep,
             f"AUC={aucs[best_sens_ep]:.3f}  F1={f1s[best_sens_ep]:.3f}   Spec={specs[best_sens_ep]:.3f}")
    _fmt_row("Melhor Especificidade",
             best_spec_v, best_spec_ep,
             f"AUC={aucs[best_spec_ep]:.3f}  F1={f1s[best_spec_ep]:.3f}   Sens={senss[best_spec_ep]:.3f}")
    print(f"  {'Menor Loss':<20} \033[96m{best_loss_v:.4f}{R}  ← época {best_loss_ep + 1:>3}")

    if best_epoch is not None:
        ep = best_epoch - 1
        print()
        print(f"  \033[1m★  Época selecionada (checkpoint): {best_epoch}{R}")
        print(f"     AUC={aucs[ep]:.4f}  F1={f1s[ep]:.4f}  "
              f"Sens={senss[ep]:.4f}  Spec={specs[ep]:.4f}  Loss={losses[ep]:.4f}")

    # ── Tabela completa por época ─────────────────────────────────────────
    tr_aucs_h = [h.get("train_case_metrics", {}).get("roc_auc", float("nan")) for h in history]
    tr_f1s_h  = [h.get("train_case_metrics", {}).get("f1",      float("nan")) for h in history]
    has_tr_h  = any(np.isfinite(v) for v in tr_aucs_h)

    if has_tr_h:
        print(f"\n  {'Ép':>3}  {'Loss':>6}  {'trAUC':>6}  {'trF1':>6}  {'valAUC':>6}  {'valF1':>6}  {'Sens':>6}  {'Spec':>6}")
        print("  " + "─" * 62)
    else:
        print(f"\n  {'Ép':>3}  {'Loss':>6}  {'AUC':>6}  {'F1':>6}  {'Sens':>6}  {'Spec':>6}")
        print("  " + "─" * 45)

    for h, tr_auc, tr_f1 in zip(history, tr_aucs_h, tr_f1s_h):
        ep   = h["epoch"]
        m    = h["val_case_metrics"]
        marker = "  ★" if ep == best_epoch else ""
        auc_v  = m.get("roc_auc",            float("nan"))
        f1_v   = m.get("f1",                 float("nan"))
        sens_v = m.get("sensitivity_recall", float("nan"))
        spec_v = m.get("specificity",        float("nan"))
        col = "\033[92m" if auc_v >= 0.85 else "\033[93m" if auc_v >= 0.70 else ""
        if has_tr_h:
            tr_col = "\033[92m" if tr_auc >= 0.85 else "\033[93m" if tr_auc >= 0.70 else ""
            print(f"  {ep:>3}  {h['train_loss']:6.4f}  "
                  f"{tr_col}{tr_auc:6.4f}{R}  {tr_f1:6.4f}  "
                  f"{col}{auc_v:6.4f}{R}  {f1_v:6.4f}  {sens_v:6.4f}  {spec_v:6.4f}{marker}")
        else:
            print(f"  {ep:>3}  {h['train_loss']:6.4f}  "
                  f"{col}{auc_v:6.4f}{R}  {f1_v:6.4f}  {sens_v:6.4f}  {spec_v:6.4f}{marker}")

    # ── Curvas de treino — painéis lado a lado ────────────────────────────
    print(f"\n{LINE}")
    print("  PROGRESSO DE TREINAMENTO")
    print(LINE)

    markers_auc  = {best_auc_ep:  "★"} if best_auc_ep  is not None else {}
    markers_f1   = {best_f1_ep:   "★"} if best_f1_ep   is not None else {}
    markers_loss = {best_loss_ep: "★"} if best_loss_ep is not None else {}

    c_loss = _ascii_line_chart(losses, "Training Loss",  "\033[91m",
                               width=38, height=12, markers=markers_loss)
    c_auc  = _ascii_line_chart(aucs,   "ROC-AUC (val)", "\033[94m",
                               width=38, height=12, markers=markers_auc)
    c_f1   = _ascii_line_chart(f1s,    "F1 (val)",      "\033[92m",
                               width=38, height=12, markers=markers_f1)

    for line in _side_by_side([c_loss, c_auc, c_f1], sep="   "):
        print(line)

    if has_tr_h:
        print()
        c_tr_auc = _ascii_line_chart(tr_aucs_h, "ROC-AUC (treino)", "\033[91m", width=38, height=10)
        c_vl_auc = _ascii_line_chart(aucs,       "ROC-AUC (val)",   "\033[94m", width=38, height=10)
        c_tr_f1  = _ascii_line_chart(tr_f1s_h,   "F1 (treino)",     "\033[91m", width=38, height=10)
        c_vl_f1  = _ascii_line_chart(f1s,         "F1 (val)",       "\033[92m", width=38, height=10)
        print("  Treino (vermelho) vs Validação (azul/verde) por época:")
        for line in _side_by_side([c_tr_auc, c_vl_auc], sep="   "):
            print(line)
        print()
        for line in _side_by_side([c_tr_f1, c_vl_f1], sep="   "):
            print(line)

    print()

    c_sens = _ascii_line_chart(senss, "Sensibilidade (val)",   "\033[95m",
                               width=52, height=10)
    c_spec = _ascii_line_chart(specs, "Especificidade (val)",  "\033[96m",
                               width=52, height=10)

    for line in _side_by_side([c_sens, c_spec], sep="   "):
        print(line)

    # ── Curvas ROC e PR ───────────────────────────────────────────────────
    if case_targets is not None and case_probs is not None and len(np.unique(case_targets)) == 2:
        fpr, tpr, _ = roc_curve(case_targets, case_probs)
        roc_auc_v   = auc(fpr, tpr)
        prec, rec, _ = precision_recall_curve(case_targets, case_probs)
        ap_v = average_precision_score(case_targets, case_probs)

        print(f"\n{LINE}")
        print("  CURVAS ROC E PRECISÃO-RECALL (CONJUNTO DE TESTE)")
        print(LINE + "\n")

        roc_lines = _ascii_scatter_chart(
            fpr.tolist(), tpr.tolist(),
            title=f"Curva ROC  (AUC = {roc_auc_v:.3f})",
            color="\033[94m", width=52, height=12,
            x_label="False Positive Rate", y_label="TPR",
            diagonal=True,
        )
        pr_lines = _ascii_scatter_chart(
            rec.tolist(), prec.tolist(),
            title=f"Precisão-Recall  (AP = {ap_v:.3f})",
            color="\033[92m", width=52, height=12,
            x_label="Recall", y_label="Precisão",
            diagonal=False,
        )

        max_h = max(len(roc_lines), len(pr_lines))
        roc_lines  += [""] * (max_h - len(roc_lines))
        pr_lines   += [""] * (max_h - len(pr_lines))
        for rl, pl in zip(roc_lines, pr_lines):
            rp = rl.ljust(72)
            pp = pl
            print(rp + "  " + pp)

    print("\n" + LINE + "\n")

def print_terminal_metrics(
    results: dict,
    output_dir: Path,
    split: str = "test",
    case_targets: np.ndarray | None = None,
    case_probs: np.ndarray | None = None,
) -> None:
 
    enable_windows_ansi()
    R = "\033[0m"
    LINE = "═" * 72

    # Tenta carregar probs do CSV se não foram passadas diretamente
    if case_targets is None or case_probs is None:
        csv_path = Path(output_dir) / f"{split}_case_predictions.csv"
        if csv_path.exists():
            try:
                _df = pd.read_csv(csv_path)
                case_targets = _df["target"].to_numpy()
                case_probs   = _df["probability_high_grade_or_cancer"].to_numpy()
            except Exception:
                pass

    primary = split if split in results else next(
        (s for s in ("test", "val") if s in results), None
    )
    if primary is None:
        return

    has_val  = "val"  in results and results["val"].get("case_level")
    has_test = "test" in results and results["test"].get("case_level")

    print(f"\n{LINE}")
    label = "TESTE" if primary == "test" else "VALIDAÇÃO"
    print(f"  AVALIAÇÃO FINAL — CONJUNTO DE {label}")
    print(LINE)

    METRICS = [
        ("AUC-ROC",       "roc_auc"),
        ("AUC-PR (AP)",   "average_precision"),
        ("F1 Score",      "f1"),
        ("Sensibilidade", "sensitivity_recall"),
        ("Especificidade","specificity"),
        ("Acurácia Bal.", "balanced_accuracy"),
        ("Acurácia",      "accuracy"),
    ]

    # ── Tabela comparativa val vs test ────────────────────────────────────
    if has_val and has_test:
        m_val  = results["val"]["case_level"]
        m_test = results["test"]["case_level"]
        ci     = results[primary].get("case_level_confidence_intervals", {})

        print(f"\n  {'Métrica':<20}  {'VAL':>6}   {'TESTE':>6}  {'Delta':>6}  IC 95% (teste)")
        print("  " + "─" * 66)
        for name, key in METRICS:
            v_v = m_val.get(key, float("nan"))
            v_t = m_test.get(key, float("nan"))
            if not (np.isfinite(v_v) or np.isfinite(v_t)):
                continue
            delta = v_t - v_v if (np.isfinite(v_v) and np.isfinite(v_t)) else float("nan")
            d_str  = f"{delta:+.3f}" if np.isfinite(delta) else "   n/a"
            d_col  = "\033[92m" if (np.isfinite(delta) and delta >= 0) else "\033[91m"
            t_col  = "\033[92m" if v_t >= 0.85 else "\033[93m" if v_t >= 0.70 else "\033[91m"
            vv_col = "\033[92m" if v_v >= 0.85 else "\033[93m" if v_v >= 0.70 else "\033[91m"
            ci_e   = ci.get(key, {})
            ci_str = f"[{ci_e['lower_95']:.3f}–{ci_e['upper_95']:.3f}]" if ci_e else ""
            print(f"  {name:<20}  {vv_col}{v_v:.3f}{R}   "
                  f"{t_col}{v_t:.3f}{R}  {d_col}{d_str}{R}  {ci_str}")
    else:
        m  = results[primary].get("case_level", {})
        ci = results[primary].get("case_level_confidence_intervals", {})
        BAR_W = 35
        print(f"\n  {'Métrica':<20} {'Valor':>6}  {'Barra':<{BAR_W}}  IC 95%")
        print("  " + "─" * (20 + 6 + BAR_W + 16))
        for name, key in METRICS:
            val = m.get(key, float("nan"))
            if not np.isfinite(val):
                continue
            bar = "█" * int(round(val * BAR_W)) + "░" * (BAR_W - int(round(val * BAR_W)))
            ci_e   = ci.get(key, {})
            ci_str = f"[{ci_e['lower_95']:.3f}–{ci_e['upper_95']:.3f}]" if ci_e else ""
            color  = "\033[92m" if val >= 0.85 else "\033[93m" if val >= 0.70 else "\033[91m"
            print(f"  {name:<20} {color}{val:.3f}{R}  {bar}  {ci_str}")

    # ── Matriz de confusão com bordas ─────────────────────────────────────
    m   = results[primary].get("case_level", {})
    tn  = m.get("tn", 0); fp = m.get("fp", 0)
    fn  = m.get("fn", 0); tp = m.get("tp", 0)
    tot = tn + fp + fn + tp
    if tot > 0:
        sens_v = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        spec_v = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
        ppv    = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        npv    = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
        print(f"\n  Matriz de Confusão — {primary.upper()} — nível de caso (n={tot})")
        print("                         Predito")
        print("                   ┌────────────┬────────────┐")
        print("                   │  Negativo  │  Positivo  │")
        print("  ─────────────────┼────────────┼────────────┤")
        print(f"  Real  Negativo  │ \033[92m  TN={tn:<5d}\033[0m  │ \033[91m  FP={fp:<5d}\033[0m  │")
        print(f"        Positivo  │ \033[91m  FN={fn:<5d}\033[0m  │ \033[92m  TP={tp:<5d}\033[0m  │")
        print("                   └────────────┴────────────┘")
        s_col = "\033[92m" if sens_v >= 0.85 else "\033[93m" if sens_v >= 0.70 else "\033[91m"
        p_col = "\033[92m" if spec_v >= 0.85 else "\033[93m" if spec_v >= 0.70 else "\033[91m"
        print(f"  Sens={s_col}{sens_v:.3f}{R}  Spec={p_col}{spec_v:.3f}{R}  "
              f"PPV={ppv:.3f}  NPV={npv:.3f}")

    # ── Curvas ROC e PR em ASCII ──────────────────────────────────────────
    if (case_targets is not None and case_probs is not None
            and len(case_targets) > 0 and len(np.unique(case_targets)) == 2):
        fpr, tpr, _  = roc_curve(case_targets, case_probs)
        roc_auc_v    = auc(fpr, tpr)
        prec, rec, _ = precision_recall_curve(case_targets, case_probs)
        ap_v = average_precision_score(case_targets, case_probs)

        print(f"\n  {'─' * 68}")

        roc_lines = _ascii_scatter_chart(
            fpr.tolist(), tpr.tolist(),
            title=f"ROC — {primary.upper()}  (AUC={roc_auc_v:.3f})",
            color="\033[94m", width=50, height=12,
            x_label="FPR (1 - Especificidade)", diagonal=True,
        )
        pr_lines = _ascii_scatter_chart(
            rec.tolist(), prec.tolist(),
            title=f"Precisão-Recall — {primary.upper()}  (AP={ap_v:.3f})",
            color="\033[92m", width=50, height=12,
            x_label="Recall (Sensibilidade)", diagonal=False,
        )
        n = max(len(roc_lines), len(pr_lines))
        roc_lines += [""] * (n - len(roc_lines))
        pr_lines  += [""] * (n - len(pr_lines))
        for rl, pl in zip(roc_lines, pr_lines):
            print(rl.ljust(68) + "  " + pl)

    print("\n" + LINE + "\n")
