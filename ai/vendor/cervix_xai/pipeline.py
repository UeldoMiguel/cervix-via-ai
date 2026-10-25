"""Orquestração: explicação de uma imagem e dos exemplares TP/TN/FP/FN."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from .acetowhite import acetowhite_map, acetowhite_mask, acetowhite_stats, fuse_with_cam
from .attribution import (
    aggregate_superpixels, integrated_gradients, occlusion_sensitivity, superpixels,
)
from .cam import compute_cam, parse_methods
from .concepts import concept_maps
from .config import CLASS_DISCRIMINATIVE, INDEX_TO_LABEL, XAIConfig
from .detection import annotate_regions_with_acetowhite, detect_lesion_regions
from .metrics import ConformalBinary, consensus_map, dice_score, road_scores
from .roi import resolve_roi, roi_leakage
from .torch_utils import base_module, free_cuda, predict_probability
from .utils import json_default, normalize01, resize_from_letterbox
from .viz import save_exemplars_summary, save_explanation_panel


def pick_primary_method(cams: dict[str, np.ndarray], preferred: str) -> str | None:
    """Método que ancora consenso, fusão e ROAD.

    `preferred` (config.primary_method) vence se estiver entre os métodos
    rodados; senão cai no primeiro discriminativo disponível, na ordem em que
    os métodos foram calculados — nunca falha silenciosamente para None
    enquanto houver QUALQUER método de classe.
    """
    if preferred in cams:
        return preferred
    for method in cams:
        if method in CLASS_DISCRIMINATIVE:
            return method
    return None


def explain_image(
    model: nn.Module,
    image_path: str | Path,
    image_size: int,
    architecture: str,
    device: torch.device,
    build_transforms_fn: Callable[[int], dict],
    threshold: float = 0.5,
    config: XAIConfig | None = None,
    roi_mask: np.ndarray | str | Path | None = None,
    conformal: ConformalBinary | None = None,
) -> dict[str, Any]:
    """Bateria completa de explicabilidade sobre uma imagem.

    Todos os mapas saem no tamanho ORIGINAL da imagem.
    """
    cfg = config or XAIConfig()
    image = Image.open(image_path).convert("RGB")
    image_rgb = np.asarray(image)
    h, w = image_rgb.shape[:2]

    tensor = build_transforms_fn(image_size)["eval"](image).unsqueeze(0).to(device)
    base = base_module(model)
    prob = predict_probability(base, tensor)
    predicted_positive = prob >= threshold
    # A direcao acompanha a PREDICAO: num falso negativo o que interessa e a
    # evidencia que levou o modelo ao "negativo".
    positive = bool(predicted_positive)

    result: dict[str, Any] = {
        "image_path": str(image_path),
        "image_rgb": image_rgb,
        "prob": prob,
        "predicted_positive": predicted_positive,
        "explained_direction": "positive" if positive else "negative",
    }

    # --- CAMs ---
    cams: dict[str, np.ndarray] = {}
    for method in cfg.methods:
        try:
            raw = compute_cam(base, architecture, tensor, method=method,
                              positive=positive, config=cfg)
            cams[method] = resize_from_letterbox(raw, h, w)
        except Exception as exc:
            print(f"    Aviso: {method} falhou ({type(exc).__name__}: {exc})")
        finally:
            free_cuda(tensor)
    result["cams"] = cams

    # --- ROI ---
    roi, roi_source = resolve_roi(image_rgb, roi_mask, margin=cfg.roi_margin,
                                  hue_tolerance=cfg.roi_hue_tolerance)
    result["roi"] = roi
    result["roi_source"] = roi_source

    metrics: dict[str, Any] = {
        "probability": prob,
        "predicted_label": INDEX_TO_LABEL[int(predicted_positive)],
        "explained_direction": result["explained_direction"],
        "roi_source": roi_source,
        "roi_fraction": float(roi.mean()),
    }

    # --- Vazamento fora-ROI: medido ANTES de mascarar ---
    # Depois do mascaramento seria 0 por construcao, e e justamente ele que
    # denuncia o modelo se apoiando em especulo, moldura ou parede vaginal.
    for method, cam_map in cams.items():
        metrics[f"roi_leakage_{method}"] = roi_leakage(cam_map, roi)
    if cams:
        metrics["roi_leakage_mean"] = float(np.mean(
            [metrics[f"roi_leakage_{m}"] for m in cams]))

    # --- Descarta tudo fora da ROI ---
    # A partir daqui nenhum metodo enxerga pixel fora do tecido: consenso,
    # fusao, deteccao, Dice, ROAD e figuras usam so a regiao valida.
    if cfg.mask_maps_to_roi:
        cams = {k: normalize01(v * roi) for k, v in cams.items()}
        result["cams"] = cams
        result["maps_masked_to_roi"] = True
    else:
        result["maps_masked_to_roi"] = False

    # --- Superpixels (compartilhados por IG e pelo ajuste das regioes) ---
    segments = (superpixels(image_rgb, cfg.n_segments)
                if (cfg.with_ig or cfg.snap_to_superpixels) else None)

    # --- Acetobranco ---
    white = None
    if cfg.with_acetowhite:
        white = acetowhite_map(image_rgb, roi)
        result["acetowhite"] = white
        result["acetowhite_mask"] = acetowhite_mask(white, roi)
        metrics.update(acetowhite_stats(image_rgb, roi))

    # --- Consenso e fusao ---
    discriminative = [m for m in cams if m in CLASS_DISCRIMINATIVE]
    primary = pick_primary_method(cams, cfg.primary_method)
    if discriminative:
        result["consensus"] = consensus_map([cams[m] for m in discriminative])

    fused = None
    if primary is not None:
        attention = result.get("consensus", cams[primary])
        fused = (fuse_with_cam(attention, white, cfg.acetowhite_weight)
                 if white is not None else normalize01(attention))
        result["fused"] = fused

    # --- Regioes ---
    if cfg.detect_regions and cams:
        regions = detect_lesion_regions(
            cams, roi_mask=roi, percentile=cfg.region_percentile,
            min_methods=cfg.min_methods, min_area_frac=cfg.min_area_frac,
            max_regions=cfg.max_regions, border_frac=cfg.border_frac,
            segments=segments if cfg.snap_to_superpixels else None,
            score_map=fused,
        )
        if white is not None:
            regions = annotate_regions_with_acetowhite(
                regions, white, result.get("acetowhite_mask"))
        result["regions"] = regions

        # Caixas de CADA metodo isoladamente, para o painel mostrar qual area
        # cada um contemplou. min_methods=1 porque aqui ha um metodo por vez.
        if cfg.regions_per_method:
            per_method: dict[str, list] = {}
            for method in (m for m in cams if m in CLASS_DISCRIMINATIVE):
                found = detect_lesion_regions(
                    cams[method], roi_mask=roi, percentile=cfg.region_percentile,
                    min_methods=1, min_area_frac=cfg.min_area_frac,
                    max_regions=cfg.max_regions, border_frac=cfg.border_frac,
                    segments=segments if cfg.snap_to_superpixels else None)
                if white is not None:
                    found = annotate_regions_with_acetowhite(
                        found, white, result.get("acetowhite_mask"))
                per_method[method] = found
                metrics[f"n_regions_{method}"] = len(found)
                metrics[f"regions_area_frac_{method}"] = float(
                    sum(r["area_frac"] for r in found))
            result["regions_by_method"] = per_method
    else:
        result["regions"] = []
        result["regions_by_method"] = {}

    # --- Integrated Gradients ---
    if cfg.with_ig:
        try:
            raw_ig = resize_from_letterbox(
                integrated_gradients(base, tensor, baseline=cfg.ig_baseline,
                                     steps=cfg.ig_steps, positive=positive), h, w)
            if cfg.mask_maps_to_roi:
                # Multiplicar zera fora da ROI preservando o SINAL dentro dela —
                # normalizar aqui destruiria a distincao pro/contra do IG.
                raw_ig = raw_ig * roi
            aggregated, _ = aggregate_superpixels(raw_ig, image_rgb, cfg.n_segments,
                                                  segments=segments)
            result["ig"] = aggregated
            result["ig_raw"] = raw_ig
        except Exception as exc:
            print(f"    Aviso: Integrated Gradients falhou ({type(exc).__name__}: {exc})")

    # --- Occlusion Sensitivity (validacao qualitativa, cara — ver XAIConfig) ---
    if cfg.with_occlusion:
        try:
            raw_occ = resize_from_letterbox(
                occlusion_sensitivity(base, tensor, positive=positive,
                                      patch_size=cfg.occlusion_patch_size,
                                      stride=cfg.occlusion_stride), h, w)
            if cfg.mask_maps_to_roi:
                raw_occ = raw_occ * roi
            result["occlusion"] = normalize01(raw_occ)
        except Exception as exc:
            print(f"    Aviso: Occlusion Sensitivity falhou ({type(exc).__name__}: {exc})")
        finally:
            free_cuda(tensor)

    # --- Metricas ---
    names = list(cams)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            metrics[f"dice_{a}_vs_{b}"] = dice_score(cams[a], cams[b])

    if "occlusion" in result:
        # Concordancia entre cada CAM e o mapa mais caro/direto (oclusao):
        # baixo Dice aqui e um sinal de alerta mais forte do que entre dois
        # CAMs, ja que oclusao nao usa gradiente nem ativacao — e o teste
        # mais proximo de "isto realmente muda a decisao quando removido".
        # Em TODOS os metodos discriminativos, nao so o primario: e o que
        # permite usar Occlusion como criterio de ranking entre metodos,
        # nao so como conferencia pontual do metodo ja escolhido.
        for method in discriminative:
            metrics[f"dice_{method}_vs_occlusion"] = dice_score(
                result["occlusion"], cams[method])

    if "ig" in result and primary is not None:
        metrics[f"dice_{primary}_vs_ig"] = dice_score(np.abs(result["ig"]), cams[primary])
        # Fracao da MASSA de atribuicao que e negativa. Contar pixels < 0 daria
        # ~0,50 sempre: a media por superpixel e simetrica em torno de zero.
        ig_abs = float(np.abs(result["ig"]).sum())
        metrics["ig_negative_mass_fraction"] = (
            float(np.abs(result["ig"][result["ig"] < 0]).sum() / ig_abs)
            if ig_abs > 0 else float("nan"))

    if cfg.with_road and primary is not None:
        sources = [("road", cams[primary])]
        # Só vale medir a fusão quando ela de fato altera o mapa: com peso 0
        # `fused` é o próprio mapa de atenção, e a ROAD é a métrica cara aqui.
        if fused is not None and white is not None and cfg.acetowhite_weight > 0:
            sources.append(("road_fused", fused))

        # ROAD nos DEMAIS métodos discriminativos, quando pedido. Cada um
        # entra com o seu próprio prefixo (road_gap_<metodo>), e é isso que
        # permite comparar fidelidade entre métodos depois — não só reportar
        # a do primário.
        if cfg.road_all_methods:
            for method in discriminative:
                if method != primary:
                    sources.append((f"road_gap_{method}", cams[method]))

        for tag, source in sources:
            scores = road_scores(base, tensor, source, positive=positive,
                                 percentiles=cfg.road_percentiles)
            if tag.startswith("road_gap_"):
                # Só o gap interessa na comparação entre métodos; morf/lerf
                # isolados por método inflariam o resumo sem ganho de leitura.
                metrics[tag] = scores["road_gap"]
            else:
                metrics.update({f"{tag}_{k}": v for k, v in scores.items()})
        metrics["road_method"] = primary

    # Sanity check de Adebayo: Eigen-CAM e agnostico de classe. Se ele concorda
    # demais com o mapa primario, a explicacao nao carrega informacao de classe.
    if primary is not None and "eigencam" in cams:
        d = metrics.get(f"dice_{primary}_vs_eigencam",
                        metrics.get(f"dice_eigencam_vs_{primary}"))
        if d is not None:
            metrics["sanity_check_passed"] = bool(d < 0.80)

    regions = result.get("regions") or []
    metrics["n_regions"] = len(regions)
    if regions:
        metrics["top_region_score"] = regions[0]["score"]
        metrics["top_region_area_frac"] = regions[0]["area_frac"]
        metrics["regions_area_frac"] = float(sum(r["area_frac"] for r in regions))
        coverage = [r.get("acetowhite_coverage") for r in regions
                    if r.get("acetowhite_coverage") is not None]
        if coverage:
            metrics["top_region_acetowhite_coverage"] = float(coverage[0])

    if conformal is not None and conformal.qhat is not None:
        metrics.update(conformal.describe(prob))

    if cfg.with_concepts:
        result["concepts"] = concept_maps(base, architecture, tensor, cfg.n_concepts)

    result["metrics"] = metrics
    return result


def explain_exemplars(
    model: nn.Module,
    manifest: pd.DataFrame,
    image_root: Path,
    image_size: int,
    threshold: float,
    output_dir: Path,
    device: torch.device,
    architecture: str,
    case_ids: Sequence[str],
    case_targets: np.ndarray,
    case_probabilities: np.ndarray,
    build_transforms_fn: Callable[[int], dict],
    config: XAIConfig | None = None,
    conformal: ConformalBinary | None = None,
    roi_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Painel por categoria (TP/TN/FP/FN) + resumo 2x2 + JSON de metricas."""
    from .roi import find_roi_mask_for

    cfg = config or XAIConfig()
    cfg = cfg.with_overrides(methods=parse_methods(cfg.methods))
    # Nos exemplares (4 imagens, não o lote inteiro) o custo extra de ROAD por
    # método é pagável, e é exatamente aqui que a comparação entre métodos
    # importa — é o material para decidir qual vira o primário. Sempre ligado
    # aqui, mesmo que o config de entrada tenha vindo com False: nos
    # exemplares o barato (rodar 1x) não compensa perder a comparação.
    if cfg.with_road:
        cfg = cfg.with_overrides(road_all_methods=True)
    # 4 imagens, nao o lote inteiro: o custo da janela deslizante e pagavel
    # aqui, e e exatamente aqui que a validacao qualitativa importa.
    cfg = cfg.with_overrides(with_occlusion=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    probs = np.asarray(case_probabilities, dtype=float)
    targets = np.asarray(case_targets, dtype=int)
    preds = (probs >= threshold).astype(int)
    idx = np.arange(len(case_ids))

    categories = {
        "TP": idx[(targets == 1) & (preds == 1)],
        "TN": idx[(targets == 0) & (preds == 0)],
        "FP": idx[(targets == 0) & (preds == 1)],
        "FN": idx[(targets == 1) & (preds == 0)],
    }
    pick = {
        "TP": lambda ix: ix[np.argmax(probs[ix])],
        "TN": lambda ix: ix[np.argmin(probs[ix])],
        "FP": lambda ix: ix[np.argmax(probs[ix])],
        "FN": lambda ix: ix[np.argmin(probs[ix])],
    }
    titles = {"TP": "Verdadeiro Positivo (TP)", "TN": "Verdadeiro Negativo (TN)",
              "FP": "Falso Positivo (FP)", "FN": "Falso Negativo (FN)"}

    print(f"\nExplicabilidade multi-metodo: {', '.join(cfg.methods)}"
          f"{' + IG' if cfg.with_ig else ''}"
          f"{' + acetobranco' if cfg.with_acetowhite else ''}")
    if "scorecam" in cfg.methods:
        print("  Score-CAM so nos exemplares (1 forward por canal)")

    explanations: dict[str, dict[str, Any]] = {}
    all_metrics: dict[str, Any] = {}

    for outcome, indices in categories.items():
        if len(indices) == 0:
            continue
        chosen = pick[outcome](indices)
        pid = str(case_ids[chosen])
        rows = manifest[manifest["patient_id"] == pid]
        if rows.empty:
            continue

        rel_path = rows.iloc[0]["image_path"]
        img_path = Path(image_root) / rel_path
        try:
            explanation = explain_image(
                model=model, image_path=img_path, image_size=image_size,
                architecture=architecture, device=device,
                build_transforms_fn=build_transforms_fn, threshold=threshold,
                config=cfg, roi_mask=find_roi_mask_for(rel_path, roi_dir),
                conformal=conformal,
            )
        except Exception as exc:
            print(f"  Aviso: exemplar {outcome} ({pid}) falhou "
                  f"({type(exc).__name__}: {exc})")
            continue

        explanation.update({
            "outcome": outcome, "patient_id": pid,
            "true_label": INDEX_TO_LABEL[int(targets[chosen])],
            "pred_label": INDEX_TO_LABEL[int(preds[chosen])],
        })
        explanations[outcome] = explanation

        panel = output_dir / f"xai_{outcome.lower()}_panel.png"
        save_explanation_panel(
            explanation, panel,
            suptitle=(f"[{titles[outcome]}]  {pid}  |  "
                      f"Predito: {explanation['pred_label']}  |  "
                      f"Real: {explanation['true_label']}  |  "
                      f"P(alto grau) = {explanation['prob']:.3f}"))
        print(f"  {outcome}: {panel.name}")

        all_metrics[outcome] = {
            "patient_id": pid, "true_label": explanation["true_label"],
            "pred_label": explanation["pred_label"], **explanation["metrics"],
            "regions": explanation.get("regions") or [],
        }

    if not explanations:
        print("  Nenhum exemplar pode ser explicado.")
        return {}

    primary = (cfg.primary_method if cfg.primary_method in cfg.methods
              else cfg.methods[0])
    summary = save_exemplars_summary(explanations, primary,
                                     output_dir / "xai_exemplars_panel.png")
    print(f"  Painel-resumo: {summary}")

    metrics_path = output_dir / "xai_exemplars_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(all_metrics, fh, indent=2, ensure_ascii=False, default=json_default)
    print(f"  Metricas: {metrics_path}")

    print_metrics_table(all_metrics, primary)
    print_fidelity_ranking(all_metrics.values(), cfg.methods)
    return all_metrics


def print_fidelity_ranking(
    metric_dicts: Iterable[dict[str, Any]], methods: Sequence[str],
) -> None:
    """Ranking de fidelidade por método: ROAD gap e concordância com Occlusion.

    É a evidência para decidir qual método vira o primário — em vez de
    escolher a priori. `metric_dicts` é qualquer coleção de dicionários de
    métricas por imagem (os 4 exemplares, ou um lote inteiro) — quanto
    maior a coleção, mais estável a média.

    Os dois critérios respondem perguntas diferentes: ROAD gap mede se
    REMOVER a região muda a predição (perturbação); Occlusion-Dice mede se
    o mapa CONCORDA com onde tampar dói mais (concordância espacial direta,
    sem gradiente nem ativação). Um método que rankeia bem nos dois é mais
    defensável do que um que só rankeia bem no ROAD sozinho.
    """
    from .config import CLASS_DISCRIMINATIVE as _CD

    metodos_validos = [m for m in methods if m in _CD]
    road: dict[str, list[float]] = {m: [] for m in metodos_validos}
    occ: dict[str, list[float]] = {m: [] for m in metodos_validos}
    metodo_primario_config: str | None = None

    for m in metric_dicts:
        primario = m.get("road_method")
        if metodo_primario_config is None and primario:
            metodo_primario_config = primario
        if primario and primario in road and "road_road_gap" in m and np.isfinite(m["road_road_gap"]):
            road[primario].append(m["road_road_gap"])
        for chave, valor in m.items():
            if chave.startswith("road_gap_") and np.isfinite(valor):
                metodo = chave[len("road_gap_"):]
                if metodo in road:
                    road[metodo].append(valor)
            elif chave.startswith("dice_") and chave.endswith("_vs_occlusion") and np.isfinite(valor):
                metodo = chave[len("dice_"):-len("_vs_occlusion")]
                if metodo in occ:
                    occ[metodo].append(valor)

    linhas = [
        (m, float(np.mean(road[m])) if road[m] else None, len(road[m]),
         float(np.mean(occ[m])) if occ[m] else None, len(occ[m]))
        for m in metodos_validos if road[m] or occ[m]
    ]
    if len(linhas) < 2:
        return
    # ROAD decide o posto quando disponivel (e a metrica de perturbacao, mais
    # proxima de "isto causa a decisao"); Occlusion-Dice desempata quando ROAD
    # nao foi medido para o metodo.
    linhas.sort(key=lambda x: (x[1] if x[1] is not None else -1,
                               x[3] if x[3] is not None else -1), reverse=True)
    print("\n  Fidelidade por método (maior é melhor):")
    print(f"    {'':<3}{'método':<12} {'ROAD gap':>10} {'n':>4}   "
         f"{'Dice x Occlusion':>17} {'n':>4}")
    for posto, (metodo, m_road, n_road, m_occ, n_occ) in enumerate(linhas, start=1):
        marca = "  <- primário atual" if metodo == metodo_primario_config else ""
        road_txt = f"{m_road:>10.3f}" if m_road is not None else f"{'—':>10}"
        occ_txt = f"{m_occ:>17.3f}" if m_occ is not None else f"{'—':>17}"
        print(f"    {posto}. {metodo:<12} {road_txt} {n_road:>4}   {occ_txt} {n_occ:>4}{marca}")
    print()


def print_metrics_table(metrics: dict[str, Any], primary: str) -> None:
    print(f"\n  {'Caso':<6} {'P(alto)':>8} {'fora-ROI':>9} {'Regioes':>8} "
          f"{'Area':>7} {'AB top':>7} {'ROAD gap':>9} {'Conformal':>14}")
    print("  " + "-" * 76)
    for outcome, m in metrics.items():
        area = m.get("regions_area_frac")
        white = m.get("top_region_acetowhite_coverage")
        verdict = m.get("conformal_verdict", "—")
        print(f"  {outcome:<6} {m.get('probability', float('nan')):>8.3f} "
              f"{m.get(f'roi_leakage_{primary}', float('nan')):>8.1%} "
              f"{m.get('n_regions', 0):>8} "
              f"{(f'{area:.1%}' if area is not None else '—'):>7} "
              f"{(f'{white:.0%}' if white is not None else '—'):>7} "
              f"{m.get('road_road_gap', float('nan')):>9.2f} "
              f"{verdict:>14}")
    print()
