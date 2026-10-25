"""Subcomando `xai` do pipeline principal."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from .cam import ALL_METHODS, directional_sanity_check, parse_methods
from .config import CLASS_AGNOSTIC, DEFAULT_METHODS, XAIConfig
from .embeddings import (
    embed_single_image, extract_embeddings, nearest_neighbors, project_2d,
)
from .metrics import ConformalBinary
from .pipeline import explain_image, print_fidelity_ranking
from .roi import find_roi_mask_for
from .torch_utils import predict_probability
from .utils import json_default
from .viz import save_explanation_panel, save_knn_panel, save_latent_scatter


def _main_default(name: str, fallback: str) -> str:
    """Reaproveita as constantes DEFAULT_* do script principal, se existirem."""
    main_module = sys.modules.get("__main__")
    value = getattr(main_module, name, None) if main_module else None
    return str(value) if value is not None else fallback


#: Extensoes aceitas ao varrer uma pasta.
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _scan_dir(folder: Path) -> list[Path]:
    """Imagens de uma pasta, recursivo e em ordem estavel."""
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def collect_images(image_args: list[str] | None,
                   image_dir: str | None) -> list[Path]:
    """Resolve --image e --image-dir numa lista de imagens, sem repetir.

    Um caminho de PASTA em --image tambem e aceito: ao arrastar-e-soltar, o
    sistema entrega pasta e arquivo do mesmo jeito, e recusar a pasta ali seria
    uma distincao que so o programa enxerga.
    """
    paths: list[Path] = []
    for raw in (image_args or []):
        p = Path(raw)
        if p.is_dir():
            achadas = _scan_dir(p)
            if not achadas:
                raise FileNotFoundError(f"Nenhuma imagem em: {p}")
            paths.extend(achadas)
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Nao encontrei: {raw}")

    if image_dir:
        d = Path(image_dir)
        if not d.is_dir():
            raise NotADirectoryError(f"Nao e uma pasta: {image_dir}")
        achadas = _scan_dir(d)
        if not achadas:
            raise FileNotFoundError(f"Nenhuma imagem em: {d}")
        paths.extend(achadas)

    vistas: set[Path] = set()
    unicas: list[Path] = []
    for p in paths:
        chave = p.resolve()
        if chave not in vistas:
            vistas.add(chave)
            unicas.append(p)
    return unicas


def add_xai_subparser(sub: Any) -> argparse.ArgumentParser:
    """Registra o subcomando `xai`. Chamar em build_parser() antes do return."""
    p = sub.add_parser(
        "xai",
        help="Explicabilidade multi-metodo com deteccao de lesao e acetobranco.",
    )
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--image", nargs="+", default=None, metavar="IMG",
                   help="Uma ou mais imagens. Omitido (e sem --image-dir), "
                        "roda sobre um split do manifesto.")
    p.add_argument("--image-dir", default=None, metavar="PASTA",
                   help="Explica todas as imagens de uma pasta (recursivo).")
    p.add_argument("--manifest", default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--threshold", type=float, default=None)

    g = p.add_argument_group("regiao de interesse")
    g.add_argument("--roi-mask", default=None,
                   help="Mascara manual de ROI para --image. PNG/JPG (>127 = tecido) "
                        "ou .npy. Mais defensavel que a heuristica automatica.")
    g.add_argument("--roi-dir", default=None,
                   help="Pasta com mascaras manuais nomeadas como as imagens "
                        "(ex.: AAAZ4.png para AAAZ4.jpg). Sem correspondencia, "
                        "cai na heuristica automatica.")
    g.add_argument("--roi-margin", type=float, default=None,
                   help="Erosao da ROI automatica, fracao do menor lado (padrao 0.03)")
    g.add_argument("--roi-hue-tolerance", type=int, default=None,
                   help="Tolerancia de matiz face ao dominante da imagem (padrao 25)")

    g = p.add_argument_group("metodos de saliencia")
    g.add_argument("--methods", default=",".join(DEFAULT_METHODS),
                   help=f"Separados por virgula. Disponiveis: {','.join(ALL_METHODS)}")
    g.add_argument("--aug-smooth", action="store_true",
                   help="TTA no CAM: ~6x mais lento, bem menos ruidoso")
    g.add_argument("--no-ig", action="store_true", help="Desativa Integrated Gradients")
    g.add_argument("--ig-baseline", choices=["blur", "black", "mean"], default=None)
    g.add_argument("--ig-steps", type=int, default=None)
    g.add_argument("--concepts", action="store_true",
                   help="Deep Feature Factorization (exploratorio)")
    g.add_argument("--n-concepts", type=int, default=None)
    g.add_argument("--occlusion", action="store_true",
                   help="Occlusion Sensitivity (validacao qualitativa, caro — "
                        "so vale para poucas imagens)")
    g.add_argument("--occlusion-patch-size", type=int, default=None)
    g.add_argument("--occlusion-stride", type=int, default=None)

    g = p.add_argument_group("acetobranco e deteccao")
    g.add_argument("--no-acetowhite", action="store_true",
                   help="Desativa a segmentacao acetobranca e a fusao")
    g.add_argument("--acetowhite-weight", type=float, default=None,
                   help="Peso do prior acetobranco na fusao, 0-1 (padrao 0.5). "
                        "0 = so o CAM")
    g.add_argument("--no-boxes", action="store_true", help="Desativa as caixas")
    g.add_argument("--min-methods", type=int, default=None,
                   help="Metodos que devem concordar. 2 = preciso, 1 = sensivel")
    g.add_argument("--region-percentile", type=float, default=None)
    g.add_argument("--max-regions", type=int, default=None)
    g.add_argument("--no-snap", action="store_true",
                   help="Nao ajustar as bordas das regioes aos superpixels")

    g.add_argument("--primary-method", default=None,
                   help="Método que ancora consenso/fusão/ROAD (padrão scorecam)")

    g = p.add_argument_group("metricas")
    g.add_argument("--no-road", action="store_true", help="Desativa ROAD")
    g.add_argument("--road-all-methods", action="store_true",
                   help="ROAD em todos os métodos discriminativos, não só o "
                        "primário — caro, mas dá o ranking de fidelidade")
    g.add_argument("--sanity-check", action="store_true",
                   help="Dice(classe+, classe-); referencia 0,19-0,21, falha > 0,50")
    g.add_argument("--conformal-alpha", type=float, default=0.10,
                   help="1-alpha e a cobertura alvo dos conjuntos conformais")
    g.add_argument("--no-conformal", action="store_true",
                   help="Nao calibrar predicao conformal no split de validacao")
    return p


def add_latent_subparser(sub: Any) -> argparse.ArgumentParser:
    """Registra o subcomando `latent`: kNN e projeção 2D do espaço latente."""
    p = sub.add_parser(
        "latent",
        help="Espaco latente: kNN (casos semelhantes) e projecao 2D (UMAP/t-SNE).",
    )
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--split", default="all",
                   help="'all' usa o manifesto inteiro (padrao); ou train/val/test")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--query", default=None,
                   help="Imagem de consulta para o kNN: caminho de arquivo, "
                        "caminho relativo do manifesto, ou patient_id. Sem "
                        "isto, so a projecao 2D e' gerada.")
    p.add_argument("--k", type=int, default=5, help="Numero de vizinhos (kNN)")
    p.add_argument("--n-neighbors", type=int, default=15,
                   help="Parametro n_neighbors do UMAP (ignorado no fallback t-SNE)")
    p.add_argument("--min-dist", type=float, default=0.1, help="Parametro min_dist do UMAP")
    p.add_argument("--threshold", type=float, default=None,
                   help="Limiar de decisao marcado no grafico. Sem isto, usa o "
                        "gravado no checkpoint (ou 0.5).")
    return p


def _resolve_query(
    query: str, manifest: pd.DataFrame, image_root: Path,
) -> tuple[Path, int | None, str | None]:
    """Resolve `--query` num caminho de imagem + rotulo/paciente, se conhecidos.

    Aceita, nesta ordem: caminho de arquivo existente; caminho relativo igual
    a `image_path` no manifesto; `patient_id` (usa a primeira imagem do caso).
    """
    direto = Path(query)
    if direto.is_file():
        rows = manifest[manifest["image_path"] == query]
        if not rows.empty:
            row = rows.iloc[0]
            return direto, int(row["target"]), str(row["patient_id"])
        return direto, None, None

    rows = manifest[manifest["image_path"] == query]
    if not rows.empty:
        row = rows.iloc[0]
        return image_root / query, int(row["target"]), str(row["patient_id"])

    rows = manifest[manifest["patient_id"].astype(str) == str(query)]
    if not rows.empty:
        row = rows.iloc[0]
        return image_root / row["image_path"], int(row["target"]), str(row["patient_id"])

    raise FileNotFoundError(
        f"Consulta '{query}' nao e um arquivo existente, nem um image_path "
        f"ou patient_id do manifesto.")


def run_latent_command(
    args: argparse.Namespace,
    load_checkpoint_model_fn: Callable[..., tuple[nn.Module, dict, torch.device]],
    build_transforms_fn: Callable[[int], dict],
) -> dict[str, Any]:
    checkpoint = args.checkpoint or _main_default(
        "DEFAULT_CHECKPOINT", "outputs/arquivo_unico/best_model.pt")
    output_dir = Path(args.output_dir or _main_default(
        "DEFAULT_OUTPUT_DIR", "outputs/arquivo_unico")) / "latent"
    output_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt, device = load_checkpoint_model_fn(checkpoint, args.device)
    architecture = ckpt["architecture"]
    image_size = int(ckpt["image_size"])

    manifest_path = args.manifest or _main_default("DEFAULT_MANIFEST",
                                                    "data/iarc/manifest.csv")
    image_root = Path(args.data_dir or _main_default("DEFAULT_DATA_DIR", "data/iarc"))
    manifest = pd.read_csv(manifest_path)
    frame = manifest if args.split == "all" else manifest[manifest["split"] == args.split]
    if frame.empty:
        raise ValueError(f"Split '{args.split}' vazio em {manifest_path}")

    print(f"\nEspaco latente | {architecture} | {image_size}px | {device}")
    print(f"Extraindo embeddings de {len(frame)} imagens "
         f"({'todo o manifesto' if args.split == 'all' else f'split {args.split}'})...")
    pool = extract_embeddings(model, architecture, frame, image_root, image_size,
                              device, build_transforms_fn)
    print(f"  {pool['embeddings'].shape[0]} embeddings de {pool['embeddings'].shape[1]}-D")

    coords, method_name = project_2d(pool["embeddings"], seed=args.seed,
                                     n_neighbors=args.n_neighbors, min_dist=args.min_dist)
    print(f"  Projecao 2D: {method_name}"
         f"{'' if method_name == 'UMAP' else '  (umap-learn nao encontrado — usando t-SNE)'}")

    result: dict[str, Any] = {
        "n_images": int(pool["embeddings"].shape[0]),
        "embedding_dim": int(pool["embeddings"].shape[1]),
        "projection_method": method_name,
    }

    highlight_idx = None
    query_embedding, query_prob = None, None
    query_target, query_patient = None, None

    if args.query:
        query_path, query_target, query_patient = _resolve_query(
            args.query, manifest, image_root)
        # Se a consulta ja esta no pool extraido, reaproveita o embedding (nao
        # roda o forward de novo) e pode marca-la no scatter; senao, embeda
        # so ela e busca dentro do pool mesmo assim.
        rel = str(query_path.relative_to(image_root)) if _is_relative(query_path, image_root) else None
        if rel is not None and rel in pool["image_ids"]:
            highlight_idx = pool["image_ids"].index(rel)
            query_embedding = pool["embeddings"][highlight_idx]
            query_prob = float(pool["probabilities"][highlight_idx])
        else:
            query_embedding, query_prob = embed_single_image(
                model, architecture, query_path, image_size, device, build_transforms_fn)

    # Mesmo criterio do comando `xai`: o limiar acompanha o checkpoint, para
    # que a figura mostre a decisao que o modelo de fato toma em producao, e
    # nao um 0,5 arbitrario.
    limiar = (args.threshold if getattr(args, "threshold", None) is not None
              else float(ckpt.get("threshold", 0.5)))
    result["threshold"] = limiar

    scatter_path = save_latent_scatter(
        coords, pool["targets"], method_name, output_dir / "latent_scatter.png",
        probabilities=pool["probabilities"], highlight_idx=highlight_idx,
        threshold=limiar)
    print(f"  Dispersao 2D: {scatter_path}")

    table = pd.DataFrame({
        "image_path": pool["image_ids"], "patient_id": pool["patient_ids"],
        "target": pool["targets"], "probability": pool["probabilities"],
        "coord_1": coords[:, 0], "coord_2": coords[:, 1],
    })
    csv_path = output_dir / "latent_embeddings.csv"
    table.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"  Coordenadas + metadados: {csv_path}")
    result["scatter"] = str(scatter_path)
    result["embeddings_csv"] = str(csv_path)

    if args.query:
        idx, sims = nearest_neighbors(
            query_embedding, pool["embeddings"], k=args.k,
            exclude_patient_id=query_patient, patient_ids=pool["patient_ids"])
        neighbors = [{
            "image_path": pool["image_paths"][i], "patient_id": pool["patient_ids"][i],
            "target": int(pool["targets"][i]), "probability": float(pool["probabilities"][i]),
            "similarity": float(s),
        } for i, s in zip(idx, sims)]

        knn_path = save_knn_panel(
            query_path, query_prob if query_prob is not None else float("nan"),
            query_target if query_target is not None else -1, neighbors,
            output_dir / "latent_knn.png")
        print(f"\nConsulta: {query_path}")
        print(f"  P(alto grau) = {query_prob:.3f}" if query_prob is not None else "")
        print(f"  {len(neighbors)} vizinho(s) mais proximo(s):")
        for rank, nb in enumerate(neighbors, start=1):
            print(f"    #{rank}  sim={nb['similarity']:.3f}  "
                 f"P={nb['probability']:.3f}  alvo={nb['target']}  "
                 f"caso={nb['patient_id']}  {Path(nb['image_path']).name}")
        print(f"  Painel: {knn_path}")

        result["query"] = str(query_path)
        result["query_probability"] = query_prob
        result["neighbors"] = neighbors
        result["knn_panel"] = str(knn_path)

    summary_path = output_dir / "latent_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False, default=json_default)
    print(f"\nResumo: {summary_path}\n")
    return result


def _is_relative(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _config_from_args(args: argparse.Namespace) -> XAIConfig:
    return XAIConfig().with_overrides(
        methods=parse_methods(args.methods),
        aug_smooth=args.aug_smooth or None,
        with_ig=False if args.no_ig else None,
        ig_baseline=args.ig_baseline,
        ig_steps=args.ig_steps,
        roi_margin=args.roi_margin,
        roi_hue_tolerance=args.roi_hue_tolerance,
        with_acetowhite=False if args.no_acetowhite else None,
        acetowhite_weight=args.acetowhite_weight,
        detect_regions=False if args.no_boxes else None,
        region_percentile=args.region_percentile,
        min_methods=args.min_methods,
        max_regions=args.max_regions,
        snap_to_superpixels=False if args.no_snap else None,
        primary_method=args.primary_method,
        with_road=False if args.no_road else None,
        road_all_methods=args.road_all_methods or None,
        with_concepts=args.concepts or None,
        n_concepts=args.n_concepts,
        with_occlusion=args.occlusion or None,
        occlusion_patch_size=args.occlusion_patch_size,
        occlusion_stride=args.occlusion_stride,
    )


def _case_probabilities(
    model: nn.Module,
    frame: pd.DataFrame,
    image_root: Path,
    image_size: int,
    device: torch.device,
    build_transforms_fn: Callable[[int], dict],
) -> tuple[np.ndarray, np.ndarray]:
    """Probabilidade media por paciente e rotulo, para calibracao conformal.

    Agrega por paciente porque imagens do mesmo caso sao correlacionadas, e a
    garantia conformal exige unidades trocaveis.
    """
    transform = build_transforms_fn(image_size)["eval"]
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        image = Image.open(image_root / row["image_path"]).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        records.append({"patient_id": row["patient_id"],
                        "target": int(row["target"]),
                        "prob": predict_probability(model, tensor)})
    table = pd.DataFrame(records).groupby("patient_id").agg(
        prob=("prob", "mean"), target=("target", "first")).reset_index()
    return table["prob"].to_numpy(), table["target"].to_numpy()


def run_xai_command(
    args: argparse.Namespace,
    load_checkpoint_model_fn: Callable[..., tuple[nn.Module, dict, torch.device]],
    build_transforms_fn: Callable[[int], dict],
) -> dict[str, Any]:
    checkpoint = args.checkpoint or _main_default(
        "DEFAULT_CHECKPOINT", "outputs/arquivo_unico/best_model.pt")
    output_dir = Path(args.output_dir or _main_default(
        "DEFAULT_OUTPUT_DIR", "outputs/arquivo_unico")) / "xai"
    output_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt, device = load_checkpoint_model_fn(checkpoint, args.device)
    architecture = ckpt["architecture"]
    image_size = int(ckpt["image_size"])
    threshold = (args.threshold if args.threshold is not None
                 else float(ckpt.get("threshold", 0.5)))
    cfg = _config_from_args(args)

    print(f"\nXAI | {architecture} | {image_size}px | limiar={threshold:.3f} | {device}")
    print(f"Metodos: {', '.join(cfg.methods)}")
    for m in cfg.methods:
        if m in CLASS_AGNOSTIC:
            print(f"  Nota: {m} e agnostico de classe — CONTROLE, nao evidencia.")
    n_disc = sum(1 for m in cfg.methods if m not in CLASS_AGNOSTIC)
    if cfg.detect_regions and cfg.min_methods > n_disc:
        print(f"  Aviso: --min-methods={cfg.min_methods} mas ha {n_disc} metodo(s) "
              f"discriminativo(s); sera usado {n_disc}.")

    manifest_path = args.manifest or _main_default("DEFAULT_MANIFEST",
                                                   "data/iarc/manifest.csv")
    image_root = Path(args.data_dir or _main_default("DEFAULT_DATA_DIR", "data/iarc"))

    # --- Calibracao conformal no split de validacao ---
    conformal = None
    if not args.no_conformal and Path(manifest_path).exists():
        manifest_all = pd.read_csv(manifest_path)
        val = manifest_all[manifest_all["split"] == "val"]
        if not val.empty:
            probs, targets = _case_probabilities(model, val, image_root, image_size,
                                                 device, build_transforms_fn)
            conformal = ConformalBinary(alpha=args.conformal_alpha).calibrate(probs, targets)
            print(f"Conformal calibrado em {conformal.n_calibration} casos de validacao "
                  f"| alpha={conformal.alpha:.2f} | qhat={conformal.qhat:.3f}")

    imagens = collect_images(args.image, args.image_dir)

    # --- Uma imagem: painel e relatorio detalhado ---
    if len(imagens) == 1:
        alvo = imagens[0]
        roi = args.roi_mask or find_roi_mask_for(alvo, args.roi_dir)
        explanation = explain_image(
            model=model, image_path=alvo, image_size=image_size,
            architecture=architecture, device=device,
            build_transforms_fn=build_transforms_fn, threshold=threshold,
            config=cfg, roi_mask=roi, conformal=conformal)
        panel = save_explanation_panel(
            explanation, output_dir / f"{alvo.stem}_xai.png")
        print(f"\nPainel: {panel}")

        if args.sanity_check:
            tensor = build_transforms_fn(image_size)["eval"](
                Image.open(alvo).convert("RGB")).unsqueeze(0).to(device)
            d = directional_sanity_check(model, architecture, tensor, config=cfg)
            explanation["metrics"]["dice_positive_vs_negative"] = d
            print(f"Sanity check direcional: Dice(classe+, classe-) = {d:.3f}  "
                  f"[{'OK' if d < 0.50 else 'ALERTA'}]  (referencia 0,19-0,21)")

        payload = {k: v for k, v in explanation["metrics"].items()}
        payload["regions"] = explanation.get("regions") or []
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=json_default))
        return payload

    # --- Varias imagens avulsas (lista ou pasta) ---
    if imagens:
        if args.limit:
            imagens = imagens[:args.limit]
        print(f"Explicando {len(imagens)} imagens\n")
        # Sem manifesto por tras: nao ha rotulo verdadeiro nem patient_id, entao
        # a avaliacao conformal agregada nao se aplica — so as predicoes.
        itens = [{"path": p, "rel": p.name, "patient_id": None, "true_label": None}
                 for p in imagens]
        return _explain_batch(
            itens, model=model, image_size=image_size, architecture=architecture,
            device=device, build_transforms_fn=build_transforms_fn,
            threshold=threshold, cfg=cfg, conformal=conformal,
            roi_dir=args.roi_dir, output_dir=output_dir, tag="selecao")

    # --- Lote sobre um split do manifesto ---
    manifest = pd.read_csv(manifest_path)
    frame = manifest[manifest["split"] == args.split]
    if frame.empty:
        raise ValueError(f"Split '{args.split}' vazio em {manifest_path}")
    if args.limit:
        frame = frame.head(args.limit)

    print(f"Explicando {len(frame)} imagens do split '{args.split}'\n")
    itens = [{"path": image_root / row["image_path"], "rel": row["image_path"],
              "patient_id": row.get("patient_id"), "true_label": row.get("label")}
             for _, row in frame.iterrows()]
    return _explain_batch(
        itens, model=model, image_size=image_size, architecture=architecture,
        device=device, build_transforms_fn=build_transforms_fn,
        threshold=threshold, cfg=cfg, conformal=conformal,
        roi_dir=args.roi_dir, output_dir=output_dir, tag=args.split)


def _explain_batch(
    itens: list[dict[str, Any]],
    *,
    model: nn.Module,
    image_size: int,
    architecture: str,
    device: torch.device,
    build_transforms_fn: Callable[[int], dict],
    threshold: float,
    cfg: XAIConfig,
    conformal: ConformalBinary | None,
    roi_dir: str | None,
    output_dir: Path,
    tag: str,
) -> dict[str, Any]:
    """Explica varias imagens reaproveitando modelo e calibracao conformal.

    Serve tanto ao lote sobre um split do manifesto quanto a uma pasta ou lista
    avulsa. Itens sem rotulo (`true_label=None`) apenas nao entram na avaliacao
    conformal agregada, que precisa do rotulo verdadeiro.
    """
    rows: list[dict[str, Any]] = []
    all_regions: dict[str, list] = {}
    panel_dir = output_dir / "panels"
    total = len(itens)

    for i, item in enumerate(itens, start=1):
        img_path, rel = Path(item["path"]), item["rel"]
        try:
            explanation = explain_image(
                model=model, image_path=img_path, image_size=image_size,
                architecture=architecture, device=device,
                build_transforms_fn=build_transforms_fn, threshold=threshold,
                config=cfg, roi_mask=find_roi_mask_for(rel, roi_dir),
                conformal=conformal)
        except Exception as exc:
            print(f"  [{i}/{total}] {img_path.name}: FALHOU "
                  f"({type(exc).__name__}: {exc})")
            continue
        save_explanation_panel(explanation, panel_dir / f"{Path(rel).stem}_xai.png")
        regions = explanation.get("regions") or []
        all_regions[str(rel)] = regions
        rows.append({"patient_id": item.get("patient_id"), "image_path": rel,
                     "true_label": item.get("true_label"), **explanation["metrics"]})
        print(f"  [{i}/{total}] {img_path.name}  P={explanation['prob']:.3f}  "
              f"{len(regions)} regiao(oes)")

    if not rows:
        print("Nenhuma imagem explicada.")
        return {}

    print(f"\nPaineis: {panel_dir}")
    table = pd.DataFrame(rows)
    csv_path = output_dir / f"xai_metrics_{tag}.csv"
    table.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"\nMetricas por imagem: {csv_path}")

    regions_path = output_dir / f"xai_regions_{tag}.json"
    with regions_path.open("w", encoding="utf-8") as fh:
        json.dump(all_regions, fh, indent=2, ensure_ascii=False, default=json_default)
    print(f"Caixas por imagem:    {regions_path}")

    numeric = table.select_dtypes(include=[np.number])
    summary = {c: float(numeric[c].mean()) for c in numeric.columns}

    # DISPERSAO das metricas de concordancia e fidelidade.
    #
    # A media sozinha esconde o que importa. Nos exemplares, o Dice entre
    # Grad-CAM++ e Score-CAM deu 0,000 — as duas nao se sobrepoem em NADA.
    # Uma media de 0,15 misturando pares que concordam e pares que discordam
    # totalmente nao permite distinguir os dois casos, e e justamente essa
    # distincao que sustenta (ou derruba) o consenso das caixas.
    for coluna in numeric.columns:
        if not coluna.startswith(("dice_", "road_", "roi_leakage_")):
            continue
        serie = numeric[coluna].dropna()
        if serie.empty:
            continue
        summary[f"{coluna}__mediana"] = float(serie.median())
        summary[f"{coluna}__desvio"] = float(serie.std(ddof=1)) if len(serie) > 1 else 0.0
        summary[f"{coluna}__min"] = float(serie.min())
        summary[f"{coluna}__max"] = float(serie.max())
        summary[f"{coluna}__n"] = int(len(serie))
        if coluna.startswith("dice_"):
            # Fracao de imagens em que os dois metodos NAO se sobrepoem.
            summary[f"{coluna}__frac_zero"] = float((serie <= 1e-9).mean())

    colunas_dice = [c for c in numeric.columns if c.startswith("dice_")]
    if colunas_dice:
        print("\nConcordancia entre metodos (Dice), por par:")
        print(f"  {'par':<38} {'media':>7} {'mediana':>8} {'desvio':>7} {'sem sobrepor':>13}")
        for c in sorted(colunas_dice):
            s = numeric[c].dropna()
            if s.empty:
                continue
            print(f"  {c.replace('dice_', ''):<38} {s.mean():>7.3f} {s.median():>8.3f} "
                  f"{(s.std(ddof=1) if len(s) > 1 else 0.0):>7.3f} "
                  f"{(s <= 1e-9).mean():>12.1%}")

    print_fidelity_ranking(rows, cfg.methods)

    # A avaliacao conformal agregada exige rotulo verdadeiro e agrupamento por
    # paciente; uma pasta avulsa nao tem nem um nem outro, e ai ela e omitida.
    tem_rotulos = (conformal is not None and "probability" in table
                   and table["patient_id"].notna().any()
                   and table["true_label"].notna().any())
    if tem_rotulos:
        case_table = table.dropna(subset=["patient_id"]).groupby("patient_id").agg(
            prob=("probability", "mean"),
            label=("true_label", "first")).reset_index()
        ys = (case_table["label"] == "high_grade_or_cancer").astype(int).to_numpy()
        summary.update(conformal.evaluate(case_table["prob"].to_numpy(), ys))
        print(f"\nConformal em '{tag}': "
              f"cobertura={summary['coverage']:.1%} "
              f"(alvo {summary['target_coverage']:.0%}) | "
              f"abstencao={summary['abstention_rate']:.1%}")

    summary_path = output_dir / f"xai_summary_{tag}.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, default=json_default)
    print(f"Resumo: {summary_path}\n")
    for key in sorted(summary):
        if key.startswith(("dice_", "roi_leakage_", "road_", "acetowhite_", "coverage")):
            print(f"  {key:<44} {summary[key]:>8.4f}")
    return summary
