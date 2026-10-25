"""
cervix_xai — camada de explicabilidade do pipeline Cervix Visual AI.

Associação recomendada (testada com ranking ROAD+Occlusion num lote de 15
imagens, 2026-08-17 — gradcam/hirescam/xgradcam empataram como os mais fiéis
nos dois critérios; Score-CAM ficou em ÚLTIMO lugar nos dois, apesar de mais
caro, e deixou de ser o padrão):
    Grad-CAM     mapa primário, em todas as imagens.
    Grad-CAM++   segundo mapa do consenso — pondera gradiente, complementa.
    Score-CAM    conferência sem gradiente, só em subconjunto (custo alto,
                 fidelidade mais fraca nesta base — ver acima).
    LayerCAM     pirâmide de camadas; recupera resolução que o último mapa
                 convolucional (12x12 a 384px) não tem.
    Integrated
    Gradients    evidência ASSINADA (pró e contra), em superpixels, com
                 baseline borrada em vez de preta.
    Eigen-CAM    CONTROLE NEGATIVO, não evidência clínica: é agnóstico de
                 classe, então Eigen-CAM ~ Grad-CAM++ significa que a
                 explicação não carrega informação de classe (Adebayo et al.).

Além da saliência:
    acetowhite   segmentação colorimétrica CIELAB do epitélio acetobranco —
                 critério clínico declarado, não aprendido, e por isso
                 auditável. Funde-se ao CAM para as caixas caírem só onde há
                 evidência do modelo E aparência de lesão.
    detection    uma caixa por lesão, com score, restrita ao tecido.
    metrics      ROAD (fidelidade), Dice (concordância), predição conformal
                 (incerteza com cobertura garantida).

Módulos:
    config       constantes e XAIConfig
    utils        arrays, imagem, serialização
    targets      BinaryLogitTarget
    torch_utils  desembrulho de DataParallel, gradientes, device
    cam          registro de métodos e compute_cam
    attribution  Integrated Gradients e superpixels
    roi          ROI automática, máscara manual e vazamento
    acetowhite   segmentação acetobranca e fusão
    detection    regiões, anotação e desenho
    metrics      Dice, consenso, ROAD, conformal
    concepts     Deep Feature Factorization (exploratório)
    viz          painéis
    pipeline     explain_image e explain_exemplars
    cli          subcomando `xai`

Resultados experimentais. Não usar para decisão clínica.
"""

from __future__ import annotations

from .acetowhite import (
    acetowhite_map, acetowhite_mask, acetowhite_stats, fuse_with_cam,
)
from .attribution import (
    aggregate_superpixels, integrated_gradients, make_baseline,
    occlusion_sensitivity, superpixels,
)
from .cam import (
    ALL_METHODS, available_methods, compute_cam, directional_sanity_check,
    parse_methods, target_layers_for,
)
from .cli import (
    add_latent_subparser, add_xai_subparser, run_latent_command, run_xai_command,
)
from .concepts import concept_maps
from .config import (
    CLASS_AGNOSTIC, CLASS_DISCRIMINATIVE, DEFAULT_METHODS, INDEX_TO_LABEL, XAIConfig,
)
from .detection import (
    METHOD_COLORS, annotate_regions_with_acetowhite, detect_lesion_regions,
    draw_mask_contour, draw_regions, draw_regions_by_method, method_color,
)
from .embeddings import (
    embed_single_image, extract_embeddings, nearest_neighbors, project_2d,
)
from .metrics import ConformalBinary, consensus_map, dice_score, road_scores
from .pipeline import explain_exemplars, explain_image, print_fidelity_ranking
from .roi import (
    estimate_cervix_roi, find_roi_mask_for, load_roi_mask, resolve_roi, roi_leakage,
)
from .targets import BinaryLogitTarget
from .utils import load_rgb, normalize01, overlay_heatmap, to_uint8
from .viz import (
    build_total_merge, save_exemplars_summary, save_explanation_panel,
    save_knn_panel, save_latent_scatter,
)

__all__ = [
    "XAIConfig", "BinaryLogitTarget", "ConformalBinary",
    "ALL_METHODS", "DEFAULT_METHODS", "CLASS_AGNOSTIC", "CLASS_DISCRIMINATIVE",
    "INDEX_TO_LABEL",
    "compute_cam", "target_layers_for", "parse_methods", "available_methods",
    "directional_sanity_check",
    "integrated_gradients", "make_baseline", "occlusion_sensitivity", "superpixels",
    "aggregate_superpixels",
    "estimate_cervix_roi", "load_roi_mask", "resolve_roi", "find_roi_mask_for",
    "roi_leakage",
    "acetowhite_map", "acetowhite_mask", "acetowhite_stats", "fuse_with_cam",
    "detect_lesion_regions", "annotate_regions_with_acetowhite",
    "draw_regions", "draw_regions_by_method", "draw_mask_contour",
    "METHOD_COLORS", "method_color", "build_total_merge",
    "dice_score", "consensus_map", "road_scores",
    "concept_maps",
    "embed_single_image", "extract_embeddings", "nearest_neighbors", "project_2d",
    "explain_image", "explain_exemplars", "print_fidelity_ranking",
    "save_explanation_panel", "save_exemplars_summary",
    "save_latent_scatter", "save_knn_panel",
    "add_xai_subparser", "run_xai_command",
    "add_latent_subparser", "run_latent_command",
    "normalize01", "overlay_heatmap", "to_uint8", "load_rgb",
]
