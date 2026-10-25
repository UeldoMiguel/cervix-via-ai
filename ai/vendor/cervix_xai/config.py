"""Constantes e configuração da camada de explicabilidade."""

from __future__ import annotations

from dataclasses import dataclass
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

INDEX_TO_LABEL = {0: "negative_or_low_grade", 1: "high_grade_or_cancer"}

#: Métodos com gradiente e discriminativos de classe — evidência clínica válida.
CLASS_DISCRIMINATIVE = (
    "gradcam", "gradcam++", "hirescam", "xgradcam", "layercam", "scorecam",
)
#: Métodos agnósticos de classe — só como controle negativo (Adebayo et al.).
CLASS_AGNOSTIC = ("eigencam",)

#: Testado com ranking ROAD+Occlusion num lote de 15 imagens (2026-08-17):
#: gradcam/hirescam/xgradcam empatam como os mais fiéis nos dois critérios ao
#: mesmo tempo (ROAD gap ~0,42, Dice x Occlusion ~0,18); scorecam ficou em
#: ÚLTIMO lugar nos dois (ROAD 0,231, Dice 0,090), apesar de ser o mais caro
#: computacionalmente — trocado por gradcam.
DEFAULT_METHODS = ("gradcam++", "gradcam", "eigencam")

ALL_METHODS = (
    "gradcam", "gradcam++", "scorecam", "eigencam",
    "layercam", "xgradcam", "hirescam",
)


@dataclass
class XAIConfig:
    """Parâmetros do pipeline de explicabilidade.

    Agrupa o que antes eram 15+ argumentos soltos repetidos em cada função.
    """

    # --- CAM ---
    methods: tuple[str, ...] = DEFAULT_METHODS
    aug_smooth: bool = False
    #: Score-CAM materializa (1,C,3,H,W) antes de fatiar em lotes: com os 1536
    #: canais do B3 a 384px são 2,5 GB, o que estoura uma GPU de 6 GB. Reduzir
    #: a entrada não perde nada — o mapa nativo é 12x12.
    scorecam_max_side: int = 224
    scorecam_batch: int = 16

    # --- Integrated Gradients ---
    with_ig: bool = True
    ig_baseline: str = "blur"
    ig_steps: int = 64
    n_segments: int = 250

    # --- ROI ---
    roi_margin: float = 0.03
    roi_hue_tolerance: int = 25
    #: Zera todos os mapas (CAM e IG) fora da ROI antes de consenso, fusão,
    #: detecção, Dice, ROAD e figuras. O vazamento fora-ROI é medido ANTES do
    #: mascaramento — depois ele seria 0 por construção e perderia o valor
    #: diagnóstico de denunciar shortcut learning.
    mask_maps_to_roi: bool = True

    # --- Acetobranco ---
    with_acetowhite: bool = True
    #: Peso do prior acetobranco na fusão. 0 = só o CAM, 1 = só a cor.
    #:
    #: PADRÃO 0.0 (fusão desligada), de propósito. Medido no split de teste:
    #: a fusão não melhorou a fidelidade ROAD (gap +0,223 no CAM puro contra
    #: +0,232 na fusão, melhor em 6 de 12 imagens — acaso). E a ROAD nem é o
    #: juiz certo: ela mede fidelidade AO MODELO, e fundir com um prior de cor
    #: que o modelo não usou só pode reduzi-la. Validar a fusão exigiria
    #: máscara de localização, que o IARC não tem.
    #: O mapa acetobranco continua sendo calculado e exibido — é informação
    #: clínica útil. O que está desligado é deixá-lo mover as caixas.
    acetowhite_weight: float = 0.0

    # --- Detecção de regiões ---
    detect_regions: bool = True
    #: Percentil mais baixo (era 0,85) alarga a máscara "quente" de CADA
    #: método individualmente; min_methods=3 compensa exigindo que mais
    #: métodos concordem no mesmo pixel. O efeito líquido é uma região de
    #: consenso mais estreita e mais robusta a um único método ruidoso,
    #: verificar no split de teste antes de fixar em definitivo.
    region_percentile: float = 0.80
    min_methods: int = 3
    #: Além das caixas de consenso, detecta as caixas de CADA método
    #: isoladamente, para o painel mostrar qual área cada um contemplou.
    regions_per_method: bool = True
    min_area_frac: float = 0.005
    max_regions: int = 5
    border_frac: float = 0.0
    #: Ajusta o contorno das regiões aos superpixels SLIC, para a borda seguir
    #: o tecido em vez da grade grosseira do mapa convolucional.
    snap_to_superpixels: bool = True

    # --- Método primário (consenso, fusão, ROAD) ---
    #: Score-CAM era o padrão por suposição ("mede impacto real perturbando a
    #: imagem, deve ser mais fiel") — testado com ranking ROAD+Occlusion num
    #: lote de 15 imagens (2026-08-17) e ficou em ÚLTIMO lugar nos dois
    #: critérios de fidelidade, entre os 6 métodos discriminativos. gradcam
    #: empatou com hirescam/xgradcam como o mais fiel nos dois critérios ao
    #: mesmo tempo, e é o mais barato dos três. Cai para o primeiro método
    #: discriminativo disponível se "gradcam" não estiver na lista rodada.
    primary_method: str = "gradcam"

    # --- Métricas ---
    with_road: bool = True
    road_percentiles: tuple[int, ...] = (20, 40, 60, 80)
    #: Roda ROAD em CADA método discriminativo, não só no primário. É o que
    #: permite ESCOLHER o método por fidelidade medida em vez de preferência a
    #: priori — mas multiplica o custo por método rodado, então fica desligado
    #: por padrão no lote e é ligado explicitamente nos exemplares.
    road_all_methods: bool = False

    # --- Conceitos (Deep Feature Factorization) ---
    with_concepts: bool = False
    n_concepts: int = 4

    # --- Occlusion Sensitivity (validação qualitativa) ---
    #: Desligado por padrão no lote: custa (H/stride)x(W/stride) forwards por
    #: imagem. Ligado explicitamente em `explain_exemplars` e em `xai --image`
    #: de uma imagem só, onde o custo é pagável e a validação vale a pena.
    with_occlusion: bool = False
    occlusion_patch_size: int = 64
    occlusion_stride: int = 32

    def with_overrides(self, **kwargs) -> "XAIConfig":
        """Cópia com campos substituídos; ignora None para facilitar o CLI."""
        data = {**self.__dict__}
        data.update({k: v for k, v in kwargs.items() if v is not None})
        return XAIConfig(**data)
