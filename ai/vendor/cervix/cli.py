"""Interface de linha de comando."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import torch
from PIL import Image

from .config import (
    DEFAULT_ACERVO_DIR, DEFAULT_CHECKPOINT, DEFAULT_DATA_DIR, DEFAULT_IARC_ZIP,
    DEFAULT_MANIFEST, DEFAULT_META_XLSX, DEFAULT_OUTPUT_DIR, ROI_AUTO_DIR,
)
from .data.dataset import load_manifest
from .models.build import arquiteturas_disponiveis, tamanho_exigido
from .models.multiview import SUPPORTED_ARCHITECTURES
from .data.prepare import prepare_iarc_dataset
from .data.transforms import build_transforms
from .demo import run_demo
from .inference import evaluate_checkpoint, load_checkpoint_model, predict_image
from .relatorio import gerar_relatorio_completo
from .analise_logits import analisar as analisar_logits
from .analise_logits import cams_por_metodo
from .concordancia import avaliar_concordancia
from .prompts_lesao import gerar_boxes
from .roi_sam import CHECKPOINT_PADRAO, gerar_roi_sam
from .tabela_cruzada import gerar_tabela_cruzada
from .legacy_gradcam import GradCAM, _gradcam_target_layer
from .terminal.display import (
    enable_windows_ansi, show_dataset_samples_terminal, show_gradcam_terminal,
    show_image_terminal,
)
from .evaluation.ensemble import evaluate_ensemble, predict_ensemble_image
from .training.localizacao import train_localizacao
from .training.multilabel import train_multilabel
from .training.multiview import train_multiview
from .training.selfsup import exportar_backbone_imagenet, pretrain_rotation
from .training.crossval import cross_validate
from .training.train import train_model
from .xai_bridge import cervix_xai

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pipeline IARC — imagens visuais do colo uterino."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--zip", dest="zip_path", default=str(DEFAULT_IARC_ZIP))
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("demo")
    p.add_argument("--zip", dest="zip_path", default=str(DEFAULT_IARC_ZIP))
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("train")
    p.add_argument("--manifest",         default=str(DEFAULT_MANIFEST))
    p.add_argument("--image-root",       default=str(DEFAULT_DATA_DIR))
    p.add_argument("--output-dir",       default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--architecture",
                   choices=arquiteturas_disponiveis(),
                   default="efficientnet_b4")
    p.add_argument("--no-pretrained",    action="store_true")
    p.add_argument("--image-size",       type=int,   default=384)
    p.add_argument("--batch-size",       type=int,   default=8)
    p.add_argument("--epochs",           type=int,   default=80)
    p.add_argument("--freeze-epochs",    type=int,   default=5)
    p.add_argument("--patience",         type=int,   default=20)
    p.add_argument("--lr",               type=float, default=3e-4)
    p.add_argument("--weight-decay",     type=float, default=0.01)
    p.add_argument("--dropout",          type=float, default=0.20)
    p.add_argument("--mixup-alpha",      type=float, default=0.4)
    p.add_argument("--loss-type",        choices=["focal", "label_smoothing", "tversky", "focal_tversky"], default="focal")
    p.add_argument("--tversky-beta",     type=float, default=0.6,
                   help="So com --loss-type tversky ou focal_tversky. Peso "
                        "do falso negativo no indice de Tversky (alpha=1-beta "
                        "e o peso do falso positivo); >0,5 favorece "
                        "sensibilidade. Padrao 0.6 (era 2/3=0.667: MEDIDO "
                        "neste projeto que colapsava o treino para prever "
                        "positivo quase sempre -- Spec~0, AUC~acaso, com "
                        "~137 casos de treino). Se 0.6 ainda colapsar, "
                        "reduza mais (0.55) ou volte para --loss-type focal.")
    p.add_argument("--focal-tversky-gamma", type=float, default=1.5,
                   help="So com --loss-type focal_tversky. Expoente 1/gamma "
                        "aplicado sobre (1-TI) -- concentra o gradiente nos "
                        "exemplos dificeis (TI baixo). gamma=1.0 equivale a "
                        "--loss-type tversky puro. Pensado para desequilibrio "
                        "de classe EXTREMO; este acervo tem ~38%% de "
                        "prevalencia, entao o ganho esperado e incerto.")
    p.add_argument("--pos-weight-mult",  type=float, default=1.0,
                   help="Multiplicador ALÉM da razão neg/pos. Padrão 1.0: o "
                        "peso corrige só o desbalanceamento e o ponto de "
                        "operação fica por conta do limiar. Era 1.5, que "
                        "ajustava a mesma coisa duas vezes.")
    p.add_argument("--balancear-batch",  action="store_true",
                   help="Cada lote de treino sai com metade positivos, "
                        "metade negativos (reposição na classe "
                        "minoritária) -- ao invés de amostragem aleatória "
                        "simples. ATENCAO -- MESMO BOTAO: com isto ligado, "
                        "--pos-weight-mult deixa de multiplicar a razão "
                        "neg/pos natural (que some dentro do lote) e passa "
                        "a multiplicar 1,0 -- combine os dois só de "
                        "propósito, sabendo que os efeitos se somam.")
    p.add_argument("--no-color-jitter",  action="store_true",
                   help="Tira jitter de cor do augmentation — o achado de VIA é a "
                        "própria mudança de cor do tecido")
    p.add_argument("--no-recortar-roi",  action="store_true",
                   help="Desliga o recorte pela caixa da ROI (LIGADO por "
                        "padrao desde que passou a ser combinado com "
                        "letterbox -- ver RedimensionarComLetterbox em "
                        "cervix/data/transforms.py). Medido: +0,020 de AUC "
                        "na sonda linear (ganha em 8/8 particoes). ATENCAO: "
                        "muda o referencial de coordenadas do Grad-CAM e "
                        "esvazia a metrica de vazamento fora da ROI -- "
                        "desligue para reproduzir analises de XAI feitas "
                        "no quadro cheio.")
    p.add_argument("--roi-dir-recorte",  default=None,
                   help="Pasta das mascaras para o recorte. Padrao: "
                        "outputs/roi_auto.")
    p.add_argument("--pretrained-backbone", default=None,
                   help="Checkpoint de 'pretrain' — sobrepõe os pesos do "
                        "backbone antes do treino supervisionado")
    p.add_argument("--no-temp-scaling",  action="store_true",
                   help="Desativa temperature scaling pós-treino")
    p.add_argument("--threshold",        type=float, default=None,
                   help="Limiar fixo de decisão (ex: 0.35). Se omitido, otimiza no val.")
    p.add_argument("--bootstrap",        type=int,   default=500)
    p.add_argument("--device",           default="auto")
    p.add_argument("--seed",             type=int,   default=42)

    p = sub.add_parser("crossval",
                       help="Validacao cruzada por caso, com predicoes fora-da-dobra.")
    p.add_argument("--manifest",         default=str(DEFAULT_MANIFEST))
    p.add_argument("--image-root",       default=str(DEFAULT_DATA_DIR))
    p.add_argument("--output-dir",       default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--folds",            type=int,   default=5)
    p.add_argument("--architecture",
                   choices=arquiteturas_disponiveis(),
                   default="efficientnet_b4")
    p.add_argument("--no-pretrained",    action="store_true")
    p.add_argument("--image-size",       type=int,   default=384)
    p.add_argument("--batch-size",       type=int,   default=8)
    p.add_argument("--epochs",           type=int,   default=80)
    p.add_argument("--freeze-epochs",    type=int,   default=5)
    p.add_argument("--patience",         type=int,   default=20)
    p.add_argument("--lr",               type=float, default=3e-4)
    p.add_argument("--weight-decay",     type=float, default=0.01)
    p.add_argument("--dropout",          type=float, default=0.20)
    p.add_argument("--mixup-alpha",      type=float, default=0.4)
    p.add_argument("--loss-type",        choices=["focal", "label_smoothing", "tversky", "focal_tversky"], default="focal")
    p.add_argument("--tversky-beta",     type=float, default=0.6,
                   help="So com --loss-type tversky ou focal_tversky. Peso "
                        "do falso negativo no indice de Tversky (alpha=1-beta "
                        "e o peso do falso positivo); >0,5 favorece "
                        "sensibilidade. Padrao 0.6 (era 2/3=0.667: MEDIDO "
                        "neste projeto que colapsava o treino para prever "
                        "positivo quase sempre -- Spec~0, AUC~acaso, com "
                        "~137 casos de treino). Se 0.6 ainda colapsar, "
                        "reduza mais (0.55) ou volte para --loss-type focal.")
    p.add_argument("--focal-tversky-gamma", type=float, default=1.5,
                   help="So com --loss-type focal_tversky. Expoente 1/gamma "
                        "aplicado sobre (1-TI) -- concentra o gradiente nos "
                        "exemplos dificeis (TI baixo). gamma=1.0 equivale a "
                        "--loss-type tversky puro. Pensado para desequilibrio "
                        "de classe EXTREMO; este acervo tem ~38%% de "
                        "prevalencia, entao o ganho esperado e incerto.")
    p.add_argument("--pos-weight-mult",  type=float, default=1.0)
    p.add_argument("--balancear-batch",  action="store_true",
                   help="Cada lote de treino sai com metade positivos, "
                        "metade negativos. ATENCAO -- MESMO BOTAO: some "
                        "efeito com --pos-weight-mult>1.0, ver --help de "
                        "'train'.")
    p.add_argument("--no-color-jitter",  action="store_true")
    p.add_argument("--pretrained-backbone", default=None)
    p.add_argument("--no-temp-scaling",  action="store_true")
    p.add_argument("--threshold",        type=float, default=None)
    p.add_argument("--inner-val",        type=float, default=0.15,
                   help="Fracao das dobras de treino reservada a validacao interna")
    p.add_argument("--bootstrap",        type=int,   default=2000)
    p.add_argument("--device",           default="auto")
    p.add_argument("--no-recortar-roi",  action="store_true",
                   help="Desliga o recorte pela caixa da ROI (LIGADO por "
                        "padrao). Ver --help de 'train' para a explicacao "
                        "completa.")
    p.add_argument("--roi-dir-recorte",  default=None)
    p.add_argument("--seed",             type=int,   default=42)

    p = sub.add_parser("evaluate")
    p.add_argument("--checkpoint",  default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--manifest",    default=str(DEFAULT_MANIFEST))
    p.add_argument("--data-dir",    default=str(DEFAULT_DATA_DIR))
    p.add_argument("--output-dir",  default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--batch-size",  type=int, default=8)
    p.add_argument("--bootstrap",   type=int, default=500)
    p.add_argument("--device",      default="auto")
    p.add_argument("--seed",        type=int, default=42)

    p = sub.add_parser("pretrain",
                       help="Pre-treino do backbone. Padrao: ImageNet (sem treino).")
    p.add_argument("--metodo", choices=["imagenet", "rotnet"], default="imagenet",
                   help="imagenet: grava os pesos do ImageNet, instantaneo, e "
                        "o padrao. rotnet: pretexto auto-supervisionado nas "
                        "imagens sem rotulo -- medido, ele no maximo EMPATA "
                        "com o ImageNet e costuma piorar; existe para "
                        "reproduzir a comparacao.")
    p.add_argument("--data-dir",     default=str(DEFAULT_ACERVO_DIR))
    p.add_argument("--output-dir",   default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--architecture",
                   choices=SUPPORTED_ARCHITECTURES,
                   default="efficientnet_b4")
    p.add_argument("--image-size",   type=int,   default=384)
    p.add_argument("--no-pretrained", action="store_true",
                   help="Parte de peso ALEATORIO em vez do ImageNet. Medido: "
                        "o backbone que sai assim rende AUC 0,567 na sonda "
                        "linear, pior que peso aleatorio sem pretexto (0,674). "
                        "Existe so para reproduzir essa comparacao.")
    p.add_argument("--batch-size",   type=int,   default=8)
    p.add_argument("--epochs",       type=int,   default=20)
    p.add_argument("--lr",           type=float, default=1e-4,
                   help="Partindo do ImageNet, o risco e ESQUECER o que ele "
                        "sabe; 1e-3 era a taxa de quem partia do zero.")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--device",       default="auto")
    p.add_argument("--seed",         type=int,   default=42)

    p = sub.add_parser("train-multiview",
                       help="Treino com duas vistas por caso (antes/depois do acido).")
    p.add_argument("--manifest",         default=str(DEFAULT_MANIFEST))
    p.add_argument("--image-root",       default=str(DEFAULT_DATA_DIR))
    p.add_argument("--output-dir",       default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--architecture",
                   choices=SUPPORTED_ARCHITECTURES,
                   default="efficientnet_b4")
    p.add_argument("--no-pretrained",    action="store_true")
    p.add_argument("--image-size",       type=int,   default=384)
    p.add_argument("--batch-size",       type=int,   default=8)
    p.add_argument("--epochs",           type=int,   default=80)
    p.add_argument("--freeze-epochs",    type=int,   default=5)
    p.add_argument("--patience",         type=int,   default=20)
    p.add_argument("--lr",               type=float, default=3e-4)
    p.add_argument("--weight-decay",     type=float, default=0.01)
    p.add_argument("--dropout",          type=float, default=0.20)
    p.add_argument("--loss-type",        choices=["focal", "label_smoothing", "tversky", "focal_tversky"], default="focal")
    p.add_argument("--tversky-beta",     type=float, default=0.6,
                   help="So com --loss-type tversky ou focal_tversky. Peso "
                        "do falso negativo no indice de Tversky (alpha=1-beta "
                        "e o peso do falso positivo); >0,5 favorece "
                        "sensibilidade. Padrao 0.6 (era 2/3=0.667: MEDIDO "
                        "neste projeto que colapsava o treino para prever "
                        "positivo quase sempre -- Spec~0, AUC~acaso, com "
                        "~137 casos de treino). Se 0.6 ainda colapsar, "
                        "reduza mais (0.55) ou volte para --loss-type focal.")
    p.add_argument("--focal-tversky-gamma", type=float, default=1.5,
                   help="So com --loss-type focal_tversky. Expoente 1/gamma "
                        "aplicado sobre (1-TI) -- concentra o gradiente nos "
                        "exemplos dificeis (TI baixo). gamma=1.0 equivale a "
                        "--loss-type tversky puro. Pensado para desequilibrio "
                        "de classe EXTREMO; este acervo tem ~38%% de "
                        "prevalencia, entao o ganho esperado e incerto.")
    p.add_argument("--pos-weight-mult",  type=float, default=1.0)
    p.add_argument("--no-color-jitter",  action="store_true")
    p.add_argument("--no-recortar-roi",  action="store_true",
                   help="Desliga o recorte pela caixa da ROI (LIGADO por "
                        "padrao, aplicado independentemente em cada vista "
                        "antes/depois). Ver --help de 'train' para a "
                        "explicacao completa.")
    p.add_argument("--roi-dir-recorte",  default=None)
    p.add_argument("--threshold",        type=float, default=None)
    p.add_argument("--bootstrap",        type=int,   default=500)
    p.add_argument("--device",           default="auto")
    p.add_argument("--seed",             type=int,   default=42)

    p = sub.add_parser("train-multilabel",
                       help="Treino multi-rotulo: um sigmoid por subcriterio "
                            "de Swede (Aceto uptake, Margins, Vessels, "
                            "Lesion size, Iodine uptake).")
    p.add_argument("--manifest",         default=str(DEFAULT_MANIFEST))
    p.add_argument("--meta-xlsx",        default=str(DEFAULT_META_XLSX))
    p.add_argument("--image-root",       default=str(DEFAULT_DATA_DIR))
    p.add_argument("--output-dir",       default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--architecture",
                   choices=arquiteturas_disponiveis(),
                   default="efficientnet_b4")
    p.add_argument("--no-pretrained",    action="store_true")
    p.add_argument("--image-size",       type=int,   default=384)
    p.add_argument("--batch-size",       type=int,   default=8)
    p.add_argument("--epochs",           type=int,   default=80)
    p.add_argument("--freeze-epochs",    type=int,   default=5)
    p.add_argument("--patience",         type=int,   default=15)
    p.add_argument("--lr",               type=float, default=3e-4)
    p.add_argument("--weight-decay",     type=float, default=0.01)
    p.add_argument("--dropout",          type=float, default=0.20)
    p.add_argument("--no-color-jitter",  action="store_true")
    p.add_argument("--device",           default="auto")
    p.add_argument("--seed",             type=int,   default=42)

    p = sub.add_parser("train-localizacao",
                       help="Treino de localizacao: um sigmoid por hora do "
                            "relogio (1-12) + multiplos quadrantes + lesao "
                            "extensa.")
    p.add_argument("--manifest",         default=str(DEFAULT_MANIFEST))
    p.add_argument("--meta-xlsx",        default=str(DEFAULT_META_XLSX))
    p.add_argument("--image-root",       default=str(DEFAULT_DATA_DIR))
    p.add_argument("--output-dir",       default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--architecture",
                   choices=arquiteturas_disponiveis(),
                   default="efficientnet_b4")
    p.add_argument("--no-pretrained",    action="store_true")
    p.add_argument("--image-size",       type=int,   default=384)
    p.add_argument("--batch-size",       type=int,   default=8)
    p.add_argument("--epochs",           type=int,   default=80)
    p.add_argument("--freeze-epochs",    type=int,   default=5)
    p.add_argument("--patience",         type=int,   default=15)
    p.add_argument("--lr",               type=float, default=3e-4)
    p.add_argument("--weight-decay",     type=float, default=0.01)
    p.add_argument("--dropout",          type=float, default=0.20)
    p.add_argument("--no-color-jitter",  action="store_true")
    p.add_argument("--device",           default="auto")
    p.add_argument("--seed",             type=int,   default=42)
    p.add_argument("--horas-independentes", action="store_true",
                   help="Volta ao comportamento antigo: sigmoides soltos "
                        "em vez do grupo softmax. So para ablacao — foi essa "
                        "formulacao que colapsou (ver training/localizacao.py).")

    p = sub.add_parser("ensemble-predict",
                       help="Probabilidade media dos modelos de crossval, 1 imagem.")
    p.add_argument("--image",         required=True)
    p.add_argument("--ensemble-dir",  required=True,
                   help="Pasta com fold_1.pt..fold_N.pt (gravada por 'crossval')")
    p.add_argument("--image-size",    type=int, default=384)
    p.add_argument("--device",        default="auto")

    p = sub.add_parser("ensemble-evaluate",
                       help="Avalia o ensemble de crossval num split do manifesto.")
    p.add_argument("--ensemble-dir",  required=True)
    p.add_argument("--manifest",      default=str(DEFAULT_MANIFEST))
    p.add_argument("--image-root",    default=str(DEFAULT_DATA_DIR))
    p.add_argument("--output-dir",    default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--split",         default="test")
    p.add_argument("--batch-size",    type=int, default=8)
    p.add_argument("--bootstrap",     type=int, default=500)
    p.add_argument("--seed",          type=int, default=42)

    p = sub.add_parser("predict")
    p.add_argument("--image",      required=True)
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--device",     default="auto")

    p = sub.add_parser("predict-completo",
                       help="Classificacao + achados (Swede) + localizacao "
                            "(relogio), numa imagem so.")
    p.add_argument("--image",               required=True)
    p.add_argument("--checkpoint",          default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--pasta-multirrotulo",  default=None,
                   help="Pasta de saida de um 'train-multilabel' ja rodado")
    p.add_argument("--pasta-localizacao",   default=None,
                   help="Pasta de saida de um 'train-localizacao' ja rodado")
    p.add_argument("--limiar-achado",       type=float, default=0.5)
    p.add_argument("--device",              default="auto")

    p = sub.add_parser("tabela-cruzada",
                       help="Junta binario + multi-rotulo + localizacao "
                            "por caso, num split inteiro, num CSV so.")
    p.add_argument("--checkpoint",          default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--pasta-multirrotulo",  default=None)
    p.add_argument("--pasta-localizacao",   default=None)
    p.add_argument("--manifest",            default=str(DEFAULT_MANIFEST))
    p.add_argument("--image-root",          default=str(DEFAULT_DATA_DIR))
    p.add_argument("--output-dir",          default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--split",               default="test",
                   help="train, val, test, ou 'all' para juntar os 3 (padrão: test)")
    p.add_argument("--device",              default="auto")

    p = sub.add_parser("concordancia-xai",
                       help="Valida se o Grad-CAM do binario e o modelo de "
                            "localizacao apontam para a mesma hora do colo.")
    p.add_argument("--checkpoint",          default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--pasta-localizacao",   required=True,
                   help="Pasta de saida de um 'train-localizacao' ja rodado")
    p.add_argument("--manifest",            default=str(DEFAULT_MANIFEST))
    p.add_argument("--image-root",          default=str(DEFAULT_DATA_DIR))
    p.add_argument("--output-dir",          default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--split",               default="test",
                   help="train, val, test, ou 'all' para juntar os 3 (padrão: test)")
    p.add_argument("--metodo",              default="gradcam",
                   help="Metodo de CAM (padrão: gradcam, o melhor no ranking "
                        "de fidelidade ROAD+Occlusion)")
    p.add_argument("--limiar",              type=float, default=0.5)
    p.add_argument("--device",              default="auto")

    p = sub.add_parser("box-prompts",
                       help="Gera box prompts setoriais a partir dos rotulos "
                            "(horas + %% do colo) + paineis de conferencia.")
    p.add_argument("--manifest",   default=str(DEFAULT_MANIFEST))
    p.add_argument("--meta-xlsx",  default=str(DEFAULT_META_XLSX))
    p.add_argument("--image-root", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--split",      default="all")
    p.add_argument("--roi-dir",    default=None,
                   help="Pasta com mascaras manuais de ROI (mesmo nome-base da "
                        "imagem). Recomendado: a heuristica automatica e' "
                        "suspeita em 86%% das imagens deste acervo.")
    p.add_argument("--margem",     type=float, default=0.05,
                   help="Folga da caixa, em fracao do raio da ROI (padrao 0.05)")
    p.add_argument("--paineis",    type=int, default=12)
    p.add_argument("--seed",       type=int, default=42)

    p = sub.add_parser(
        "limiar",
        help="Recalcula o limiar a partir das predicoes fora-da-dobra.")
    p.add_argument("--oof", default=str(DEFAULT_OUTPUT_DIR
                                        / "crossval_oof_predictions.csv"),
                   help="CSV fora-da-dobra do crossval.")
    p.add_argument("--criterio", default="spec_sens",
                   choices=["spec_sens", "youden", "f1_sens"],
                   help="spec_sens: maxima especificidade com sensibilidade "
                        "minima garantida (padrao, e o que rastreamento pede).")
    p.add_argument("--sens-minima", type=float, default=0.90,
                   help="Exigida POR DOBRA, nao no agregado. Medido: pedir "
                        "0,90 por dobra entrega ~0,878 de sensibilidade "
                        "agregada, nao 0,90 exato (amostra pequena por dobra "
                        "faz a sensibilidade saltar em degraus). Passe 0,95 "
                        "para uma garantia mais forte (~0,946 agregado), ao "
                        "custo de especificidade bem menor (~0,30).")
    p.add_argument("--aplicar-em", default=None,
                   help="CSV de predicoes (target,probability) onde medir o "
                        "limiar escolhido. Opcional.")
    p.add_argument("--gravar-em", default=None,
                   help="Checkpoint .pt cujo campo 'threshold' sera atualizado.")

    p = sub.add_parser("roi-sam",
                       help="Gera as mascaras de ROI do acervo com SAM zero-shot.")
    p.add_argument("--roi-dir",     default=str(ROI_AUTO_DIR),
                   help="Onde gravar. Padrao outputs/roi_auto; roi_manual "
                        "fica reservada a correcao humana.")
    p.add_argument("--checkpoint",  default=str(CHECKPOINT_PADRAO))
    p.add_argument("--manifest",    default=str(DEFAULT_MANIFEST))
    p.add_argument("--image-root",  default=str(DEFAULT_DATA_DIR))
    p.add_argument("--tipo",        default="vit_b",
                   choices=["vit_b", "vit_l", "vit_h"])
    p.add_argument("--device",      default="auto")
    p.add_argument("--sobrescrever", action="store_true",
                   help="Refaz mascaras ja existentes (apaga revisao manual)")
    p.add_argument("--mascara-livre", action="store_true",
                   help="Grava a mascara do SAM sem ajustar a elipse")

    p = sub.add_parser("analise-logits",
                       help="Logits, calibracao e os casos de maior erro de "
                            "confianca, para uma ou mais arquiteturas.")
    p.add_argument("--checkpoint", action="append", required=True,
                   help="Pode repetir: --checkpoint A.pt --checkpoint B.pt. "
                        "Varios modelos habilitam o boxplot comparativo.")
    p.add_argument("--manifest",   default=str(DEFAULT_MANIFEST))
    p.add_argument("--image-root", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--split",      default="test",
                   help="train, val, test, ou 'all' (padrao: test)")
    p.add_argument("--piores",     type=int, default=20,
                   help="Quantos casos de maior erro de confianca listar")
    p.add_argument("--device",     default="auto")

    p = sub.add_parser("cams-por-metodo",
                       help="Um arquivo de mapa de calor POR METODO, para a "
                            "mesma imagem (o comando 'xai' gera um painel unico).")
    p.add_argument("--image",      required=True)
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--methods",    default=None,
                   help="Lista separada por virgula. Sem isto, usa todos.")
    p.add_argument("--roi-dir",    default=None,
                   help="Pasta das mascaras de ROI. Sem isto, usa a manual "
                        "quando existe para a imagem, senao a automatica.")
    p.add_argument("--device",     default="auto")

    p = sub.add_parser("show", help="Exibe imagens ou GradCAM no terminal.")
    p.add_argument("--image",       help="Imagem a exibir (caminho)")
    p.add_argument("--checkpoint",  default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--device",      default="auto")
    p.add_argument("--width",       type=int, default=80,
                   help="Largura em colunas (padrão 80)")
    p.add_argument("--samples",     action="store_true",
                   help="Mostrar amostras do dataset em vez de uma imagem")
    p.add_argument("--manifest",    default=str(DEFAULT_MANIFEST))
    p.add_argument("--data-dir",    default=str(DEFAULT_DATA_DIR))
    p.add_argument("--n-per-class", type=int, default=3)

    if cervix_xai is not None:
        cervix_xai.add_xai_subparser(sub)
        cervix_xai.add_latent_subparser(sub)

    return parser


def comando_limiar(args) -> None:
    """Recalcula o ponto de operacao sem retreinar nada.

    Existe como comando separado porque a escolha do limiar NAO precisa de
    treino: ela e uma decisao sobre probabilidades ja calculadas. Separar
    permite trocar de criterio, ou de sensibilidade minima exigida, e ver o
    efeito em segundos em vez de horas -- e deixa explicito que ponto de
    operacao e decisao clinica, nao hiperparametro de treino.
    """
    import json

    import pandas as pd

    from .limiar import aplicar, descrever, limiar_de_dobras

    escolha = limiar_de_dobras(args.oof, criterio=args.criterio,
                               sens_minima=args.sens_minima)
    print(f"Limiar a partir de {escolha['n_casos']} casos fora-da-dobra")
    print(f"  criterio {args.criterio}, sensibilidade minima "
          f"{args.sens_minima:.2f}\n")
    print(descrever(escolha))

    if args.aplicar_em:
        d = pd.read_csv(args.aplicar_em)
        col_p = next((c for c in d.columns if "prob" in c.lower()), None)
        if col_p is None or "target" not in d.columns:
            raise SystemExit(
                f"{args.aplicar_em} precisa das colunas 'target' e uma de "
                f"probabilidade; achei {list(d.columns)}")
        m = aplicar(d["target"].to_numpy(int), d[col_p].to_numpy(float),
                    escolha["limiar"])
        print(f"\nEm {Path(args.aplicar_em).name} ({m['tp'] + m['fn']} "
              f"positivos, {m['tn'] + m['fp']} negativos):")
        print(f"  sensibilidade  {m['sens']:.2f}   IC95% "
              f"[{m['sens_ic95'][0]:.2f}, {m['sens_ic95'][1]:.2f}]"
              f"   ({m['tp']}/{m['tp'] + m['fn']})")
        print(f"  especificidade {m['spec']:.2f}   IC95% "
              f"[{m['spec_ic95'][0]:.2f}, {m['spec_ic95'][1]:.2f}]"
              f"   ({m['tn']}/{m['tn'] + m['fp']})")
        print(f"  F1             {m['f1']:.2f}")
        print("\n  Os intervalos sao largos porque o conjunto e pequeno. "
              "Uma diferenca\n  dentro deles nao e evidencia de melhora.")

    if args.gravar_em:
        import torch
        destino = Path(args.gravar_em)
        ckpt = torch.load(destino, map_location="cpu", weights_only=False)
        anterior = float(ckpt.get("threshold", 0.5))
        ckpt["threshold"] = escolha["limiar"]
        ckpt["threshold_origem"] = {"metodo": "media_das_dobras",
                                    "provisorio": False, **escolha}
        torch.save(ckpt, destino)
        print(f"\n  {destino.name}: threshold {anterior:.2f} -> "
              f"{escolha['limiar']:.2f}")

    saida = Path(args.oof).parent / "limiar_escolhido.json"
    saida.write_text(json.dumps(escolha, indent=2, ensure_ascii=False),
                     encoding="utf-8")
    print(f"\n  gravado: {saida}")


def main() -> None:
    if len(sys.argv) == 1:
        sys.argv.append("train")

    args = build_parser().parse_args()

    # MaxViT e CoAtNet particionam a entrada em janelas de tamanho fixo e
    # ESTOURAM em qualquer resolução que não seja a delas — não degradam,
    # falham. Corrigir aqui evita carregar modelo e dataset para só então
    # quebrar na primeira iteração.
    exigido = tamanho_exigido(getattr(args, "architecture", "") or "")
    if exigido is not None and getattr(args, "image_size", exigido) != exigido:
        print(f"AVISO: {args.architecture} exige entrada {exigido}x{exigido}; "
              f"ajustando --image-size de {args.image_size} para {exigido}.")
        args.image_size = exigido

    if args.command == "prepare":
        prepare_iarc_dataset(args.zip_path, args.data_dir, args.seed)
    elif args.command == "demo":
        run_demo(args.zip_path, args.data_dir, args.output_dir, args.seed)
    elif args.command == "train":
        train_model(
            manifest_path=args.manifest,
            image_root=args.image_root,
            output_dir=args.output_dir,
            architecture=args.architecture,
            pretrained=not args.no_pretrained,
            image_size=args.image_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            freeze_backbone_epochs=args.freeze_epochs,
            patience=args.patience,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            mixup_alpha=args.mixup_alpha,
            loss_type=args.loss_type,
            tversky_beta=args.tversky_beta,
            focal_tversky_gamma=args.focal_tversky_gamma,
            pos_weight_multiplier=args.pos_weight_mult,
            balancear_batch=args.balancear_batch,
            color_jitter=not args.no_color_jitter,
            recortar_roi=not args.no_recortar_roi, roi_dir=args.roi_dir_recorte,
            pretrained_backbone=args.pretrained_backbone,
            temperature_scaling=not args.no_temp_scaling,
            fixed_threshold=args.threshold,
            bootstrap_iterations=args.bootstrap,
            device_name=args.device,
            seed=args.seed,
        )
    elif args.command == "crossval":
        cross_validate(
            manifest_path=args.manifest,
            image_root=args.image_root,
            output_dir=args.output_dir,
            folds=args.folds,
            architecture=args.architecture,
            pretrained=not args.no_pretrained,
            image_size=args.image_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            freeze_backbone_epochs=args.freeze_epochs,
            patience=args.patience,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            mixup_alpha=args.mixup_alpha,
            loss_type=args.loss_type,
            tversky_beta=args.tversky_beta,
            focal_tversky_gamma=args.focal_tversky_gamma,
            pos_weight_multiplier=args.pos_weight_mult,
            balancear_batch=args.balancear_batch,
            color_jitter=not args.no_color_jitter,
            pretrained_backbone=args.pretrained_backbone,
            temperature_scaling=not args.no_temp_scaling,
            fixed_threshold=args.threshold,
            inner_val_fraction=args.inner_val,
            bootstrap_iterations=args.bootstrap,
            device_name=args.device,
            seed=args.seed,
            recortar_roi=not args.no_recortar_roi,
            roi_dir=args.roi_dir_recorte,
        )
    elif args.command == "evaluate":
        evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            manifest_path=args.manifest,
            image_root=args.data_dir,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            bootstrap_iterations=args.bootstrap,
            device_name=args.device,
            seed=args.seed,
        )
    elif args.command == "pretrain":
        if args.metodo == "imagenet":
            exportar_backbone_imagenet(
                output_dir=args.output_dir, architecture=args.architecture,
                image_size=args.image_size,
            )
        else:
            pretrain_rotation(
                data_dir=args.data_dir, output_dir=args.output_dir,
                pretrained=not args.no_pretrained,
                architecture=args.architecture, image_size=args.image_size,
                batch_size=args.batch_size, epochs=args.epochs,
                learning_rate=args.lr, weight_decay=args.weight_decay,
                val_fraction=args.val_fraction, device_name=args.device,
                seed=args.seed,
            )
    elif args.command == "train-multiview":
        train_multiview(
            manifest_path=args.manifest, image_root=args.image_root,
            output_dir=args.output_dir, architecture=args.architecture,
            pretrained=not args.no_pretrained, image_size=args.image_size,
            batch_size=args.batch_size, epochs=args.epochs,
            freeze_backbone_epochs=args.freeze_epochs, patience=args.patience,
            learning_rate=args.lr, weight_decay=args.weight_decay,
            dropout=args.dropout,
            loss_type=args.loss_type, tversky_beta=args.tversky_beta,
            focal_tversky_gamma=args.focal_tversky_gamma,
            pos_weight_multiplier=args.pos_weight_mult,
            color_jitter=not args.no_color_jitter,
            recortar_roi=not args.no_recortar_roi, roi_dir=args.roi_dir_recorte,
            fixed_threshold=args.threshold,
            bootstrap_iterations=args.bootstrap, device_name=args.device, seed=args.seed,
        )
    elif args.command == "train-multilabel":
        train_multilabel(
            manifest_path=args.manifest, meta_xlsx=args.meta_xlsx,
            image_root=args.image_root, output_dir=args.output_dir,
            architecture=args.architecture, pretrained=not args.no_pretrained,
            image_size=args.image_size, batch_size=args.batch_size,
            epochs=args.epochs, freeze_backbone_epochs=args.freeze_epochs,
            patience=args.patience, learning_rate=args.lr,
            weight_decay=args.weight_decay, dropout=args.dropout,
            color_jitter=not args.no_color_jitter,
            device_name=args.device, seed=args.seed,
        )
    elif args.command == "train-localizacao":
        train_localizacao(
            manifest_path=args.manifest, meta_xlsx=args.meta_xlsx,
            image_root=args.image_root, output_dir=args.output_dir,
            architecture=args.architecture, pretrained=not args.no_pretrained,
            image_size=args.image_size, batch_size=args.batch_size,
            epochs=args.epochs, freeze_backbone_epochs=args.freeze_epochs,
            patience=args.patience, learning_rate=args.lr,
            weight_decay=args.weight_decay, dropout=args.dropout,
            color_jitter=not args.no_color_jitter,
            device_name=args.device, seed=args.seed,
            horas_independentes=args.horas_independentes,
        )
    elif args.command == "ensemble-predict":
        predict_ensemble_image(
            image_path=args.image, ensemble_dir=args.ensemble_dir,
            image_size=args.image_size, device_name=args.device,
        )
    elif args.command == "ensemble-evaluate":
        evaluate_ensemble(
            ensemble_dir=args.ensemble_dir, manifest_path=args.manifest,
            image_root=args.image_root, output_dir=args.output_dir,
            batch_size=args.batch_size, bootstrap_iterations=args.bootstrap,
            split=args.split, seed=args.seed,
        )
    elif args.command == "predict":
        predict_image(args.image, args.checkpoint, args.device)

    elif args.command == "predict-completo":
        gerar_relatorio_completo(
            image_path=args.image, checkpoint_binario=args.checkpoint,
            pasta_multirrotulo=args.pasta_multirrotulo,
            pasta_localizacao=args.pasta_localizacao,
            limiar_achado=args.limiar_achado, device_name=args.device,
        )

    elif args.command == "tabela-cruzada":
        gerar_tabela_cruzada(
            checkpoint_binario=args.checkpoint,
            pasta_multirrotulo=args.pasta_multirrotulo,
            pasta_localizacao=args.pasta_localizacao,
            manifest_path=args.manifest, image_root=args.image_root,
            output_dir=args.output_dir, split=args.split, device_name=args.device,
        )

    elif args.command == "concordancia-xai":
        avaliar_concordancia(
            checkpoint_binario=args.checkpoint,
            pasta_localizacao=args.pasta_localizacao,
            manifest_path=args.manifest, image_root=args.image_root,
            output_dir=args.output_dir, split=args.split, metodo=args.metodo,
            limiar=args.limiar, device_name=args.device,
        )

    elif args.command == "box-prompts":
        gerar_boxes(
            manifest_path=args.manifest, meta_xlsx=args.meta_xlsx,
            image_root=args.image_root, output_dir=args.output_dir,
            split=args.split, roi_dir=args.roi_dir, margem=args.margem,
            n_painéis=args.paineis, seed=args.seed,
        )

    elif args.command == "limiar":
        comando_limiar(args)

    elif args.command == "roi-sam":
        gerar_roi_sam(
            roi_dir=args.roi_dir, checkpoint=args.checkpoint,
            manifest_path=args.manifest, image_root=args.image_root,
            tipo=args.tipo, device=args.device,
            sobrescrever=args.sobrescrever, como_elipse=not args.mascara_livre,
        )

    elif args.command == "analise-logits":
        analisar_logits(
            checkpoints=args.checkpoint, manifest_path=args.manifest,
            image_root=args.image_root, output_dir=args.output_dir,
            split=args.split, device_name=args.device, n_piores=args.piores,
        )

    elif args.command == "cams-por-metodo":
        cams_por_metodo(
            checkpoint=args.checkpoint, image_path=args.image,
            output_dir=args.output_dir, device_name=args.device,
            roi_dir=args.roi_dir,
            metodos=([m.strip() for m in args.methods.split(",") if m.strip()]
                     if args.methods else None),
        )

    elif args.command == "xai":
        cervix_xai.run_xai_command(args, load_checkpoint_model, build_transforms)

    elif args.command == "latent":
        cervix_xai.run_latent_command(args, load_checkpoint_model, build_transforms)

    elif args.command == "show":
        enable_windows_ansi()

        if args.samples:
            manifest = load_manifest(args.manifest)
            show_dataset_samples_terminal(
                manifest,
                image_root=args.data_dir,
                n_per_class=args.n_per_class,
                width_per_image=args.width // 4,
            )
        elif args.image:
            
            if Path(args.checkpoint).exists():
                model, ckpt, device = load_checkpoint_model(args.checkpoint, args.device)
                image_size = int(ckpt["image_size"])
                threshold  = float(ckpt.get("threshold", 0.5))
                image = Image.open(args.image).convert("RGB")
                w, h = image.size
                tensor = build_transforms(image_size)["eval"](image).unsqueeze(0).to(device)
                target_layer = _gradcam_target_layer(model, ckpt["architecture"])
                gradcam = GradCAM(model, target_layer)
                with torch.no_grad():
                    prob = float(torch.sigmoid(model(tensor).squeeze()).item())
                heatmap = gradcam.generate(tensor)
                gradcam.remove_hooks()
                heatmap = cv2.resize(heatmap, (w, h))
                show_gradcam_terminal(
                    image, heatmap, prob, threshold, width=args.width
                )
            else:
                show_image_terminal(args.image, width=args.width,
                                    title=Path(args.image).name)
        else:
            print("Use --image <caminho> ou --samples")


if __name__ == "__main__":
    main()
