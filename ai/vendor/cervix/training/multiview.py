"""Treino do modelo de duas vistas (antes/depois do ácido, por caso).

Mesma disciplina do treino de vista única — peso de classe, differential LR,
temperature scaling, threshold otimizado na validação — mas com um laço de
treino próprio (`_train_epoch_paired`) porque o modelo recebe DOIS tensores
por exemplo, não um.

MIXUP FICA DE FORA aqui, de propósito: misturar duas vistas já pareadas com
outras duas vistas de outro exemplo (4 imagens interpolando em par) é
composição sem precedente testado — mais risco do que o ganho conhecido do
mixup em vista única justifica pagar num recurso novo.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import (DEFAULT_DATA_DIR, DEFAULT_MANIFEST, DEFAULT_OUTPUT_DIR,
                      ROI_AUTO_DIR)
from ..data.dataset import CervixPairedDataset, load_manifest
from ..data.pairing import attach_before_images
from ..data.transforms import build_transforms
from ..evaluation.metrics import (
    aggregate_case_predictions, binary_metrics, bootstrap_confidence_intervals,
    optimize_threshold,
)
from ..models.losses import FocalLoss, FocalTverskyLoss, LabelSmoothingBCE, TverskyLoss
from ..recorte import cobertura as recorte_cobertura
from ..recorte import construir as construir_recorte
from ..models.multiview import build_two_view_model, set_backbone_trainable
from ..utils import ensure_dir, select_device, set_seed, write_json


def _loader_pareado(manifesto, image_root, image_size, batch_size, split,
                    color_jitter, num_workers, shuffle, recorte=None):
    frame = manifesto[manifesto["split"] == split].copy()
    tfm = build_transforms(image_size, color_jitter=color_jitter)
    ds = CervixPairedDataset(frame, image_root=image_root,
                             transform=tfm["train" if split == "train" else "eval"],
                             recorte=recorte)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())


def _train_epoch_paired(model, loader, criterion, optimizer, device, epoch, epochs):
    model.train()
    perda_total, n = 0.0, 0
    barra = tqdm(loader, desc=f"Treino (2 vistas) {epoch + 1}/{epochs}", leave=False)
    for antes, depois, alvo, _ in barra:
        antes, depois, alvo = antes.to(device), depois.to(device), alvo.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(antes, depois)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"Logits inválidos na época {epoch + 1}")
        loss = criterion(logits, alvo)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        bs = antes.size(0)
        perda_total += float(loss.item()) * bs
        n += bs
        barra.set_postfix(loss=f"{loss.item():.4f}")
    return perda_total / max(n, 1)


@torch.no_grad()
def predict_loader_paired(model: nn.Module, loader: DataLoader, device: torch.device,
                          temperature: float = 1.0) -> dict[str, Any]:
    """Equivalente a `predict.predict_loader`, para o modelo de duas vistas.

    TTA por flip horizontal nas duas vistas simultaneamente — não faz sentido
    espelhar só uma delas, já que são a mesma cena.
    """
    model.eval()
    T = max(temperature, 1e-3)
    alvos, probs, ids = [], [], []
    for antes, depois, alvo, pid in loader:
        antes, depois = antes.to(device), depois.to(device)
        p1 = torch.sigmoid(model(antes, depois) / T)
        p2 = torch.sigmoid(model(torch.flip(antes, dims=[3]),
                                 torch.flip(depois, dims=[3])) / T)
        probs.extend(((p1 + p2) / 2).cpu().numpy().tolist())
        alvos.extend(alvo.numpy().tolist())
        ids.extend(list(pid))
    return {"targets": np.asarray(alvos, dtype=int),
           "probabilities": np.asarray(probs, dtype=float), "patient_ids": ids}


def train_multiview(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    image_root: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    architecture: str = "efficientnet_b3",
    pretrained: bool = True,
    image_size: int = 384,
    batch_size: int = 8,
    epochs: int = 80,
    freeze_backbone_epochs: int = 5,
    patience: int = 20,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    dropout: float = 0.20,
    loss_type: str = "focal",
    tversky_beta: float = 0.6,
    focal_tversky_gamma: float = 1.5,
    # 1,0, como no treino de vista unica: `pos_weight` e o limiar sao o MESMO
    # botao — os dois deslocam o ponto de operacao —, e usar os dois ajusta a
    # mesma coisa duas vezes. Medido no acervo com o multiplicador em 1,5:
    # 80% dos casos NEGATIVOS recebiam probabilidade acima de 0,5, e a faixa
    # inteira de probabilidades encolhia para [0,39 - 0,77]. Numa dobra, a
    # mediana dos negativos (0,568) e a dos positivos (0,600) ficaram a 0,032
    # de distancia — a AUC era 0,798, mas nao existia corte utilizavel, e a
    # especificidade desabou para 0,098.
    pos_weight_multiplier: float = 1.0,
    color_jitter: bool = True,
    recortar_roi: bool = True,
    roi_dir: str | Path | None = None,
    fixed_threshold: float | None = None,
    bootstrap_iterations: int = 500,
    device_name: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    manifesto = load_manifest(manifest_path)
    manifesto = attach_before_images(manifesto)
    cobertura = manifesto["before_image_path"].notna().mean()
    n_casos_par = manifesto.loc[manifesto["before_image_path"].notna(),
                                "patient_id"].nunique()
    print(f"Multi-vista: {n_casos_par} de {manifesto['patient_id'].nunique()} casos "
          f"com as duas vistas em disco ({cobertura:.0%} das imagens). Os demais "
          f"usam a vista 'depois' duas vezes.")

    output_dir = ensure_dir(output_dir)
    device = select_device(device_name)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    nw = 2 * max(n_gpus, 1) if n_gpus > 0 else 0

    # Recorte pela ROI: mesmo mecanismo de train.py/crossval.py -- LIGADO por
    # padrao, combinado com o letterbox de `build_transforms`. Aplicado
    # independentemente em CADA vista (antes/depois), ver
    # `CervixPairedDataset.recorte`.
    if roi_dir is None:
        roi_dir = ROI_AUTO_DIR
    recorte = construir_recorte(recortar_roi, roi_dir)
    if recorte is not None:
        caminhos = pd.concat([
            manifesto["image_path"],
            manifesto["before_image_path"].dropna(),
        ]).drop_duplicates()
        roi_com_mascara, roi_total = recorte_cobertura(caminhos, roi_dir)
        print(f"  Recorte pela ROI LIGADO: mascaras de {roi_dir} "
              f"({roi_com_mascara} de {roi_total} imagens têm máscara; "
              f"{roi_total - roi_com_mascara} usarão o quadro cheio)")

    loaders = {
        split: _loader_pareado(manifesto, image_root, image_size, batch_size, split,
                               color_jitter, nw, shuffle=(split == "train"),
                               recorte=recorte)
        for split in ("train", "val", "test") if (manifesto["split"] == split).any()
    }
    if "train" not in loaders or "val" not in loaders:
        raise ValueError("Manifesto deve conter splits train e val.")

    model = build_two_view_model(architecture, pretrained=pretrained, dropout=dropout).to(device)

    # Loader do TREINO em modo eval (sem augmentation, sem shuffle) -- só
    # para acompanhar trAUC/trF1 por época, igual a train.py/crossval.py.
    treino_eval_tfm = build_transforms(image_size, color_jitter=False)["eval"]
    treino_eval_ds = CervixPairedDataset(
        manifesto[manifesto["split"] == "train"].copy(), image_root=image_root,
        transform=treino_eval_tfm, recorte=recorte)
    treino_eval_loader = DataLoader(
        treino_eval_ds, batch_size=batch_size, shuffle=False,
        num_workers=nw, pin_memory=torch.cuda.is_available())

    casos_treino = manifesto[manifesto["split"] == "train"].drop_duplicates("patient_id")
    positivos = int((casos_treino["target"] == 1).sum())
    negativos = int((casos_treino["target"] == 0).sum())
    peso_pos = (negativos / max(positivos, 1)) * pos_weight_multiplier
    pw = torch.tensor([peso_pos], device=device)
    if loss_type == "focal":
        criterio = FocalLoss(gamma=2.0, pos_weight=pw)
    elif loss_type == "tversky":
        # SEM pos_weight -- o alpha/beta da Tversky ja e o balanceamento;
        # ver docstring de TverskyLoss em cervix/models/losses.py.
        criterio = TverskyLoss(beta=tversky_beta)
    elif loss_type == "focal_tversky":
        criterio = FocalTverskyLoss(beta=tversky_beta, gamma=focal_tversky_gamma)
    else:
        criterio = LabelSmoothingBCE(smoothing=0.05, pos_weight=pw)

    otimizador = AdamW([
        {"params": model.backbone.parameters(), "lr": learning_rate * 0.1},
        {"params": model.head.parameters(), "lr": learning_rate},
    ], weight_decay=weight_decay)
    agendador = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        otimizador, T_0=10, T_mult=2, eta_min=1e-6)

    melhor_escore, melhor_epoca, sem_melhora = -np.inf, None, 0
    melhor_limiar = fixed_threshold if fixed_threshold is not None else 0.5
    melhor_estado = copy.deepcopy(model.state_dict())
    historico: list[dict[str, Any]] = []
    inicio = time.time()

    for epoca in range(epochs):
        set_backbone_trainable(model, epoca >= freeze_backbone_epochs)
        perda = _train_epoch_paired(model, loaders["train"], criterio, otimizador,
                                    device, epoca, epochs)

        pred = predict_loader_paired(model, loaders["val"], device)
        _, alvo, prob = aggregate_case_predictions(
            pred["patient_ids"], pred["targets"], pred["probabilities"])
        limiar = (fixed_threshold if fixed_threshold is not None
                 else optimize_threshold(alvo, prob)[0])
        m = binary_metrics(alvo, prob, limiar)

        pred_tr = predict_loader_paired(model, treino_eval_loader, device)
        _, tr_alvo, tr_prob = aggregate_case_predictions(
            pred_tr["patient_ids"], pred_tr["targets"], pred_tr["probabilities"])
        tr_m = binary_metrics(tr_alvo, tr_prob, limiar)

        agendador.step(epoca + 1)
        lr_atual = otimizador.param_groups[-1]["lr"]

        eh_novo_melhor = m["roc_auc"] > melhor_escore
        # AUC/F1 de teste só são calculados AQUI, e só impressos na linha
        # de "NEW BEST!" -- nunca a cada época. Mesmo meio-termo aceito em
        # train.py: "test" aqui é um split de fato separado (não a dobra
        # held-out de crossval.py), então a mesma lógica se aplica -- ver
        # histórico da conversa.
        teste_str = ""
        if eh_novo_melhor and "test" in loaders:
            pred_teste = predict_loader_paired(model, loaders["test"], device)
            _, teste_alvo, teste_prob = aggregate_case_predictions(
                pred_teste["patient_ids"], pred_teste["targets"], pred_teste["probabilities"])
            teste_m = binary_metrics(teste_alvo, teste_prob, limiar)
            teste_str = f" test AUC={teste_m['roc_auc']:.3f} F1={teste_m['f1']:.3f}"

        if eh_novo_melhor:
            melhor_escore, melhor_epoca = m["roc_auc"], epoca + 1
            melhor_limiar = float(limiar)
            melhor_estado = copy.deepcopy(model.state_dict())
            sem_melhora = 0
        else:
            sem_melhora += 1

        marca = " <- NEW BEST!" if eh_novo_melhor else ""
        # Uma linha só por época (ver mesma mudança em train.py/crossval.py),
        # com rótulos abreviados em vez de nomes por extenso.
        print(
            f"Ep{epoca + 1:02d}/{epochs} L={perda:.3f} "
            f"tr AUC={tr_m['roc_auc']:.3f} F1={tr_m['f1']:.3f} "
            f"val AUC={m['roc_auc']:.3f} F1={m['f1']:.3f} "
            f"Sens={m['sensitivity_recall']:.2f} Spec={m['specificity']:.2f} "
            f"lr={lr_atual:.1e} "
            f"best=ep{melhor_epoca:02d}({melhor_escore:.3f}){marca}{teste_str}"
        )

        historico.append({"epoch": epoca + 1, "train_loss": perda,
                          "train_case_metrics": tr_m,
                          "val_case_metrics": m, "threshold": float(limiar)})
        if sem_melhora >= patience:
            print(f"Parada antecipada na época {epoca + 1}")
            break

    model.load_state_dict(melhor_estado)

    resultados: dict[str, Any] = {}
    if "test" in loaders:
        pred = predict_loader_paired(model, loaders["test"], device)
        _, alvo, prob = aggregate_case_predictions(
            pred["patient_ids"], pred["targets"], pred["probabilities"])
        m = binary_metrics(alvo, prob, melhor_limiar)
        ic = bootstrap_confidence_intervals(alvo, prob, melhor_limiar,
                                            iterations=bootstrap_iterations, seed=seed)
        resultados["test"] = {"case_level": m, "case_level_confidence_intervals": ic}
        print(f"\nTeste — AUC={m['roc_auc']:.4f} F1={m['f1']:.4f} "
              f"Sens={m['sensitivity_recall']:.4f} Spec={m['specificity']:.4f}")

    checkpoint_path = output_dir / "multiview_model.pt"
    torch.save({
        "model_state_dict": model.state_dict(), "architecture": architecture,
        "multiview": True, "dropout": dropout, "image_size": image_size,
        "threshold": melhor_limiar, "temperature": 1.0,
    }, checkpoint_path)

    resumo = {
        "checkpoint": str(checkpoint_path), "architecture": architecture,
        "multiview": True, "elapsed_seconds": time.time() - inicio,
        "n_casos_com_par": n_casos_par, "cobertura_pares": float(cobertura),
        "best_epoch": melhor_epoca, "best_auc": float(melhor_escore),
        "best_threshold": float(melhor_limiar), "results": resultados,
        "history": historico,
    }
    write_json(output_dir / "multiview_summary.json", resumo)
    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"Resumo:     {output_dir / 'multiview_summary.json'}")
    return resumo
