"""Validacao cruzada por caso, com predicoes fora-da-dobra.

POR QUE ISTO EXISTE
-------------------
A divisao unica treino/val/teste avalia o modelo em 30 casos. Com 11 positivos,
a sensibilidade so pode assumir 12 valores e o IC95% dela mede 0,607 de largura
— nao da para afirmar nada. Aqui cada caso e avaliado exatamente uma vez, por
um modelo que nunca o viu, e as metricas saem sobre os 196 casos.

O DESENHO E ANINHADO, DE PROPOSITO
----------------------------------
Em cada dobra:

    dobra k (held-out)  ->  so predicao, tocada uma unica vez
    demais dobras       ->  treino (85%) + validacao interna (15%)

A validacao interna e quem para o treino e escolhe o limiar. Se a propria dobra
de teste fizesse isso, as predicoes fora-da-dobra herdariam o mesmo vies
otimista que hoje separa a validacao (AUC 0,89) do teste (AUC 0,79) — o erro
que esta rotina existe para nao repetir.

A divisao e SEMPRE por paciente: nenhuma imagem de um caso aparece em duas
particoes.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader

from ..config import (DEFAULT_DATA_DIR, DEFAULT_MANIFEST, DEFAULT_OUTPUT_DIR,
                      ROI_AUTO_DIR)
from ..data.dataset import CervixImageDataset, load_manifest
from ..data.loaders import create_dataloaders
from ..data.transforms import build_transforms
from ..evaluation.metrics import (
    aggregate_case_predictions, binary_metrics, bootstrap_confidence_intervals,
    optimize_threshold,
)
from ..evaluation.predict import predict_loader, predict_loader_simple
from ..models.build import build_model, set_backbone_trainable
from ..models.losses import FocalLoss, FocalTverskyLoss, LabelSmoothingBCE, TverskyLoss
from ..utils import ensure_dir, select_device, set_seed, write_json
from .calibration import _calibrate_temperature
from ..limiar import descrever, limiar_de_dobras
from ..memoria import plano_de_lote
from ..recorte import construir as construir_recorte
from .steps import train_epoch


def _grupos_de_parametros(modelo: torch.nn.Module, arquitetura: str):
    """Backbone e cabeca separados, para taxas de aprendizado diferentes."""
    if arquitetura == "resnet34":
        backbone = (list(modelo.conv1.parameters()) + list(modelo.layer1.parameters())
                    + list(modelo.layer2.parameters()) + list(modelo.layer3.parameters())
                    + list(modelo.layer4.parameters()))
        cabeca = list(modelo.fc.parameters())
    else:
        backbone, cabeca = list(modelo.features.parameters()), list(modelo.classifier.parameters())
    return backbone, cabeca


def _manifesto_da_dobra(
    manifesto: pd.DataFrame,
    casos_held_out: np.ndarray,
    casos_restantes: pd.DataFrame,
    fracao_val_interna: float,
    semente: int,
) -> pd.DataFrame:
    """Reescreve a coluna `split` para uma dobra.

    Devolve uma COPIA: o manifesto original e reutilizado a cada dobra e nao
    pode ser alterado no caminho.
    """
    try:
        ids_treino, ids_val = train_test_split(
            casos_restantes["patient_id"],
            test_size=fracao_val_interna,
            random_state=semente,
            stratify=casos_restantes["target"],
        )
    except ValueError:
        # Estratificar falha quando uma classe tem poucos casos na dobra;
        # sem estratificar ainda e melhor que abortar a validacao inteira.
        ids_treino, ids_val = train_test_split(
            casos_restantes["patient_id"], test_size=fracao_val_interna,
            random_state=semente)

    destino = {pid: "train" for pid in ids_treino}
    destino.update({pid: "val" for pid in ids_val})
    destino.update({pid: "test" for pid in casos_held_out})

    dobra = manifesto.copy()
    dobra["split"] = dobra["patient_id"].map(destino)
    return dobra.dropna(subset=["split"])


def _treinar_uma_dobra(
    dobra: pd.DataFrame, image_root, image_size: int, batch_size: int,
    arquitetura: str, pretrained: bool, epochs: int, freeze_backbone_epochs: int,
    patience: int, learning_rate: float, weight_decay: float, dropout: float,
    mixup_alpha: float,
    loss_type: str, pos_weight_multiplier: float, temperature_scaling: bool,
    fixed_threshold: float | None, color_jitter: bool, pretrained_backbone: str | None,
    device, num_workers: int, rotulo: str,
    recorte=None, acumulacao: int = 1, tversky_beta: float = 0.6,
    focal_tversky_gamma: float = 1.5, balancear_batch: bool = False,
    seed: int = 0,
) -> tuple[torch.nn.Module, float, float, int]:
    """Treina numa dobra. Devolve modelo, limiar, temperatura e melhor epoca."""
    loaders = create_dataloaders(dobra, image_root, image_size, batch_size,
                                 num_workers=num_workers,
                                 color_jitter=color_jitter, recorte=recorte,
                                 balancear_batch=balancear_batch, seed=seed)
    modelo = build_model(arquitetura, pretrained=pretrained, dropout=dropout)
    if pretrained_backbone is not None:
        from .selfsup import load_pretrained_backbone
        load_pretrained_backbone(modelo, pretrained_backbone, arquitetura)
    modelo = modelo.to(device)

    casos_treino = dobra[dobra["split"] == "train"].drop_duplicates("patient_id")
    positivos = int((casos_treino["target"] == 1).sum())
    negativos = int((casos_treino["target"] == 0).sum())
    # Com balancear_batch, a razao neg/pos natural nao existe dentro do
    # lote -- ver comentario equivalente em train.py.
    base_peso_pos = 1.0 if balancear_batch else (negativos / max(positivos, 1))
    peso_pos = base_peso_pos * pos_weight_multiplier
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

    backbone, cabeca = _grupos_de_parametros(modelo, arquitetura)
    otimizador = AdamW([{"params": backbone, "lr": learning_rate * 0.1},
                        {"params": cabeca, "lr": learning_rate}],
                       weight_decay=weight_decay)
    agendador = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        otimizador, T_0=10, T_mult=2, eta_min=1e-6)

    # Loader do TREINO em modo eval (sem augmentation, sem shuffle) -- só
    # para acompanhar trAUC/trF1 por época, igual ao train.py. Não é o
    # held-out: continua intocado até o fim da dobra, como o desenho
    # aninhado deste módulo exige.
    treino_eval_ds = CervixImageDataset(
        dobra[dobra["split"] == "train"].copy(), image_root=image_root,
        transform=build_transforms(image_size, color_jitter=color_jitter)["eval"],
        recorte=recorte,
    )
    treino_eval_loader = DataLoader(
        treino_eval_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
    )

    melhor_escore = -np.inf
    melhor_estado = copy.deepcopy(modelo.state_dict())
    melhor_limiar = fixed_threshold if fixed_threshold is not None else 0.5
    melhor_epoca = 0
    sem_melhora = 0

    for epoca in range(epochs):
        set_backbone_trainable(modelo, arquitetura, epoca >= freeze_backbone_epochs)
        perda = train_epoch(modelo, loaders["train"], criterio, otimizador, device,
                            epoca, epochs, mixup_alpha=mixup_alpha,
                            acumulacao=acumulacao)

        # Validacao INTERNA — nunca a dobra held-out.
        pred = predict_loader(modelo, loaders["val"], device)
        _, alvo, prob = aggregate_case_predictions(
            pred["patient_ids"], pred["targets"], pred["probabilities"])
        if fixed_threshold is not None:
            limiar = fixed_threshold
        else:
            limiar, _ = optimize_threshold(alvo, prob)
        m = binary_metrics(alvo, prob, limiar)

        # Métricas do treino (eval mode, sem augmentation) -- só para
        # acompanhar no log, igual ao train.py. Não entra no `escore`.
        pred_tr = predict_loader_simple(modelo, treino_eval_loader, device)
        _, tr_alvo, tr_prob = aggregate_case_predictions(
            pred_tr["patient_ids"], pred_tr["targets"], pred_tr["probabilities"])
        tr_m = binary_metrics(tr_alvo, tr_prob, limiar)

        agendador.step(epoca + 1)
        lr_atual = otimizador.param_groups[-1]["lr"]

        # Critério desta dobra é só AUC (mecanismo separado do
        # `selection_score` de train.py -- ver histórico da conversa: o
        # ajuste de 0,4·sens+0,3·spec+0,3·AUC foi pedido só para o treino
        # único, não para a validação cruzada). NENHUMA métrica de teste
        # aparece aqui, nem na "NEW BEST!": a dobra held-out desta função é
        # tocada UMA VEZ, depois que o loop termina -- diferente de
        # train.py, onde "teste" é um split de fato separado. Imprimir
        # aqui a cada "melhor" quebraria o desenho aninhado que este
        # módulo existe para garantir (ver docstring do arquivo).
        escore = m["roc_auc"]
        eh_novo_melhor = escore > melhor_escore
        if eh_novo_melhor:
            melhor_escore, melhor_epoca = escore, epoca + 1
            melhor_limiar = float(limiar)
            melhor_estado = copy.deepcopy(modelo.state_dict())
            sem_melhora = 0
        else:
            sem_melhora += 1

        marca = " <- NEW BEST!" if eh_novo_melhor else ""
        # Uma linha só por época (ver mesma mudança em train.py), com
        # rótulos abreviados em vez de nomes por extenso.
        print(
            f"  {rotulo} Ep{epoca + 1:02d}/{epochs} L={perda:.3f} "
            f"tr AUC={tr_m['roc_auc']:.3f} F1={tr_m['f1']:.3f} "
            f"val AUC={m['roc_auc']:.3f} F1={m['f1']:.3f} "
            f"Sens={m['sensitivity_recall']:.2f} Spec={m['specificity']:.2f} "
            f"lr={lr_atual:.1e} "
            f"best=ep{melhor_epoca:02d}({melhor_escore:.3f}){marca}"
        )

        if sem_melhora >= patience:
            print(f"  {rotulo} | parada antecipada na epoca {epoca + 1}")
            break

    modelo.load_state_dict(melhor_estado)
    temperatura = 1.0
    if temperature_scaling and "val" in loaders:
        temperatura = float(_calibrate_temperature(modelo, loaders["val"], device))
    return modelo, melhor_limiar, temperatura, melhor_epoca


def cross_validate(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    image_root: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    folds: int = 5,
    architecture: str = "efficientnet_b4",
    pretrained: bool = True,
    image_size: int = 384,
    batch_size: int = 8,
    epochs: int = 60,
    freeze_backbone_epochs: int = 5,
    patience: int = 20,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    dropout: float = 0.20,
    mixup_alpha: float = 0.4,
    loss_type: str = "focal",
    tversky_beta: float = 0.6,
    focal_tversky_gamma: float = 1.5,
    pos_weight_multiplier: float = 1.0,
    balancear_batch: bool = False,
    temperature_scaling: bool = True,
    fixed_threshold: float | None = None,
    criterio_limiar: str = "spec_sens",
    sens_minima: float = 0.90,
    recortar_roi: bool = True,
    roi_dir: str | Path | None = None,
    color_jitter: bool = True,
    pretrained_backbone: str | None = None,
    inner_val_fraction: float = 0.15,
    bootstrap_iterations: int = 2000,
    device_name: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Roda a validacao cruzada e devolve as metricas fora-da-dobra."""
    set_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    manifesto = load_manifest(manifest_path)
    output_dir = ensure_dir(output_dir)
    device = select_device(device_name)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    num_workers = 2 * max(n_gpus, 1) if n_gpus > 0 else 0

    casos = (manifesto.drop_duplicates("patient_id")[["patient_id", "target"]]
             .reset_index(drop=True))
    print(f"Validacao cruzada por caso: {folds} dobras | "
          f"{len(casos)} casos | {len(manifesto)} imagens")
    print(f"  positivos: {int(casos['target'].sum())} | "
          f"negativos: {int((casos['target'] == 0).sum())}")
    print(f"  desenho aninhado: held-out so para predicao; "
          f"limiar e parada vem de {inner_val_fraction:.0%} de validacao interna\n")

    # Mesma protecao de memoria do treino unico: B4 a 384px nao cabe em 6 GB
    # com lote 8, e o lote efetivo e preservado por acumulacao.
    micro, acumulacao = plano_de_lote(
        lambda: build_model(architecture, pretrained=False, dropout=dropout),
        image_size, batch_size, device)

    if roi_dir is None:
        roi_dir = ROI_AUTO_DIR
    recorte = construir_recorte(recortar_roi, roi_dir)
    if recorte is not None:
        print(f"  Recorte pela ROI LIGADO: mascaras de {roi_dir}")

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    linhas_oof: list[dict[str, Any]] = []
    por_dobra: list[dict[str, Any]] = []
    inicio = time.time()

    for k, (idx_treino, idx_held) in enumerate(
            skf.split(casos["patient_id"], casos["target"]), start=1):
        rotulo = f"dobra {k}/{folds}"
        held_out = casos.loc[idx_held, "patient_id"].to_numpy()
        restantes = casos.loc[idx_treino]

        dobra = _manifesto_da_dobra(manifesto, held_out, restantes,
                                    inner_val_fraction, seed + k)
        n_held = len(held_out)
        n_pos = int(casos.loc[idx_held, "target"].sum())
        print(f"[{rotulo}] held-out: {n_held} casos ({n_pos} positivos) | "
              f"treino+val: {len(restantes)} casos")

        modelo, limiar, temperatura, melhor_epoca = _treinar_uma_dobra(
            dobra, image_root, image_size, micro, architecture, pretrained,
            epochs, freeze_backbone_epochs, patience, learning_rate, weight_decay,
            dropout, mixup_alpha, loss_type, pos_weight_multiplier, temperature_scaling,
            fixed_threshold, color_jitter, pretrained_backbone, device,
            num_workers, rotulo, recorte, acumulacao, tversky_beta,
            focal_tversky_gamma, balancear_batch, seed + k)

        # Checkpoint da dobra, no MESMO formato de `load_checkpoint_model` —
        # e o que deixa `evaluate`/`predict` e o ensemble reaproveitarem o
        # carregador de sempre, sem um formato especial so para isto.
        pasta_ensemble = ensure_dir(output_dir / "ensemble")
        caminho_ckpt = pasta_ensemble / f"fold_{k}.pt"
        torch.save({
            "model_state_dict": modelo.state_dict(),
            "architecture": architecture,
            "dropout": dropout,
            "image_size": image_size,
            "threshold": limiar,
            "temperature": temperatura,
        }, caminho_ckpt)

        # Predicao na dobra held-out — a unica vez que ela e tocada.
        loaders = create_dataloaders(dobra, image_root, image_size, batch_size,
                                     num_workers=num_workers, recorte=recorte)
        pred = predict_loader(modelo, loaders["test"], device, temperature=temperatura)
        ids, alvos, probs = aggregate_case_predictions(
            pred["patient_ids"], pred["targets"], pred["probabilities"])

        m = binary_metrics(alvos, probs, limiar)
        por_dobra.append({"dobra": k, "n_casos": int(n_held), "n_positivos": n_pos,
                          "melhor_epoca": melhor_epoca, "limiar": float(limiar),
                          "temperatura": temperatura, **m})
        for pid, alvo, prob in zip(ids, alvos, probs):
            linhas_oof.append({"patient_id": pid, "target": int(alvo),
                               "probability": float(prob), "dobra": k,
                               "limiar_da_dobra": float(limiar)})

        print(f"[{rotulo}] held-out: AUC={m['roc_auc']:.4f} F1={m['f1']:.4f} "
              f"Sens={m['sensitivity_recall']:.4f} Spec={m['specificity']:.4f}\n")
        del modelo
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Metricas fora-da-dobra, sobre TODOS os casos
    # ------------------------------------------------------------------
    oof = pd.DataFrame(linhas_oof)
    caminho_oof = output_dir / "crossval_oof_predictions.csv"
    oof.to_csv(caminho_oof, index=False, encoding="utf-8")

    alvos = oof["target"].to_numpy()
    probs = oof["probability"].to_numpy()
    # Um unico limiar para o conjunto todo: cada dobra tem o seu, mas reportar
    # uma metrica global exige uma regra de decisao global.
    # O limiar sai da MEDIA dos limiares por dobra, nao de uma otimizacao
    # sobre as probabilidades agrupadas. Cada dobra tem um modelo com a sua
    # escala de probabilidade; agrupar as cinco escalas borra o corte. Medido
    # neste acervo: a media das dobras da 0,46 (sens 0,82 / spec 0,63 no
    # teste) e o agrupado da 0,43 (sens 0,91 / spec 0,42). Ver `cervix.limiar`.
    escolha_limiar = limiar_de_dobras(oof, criterio=criterio_limiar,
                                      sens_minima=sens_minima)
    limiar_global = (fixed_threshold if fixed_threshold is not None
                     else escolha_limiar["limiar"])
    metricas = binary_metrics(alvos, probs, limiar_global)
    ic = bootstrap_confidence_intervals(alvos, probs, limiar_global,
                                        iterations=bootstrap_iterations, seed=seed)

    por_dobra_df = pd.DataFrame(por_dobra)
    dispersao = {
        f"{c}_entre_dobras": {"media": float(por_dobra_df[c].mean()),
                              "desvio": float(por_dobra_df[c].std(ddof=1)),
                              "min": float(por_dobra_df[c].min()),
                              "max": float(por_dobra_df[c].max())}
        for c in ("roc_auc", "f1", "sensitivity_recall", "specificity")
        if c in por_dobra_df
    }

    resumo = {
        "folds": folds,
        "ensemble_dir": str(output_dir / "ensemble"),
        "n_casos": int(len(oof)),
        "recortar_roi": bool(recortar_roi),
        "batch_size": batch_size, "micro_lote": micro, "acumulacao": acumulacao,
        "n_imagens": int(len(manifesto)),
        "n_positivos": int(alvos.sum()),
        "desenho": "aninhado — held-out so para predicao; limiar/parada na validacao interna",
        "limiar_global": limiar_global,
        "escolha_do_limiar": escolha_limiar,
        "elapsed_seconds": time.time() - inicio,
        "out_of_fold": metricas,
        "out_of_fold_confidence_intervals": ic,
        "por_dobra": por_dobra,
        "dispersao_entre_dobras": dispersao,
    }
    write_json(output_dir / "crossval_summary.json", resumo)

    print("=" * 74)
    print(f"FORA-DA-DOBRA — {len(oof)} casos, {int(alvos.sum())} positivos")
    print("=" * 74)
    for chave in ("roc_auc", "average_precision", "f1", "sensitivity_recall",
                  "specificity", "balanced_accuracy", "brier_score"):
        if chave not in metricas:
            continue
        faixa = ic.get(chave, {})
        lo, hi = faixa.get("lower_95"), faixa.get("upper_95")
        if lo is None:
            print(f"  {chave:22} {metricas[chave]:.4f}")
        else:
            print(f"  {chave:22} {metricas[chave]:.4f}   IC95% [{lo:.3f}, {hi:.3f}]"
                  f"   largura {hi - lo:.3f}")
    print(f"\n  limiar global: {limiar_global:.2f}")
    print(descrever(escolha_limiar))
    print("\n  dispersao entre dobras (o piso de ruido do experimento):")
    for nome, d in dispersao.items():
        print(f"    {nome:32} {d['media']:.4f} +/- {d['desvio']:.4f}"
              f"  [{d['min']:.3f}, {d['max']:.3f}]")
    print(f"\n  predicoes fora-da-dobra: {caminho_oof}")
    print(f"  resumo:                  {output_dir / 'crossval_summary.json'}")
    return resumo
