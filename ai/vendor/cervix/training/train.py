"""Laco de treinamento completo."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from ..config import (DEFAULT_DATA_DIR, DEFAULT_MANIFEST, DEFAULT_OUTPUT_DIR,
                      ROI_AUTO_DIR)
from ..data.dataset import CervixImageDataset, load_manifest
from ..data.loaders import create_dataloaders
from ..data.transforms import build_transforms
from ..memoria import plano_de_lote
from ..recorte import cobertura as recorte_cobertura
from ..recorte import construir as construir_recorte
from ..evaluation.metrics import (
    aggregate_case_predictions, binary_metrics, optimize_threshold,
)
from ..legacy_gradcam import generate_gradcam_dataset, generate_gradcam_exemplars
from ..evaluation.plots import generate_plots
from ..evaluation.predict import evaluate_splits, predict_loader, predict_loader_simple
from ..models.build import build_model, set_backbone_trainable
from ..models.losses import FocalLoss, FocalTverskyLoss, LabelSmoothingBCE, TverskyLoss
from ..terminal.report import print_terminal_metrics, print_training_terminal
from ..utils import ensure_dir, select_device, set_seed, write_json
from ..xai_bridge import cervix_xai
from .calibration import _calibrate_temperature
from .steps import train_epoch

def train_model(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    image_root: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    architecture: str = "efficientnet_b4",
    pretrained: bool = True,
    image_size: int = 384,
    batch_size: int = 8,
    epochs: int = 30,
    freeze_backbone_epochs: int = 5,
    patience: int = 20,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    # 0,20 por decisao do projeto (era 0,40). Nao ha medicao propria que
    # compare os dois valores -- o anterior tambem nao tinha. Para sustentar a
    # escolha na dissertacao, varra o dropout num crossval, como se fez com o
    # limiar; a diferenca esperada e da ordem do ruido entre dobras.
    dropout: float = 0.20,
    mixup_alpha: float = 0.4,
    loss_type: str = "focal",
    tversky_beta: float = 0.6,
    focal_tversky_gamma: float = 1.5,
    pos_weight_multiplier: float = 1.0,
    balancear_batch: bool = False,
    temperature_scaling: bool = True,
    fixed_threshold: float | None = None,
    color_jitter: bool = True,
    recortar_roi: bool = True,
    roi_dir: str | Path | None = None,
    pretrained_backbone: str | None = None,
    bootstrap_iterations: int = 500,
    device_name: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.enabled = True
    manifest = load_manifest(manifest_path)
    output_dir = ensure_dir(output_dir)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    nw = 2 * max(n_gpus, 1) if n_gpus > 0 else 0
    device = select_device(device_name)

    # Quanto do lote pedido cabe de fato nesta GPU. B4 a 384px nao cabe em
    # 6 GB com lote 16 nem com 8 — so com 4 — e antes disto a falha aparecia
    # como um traceback de `conv2d` depois de minutos de treino. O lote
    # efetivo e preservado por acumulacao, entao o padrao vale para qualquer
    # placa: quem tiver memoria sobrando roda sem acumulacao nenhuma.
    #
    # Roda ANTES de construir o modelo do treino, de proposito: o teste
    # instancia um modelo proprio, e se o do treino ja estivesse na GPU os
    # dois disputariam a mesma memoria — o teste reprovava ate o lote 1.
    micro, acumulacao = plano_de_lote(
        lambda: build_model(architecture, pretrained=False, dropout=dropout),
        image_size, batch_size, device)

    # Recorte pela ROI: medido, vale +0,020 de AUC na sonda linear, mais que
    # trocar de arquitetura ou de resolucao. LIGADO por padrao (combinado com
    # o letterbox de `build_transforms`) — muda o referencial de coordenadas
    # do Grad-CAM, ver `cervix.recorte` para o custo e como desligar.
    if roi_dir is None:
        roi_dir = ROI_AUTO_DIR
    recorte = construir_recorte(recortar_roi, roi_dir)
    roi_com_mascara = roi_total = 0
    if recorte is not None:
        # Cobertura calculada AQUI, antes do treino comecar — nao apos, e nao
        # pelo cache de `RecorteROI`: com `num_workers>0` cada worker do
        # DataLoader tem sua propria copia (Windows usa `spawn`), e o que os
        # workers preenchem nunca volta ao processo principal. Misturar
        # imagens com e sem mascara e seguro por padrao (`RecorteROI` cai no
        # quadro cheio quando falta uma); isto so torna visivel quanto disso
        # aconteceu.
        roi_com_mascara, roi_total = recorte_cobertura(
            manifest["image_path"].drop_duplicates(), roi_dir)
        print(f"  Recorte pela ROI LIGADO: mascaras de {roi_dir} "
              f"({roi_com_mascara} de {roi_total} imagens têm máscara; "
              f"{roi_total - roi_com_mascara} usarão o quadro cheio)")

    loaders = create_dataloaders(manifest, image_root, image_size, micro,
                                 num_workers=nw, color_jitter=color_jitter,
                                 recorte=recorte, balancear_batch=balancear_batch,
                                 seed=seed)
    if balancear_batch:
        print("  Balanceamento de lote LIGADO: cada micro-lote de treino "
              "sai com metade positivos, metade negativos (reposição na "
              "classe minoritária).")
    if "train" not in loaders or "val" not in loaders:
        raise ValueError("Manifesto deve conter splits train e val.")
    print(f"Dispositivo: {device} | Arquitetura: {architecture} | pretrained={pretrained}")
    if torch.cuda.is_available():
        for i in range(n_gpus):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    if n_gpus > 1:
        print(f"  Aviso: nn.DataParallel incompatível com PyTorch/Python 3.14 nesta versão — treinando em GPU 0.")

    base_model = build_model(architecture, pretrained=pretrained, dropout=dropout)
    if pretrained_backbone is not None:
        from .selfsup import load_pretrained_backbone
        load_pretrained_backbone(base_model, pretrained_backbone, architecture)
    base_model = base_model.to(device)
    model = base_model

    # Peso de classe positiva para imbalance
    train_cases = manifest[manifest["split"] == "train"].drop_duplicates("patient_id")
    positives = int((train_cases["target"] == 1).sum())
    negatives = int((train_cases["target"] == 0).sum())
    # `pos_weight` e o limiar são O MESMO BOTÃO: ambos deslocam o ponto de
    # operação. Multiplicar por 1,5 além da razão neg/pos, e DEPOIS otimizar o
    # limiar, é ajustar a mesma coisa duas vezes — e o 1,5 não saiu de medição
    # nenhuma. O efeito medido no acervo foi comprimir as probabilidades: no
    # teste elas ocupavam só [0,37 – 0,84], com mediana 0,44 nas negativas
    # contra 0,61 nas positivas — 0,18 de separação. Com tudo amontoado perto
    # de 0,5, um erro pequeno de limiar atravessa muitos casos de uma vez: um
    # desvio de 0,08 custou 27 pontos de sensibilidade.
    #
    # Com o multiplicador em 1,0 o peso vira só a correção de desbalanceamento,
    # o limiar fica sendo o único botão de ponto de operação e o temperature
    # scaling cuida da calibração. Cada mecanismo com um trabalho só.
    #
    # COM `balancear_batch` LIGADO, a razão neg/pos NATURAL deixa de existir
    # dentro do lote (todo lote sai 50/50) -- usar aquela razão aqui em cima
    # disso corrigiria o MESMO desbalanceamento uma segunda vez (o "mesmo
    # botão duas vezes" de sempre, agora entre o sampler e a perda). Por
    # isso a base vira 1,0; `pos_weight_multiplier` continua disponível para
    # quem quiser um ajuste explícito ADICIONAL, por sua conta e risco.
    base_pos_weight = 1.0 if balancear_batch else (negatives / max(positives, 1))
    positive_weight = base_pos_weight * pos_weight_multiplier
    if loss_type == "tversky":
        loss_desc = f"tversky(beta={tversky_beta:.3f})"
    elif loss_type == "focal_tversky":
        loss_desc = f"focal_tversky(beta={tversky_beta:.3f}, gamma={focal_tversky_gamma:.3f})"
    else:
        loss_desc = loss_type
    print(
        f"  Positivos (treino): {positives} | Negativos: {negatives} | "
        f"peso pos: {positive_weight:.2f} (mult={pos_weight_multiplier}x) | loss: {loss_desc}"
    )

    pw_tensor = torch.tensor([positive_weight], device=device)
    if loss_type == "focal":
        criterion = FocalLoss(gamma=2.0, pos_weight=pw_tensor)
    elif loss_type in ("tversky", "focal_tversky"):
        # SEM pos_weight, de proposito: o alpha/beta da Tversky JA e o
        # mecanismo de balanceamento desta perda. Passar pos_weight tambem
        # ajustaria o mesmo desequilibrio duas vezes -- ver docstring de
        # TverskyLoss.
        if loss_type == "tversky":
            criterion = TverskyLoss(beta=tversky_beta)
        else:
            criterion = FocalTverskyLoss(beta=tversky_beta, gamma=focal_tversky_gamma)
    else:
        criterion = LabelSmoothingBCE(smoothing=0.05, pos_weight=pw_tensor)

    # Differential learning rates: backbone 10× menor que cabeça
    if architecture == "resnet34":
        backbone_params = (list(base_model.conv1.parameters()) + list(base_model.layer1.parameters())
                           + list(base_model.layer2.parameters()) + list(base_model.layer3.parameters())
                           + list(base_model.layer4.parameters()))
        head_params = list(base_model.fc.parameters())
    else:  # efficientnet_b3 / efficientnet_b4 / convnext_tiny
        backbone_params = list(base_model.features.parameters())
        head_params = list(base_model.classifier.parameters())

    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": learning_rate * 0.1},
            {"params": head_params,     "lr": learning_rate},
        ],
        weight_decay=weight_decay,
    )

    # CosineAnnealingWarmRestarts: T_0=10, T_mult=2 → reinicia em 10, 30, ...
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6,
    )

    # Loader de treino com transforms de avaliação (sem augmentação) para métricas por época
    train_eval_ds = CervixImageDataset(
        manifest[manifest["split"] == "train"].copy(),
        image_root=image_root,
        transform=build_transforms(image_size, color_jitter=color_jitter)["eval"],
        recorte=recorte,
    )
    train_eval_loader = DataLoader(
        # `micro`, nao `batch_size`: este loader roda em eval, que gasta menos
        # que o treino, mas usar o lote pedido aqui reintroduziria o estouro
        # numa GPU onde ele so nao acontece por causa da acumulacao.
        train_eval_ds, batch_size=micro, shuffle=False,
        num_workers=nw, pin_memory=torch.cuda.is_available(),
    )

    best_score = -np.inf
    best_model_auc = float("nan")
    best_threshold = fixed_threshold if fixed_threshold is not None else 0.5
    best_state = copy.deepcopy(base_model.state_dict())
    epochs_without_improvement = 0
    best_epoch: int | None = None
    history: list[dict[str, Any]] = []
    started = time.time()

    for epoch in range(epochs):
        set_backbone_trainable(base_model, architecture, epoch >= freeze_backbone_epochs)

        train_loss = train_epoch(
            model, loaders["train"], criterion, optimizer, device,
            epoch, epochs, mixup_alpha=mixup_alpha, acumulacao=acumulacao,
        )

        pred = predict_loader(model, loaders["val"], device)
        _, c_tgt, c_prob = aggregate_case_predictions(
            pred["patient_ids"], pred["targets"], pred["probabilities"])
        if fixed_threshold is not None:
            opt_threshold, threshold_score = fixed_threshold, 0.0
        else:
            opt_threshold, threshold_score = optimize_threshold(c_tgt, c_prob)
        val_m = binary_metrics(c_tgt, c_prob, opt_threshold)

        # Métricas do conjunto de treino (eval mode, sem TTA, sem augmentação)
        pred_tr = predict_loader_simple(model, train_eval_loader, device)
        _, tr_c_tgt, tr_c_prob = aggregate_case_predictions(
            pred_tr["patient_ids"], pred_tr["targets"], pred_tr["probabilities"])
        train_m = binary_metrics(tr_c_tgt, tr_c_prob, opt_threshold)

        scheduler.step(epoch + 1)
        current_lr = optimizer.param_groups[-1]["lr"]

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_case_metrics": train_m,
            "threshold": float(opt_threshold),
            "threshold_score": float(threshold_score),
            "val_case_metrics": val_m,
        })

        # Seleção de época por 0,4·sensibilidade + 0,3·especificidade +
        # 0,3·AUC — decisão do projeto, não medição.
        #
        # Sensibilidade e especificidade SÃO medidas NO LIMIAR que acabou
        # de ser otimizado nesta mesma validação de 29 casos — a validação
        # ajusta o limiar, mede as duas naquele limiar, e escolhe a época
        # por isso. Foi esse acoplamento que produziu o efeito medido antes:
        # validação dizia sensibilidade 1,00 e F1 0,85, o teste entregava
        # 0,55 e 0,55. Escolher um critério dependente de limiar é priorizar
        # otimizar diretamente a métrica que importa clinicamente, aceitando
        # esse risco — o selo de qualidade real continua sendo o desempenho
        # no TESTE, nunca o de validação.
        #
        # POR QUE ESPECIFICIDADE NO LUGAR DE F1: a fórmula anterior
        # (0,5·sensibilidade + 0,3·F1 + 0,2·AUC) pesava sensibilidade DUAS
        # vezes sem perceber — F1 já embute sensibilidade na própria conta
        # (F1=2PR/(P+R)), então o peso EFETIVO em sensibilidade era bem
        # maior que 0,5, e especificidade só entrava de forma indireta e
        # fraca. MEDIDO num treino com Tversky: a época 15 (Sens=1,00,
        # Spec=0,056, score=0,7753) venceu a época 22 (Sens=0,91, Spec=0,50,
        # F1=0,667, score=0,7616) — claramente a época 22 generaliza melhor,
        # mas a fórmula anterior não conseguia enxergar isso. Especificidade
        # explícita dá um contrapeso direto, sem passar por um proxy.
        #
        # POR QUE AUC AINDA ENTRA: sensibilidade tem teto em 1,00 e pode
        # saturar cedo (medido: teto batido já na época 6 num treino), o que
        # achata o escore e dispara early stopping prematuro se os outros
        # termos também dependerem só do limiar. AUC depende da ORDENAÇÃO de
        # todos os casos, não de onde se corta, então mantém o escore capaz
        # de distinguir checkpoints mesmo depois da sensibilidade saturar.
        selection_score = (
            0.4 * val_m["sensitivity_recall"]
            + 0.3 * val_m["specificity"]
            + 0.3 * val_m["roc_auc"]
        )

        eh_novo_melhor = selection_score > best_score
        # AUC/F1 de teste só são calculados AQUI, e só impressos na linha de
        # "NEW BEST!" -- nunca a cada época. Ver histórico da conversa: o
        # projeto trata o conjunto de teste como algo a tocar UMA VEZ, no
        # final, com o modelo já escolhido; mostrá-lo em toda época tentaria
        # (mesmo sem querer) usar o número de teste para julgar a corrida
        # enquanto ela roda -- a forma de overfitting ao teste que este
        # projeto já identificou como o erro mais caro de cometer aqui. Isto
        # é um meio-termo explicitamente aceito: ainda toca o teste mais de
        # uma vez por corrida (uma vez por "nova melhor", não uma vez só),
        # e o número serve só para acompanhamento -- a seleção de época e o
        # early stopping acima usam exclusivamente `val_m`, nunca isto.
        teste_str = ""
        if eh_novo_melhor:
            pred_teste = predict_loader(model, loaders["test"], device)
            _, teste_tgt, teste_prob = aggregate_case_predictions(
                pred_teste["patient_ids"], pred_teste["targets"], pred_teste["probabilities"])
            teste_m = binary_metrics(teste_tgt, teste_prob, opt_threshold)
            teste_str = f" test AUC={teste_m['roc_auc']:.3f} F1={teste_m['f1']:.3f}"

            best_score = selection_score
            best_model_auc = val_m["roc_auc"]
            best_threshold = opt_threshold
            best_state = copy.deepcopy(base_model.state_dict())
            epochs_without_improvement = 0
            best_epoch = epoch + 1
        else:
            epochs_without_improvement += 1   # FIX: era += 0 (early stopping nunca disparava)

        # A melhor época ATÉ ENTÃO sai em toda linha, não só no resumo final
        # — sem isto, só se sabia qual foi a melhor depois do treino inteiro
        # (ou de interrompê-lo). O score é o mesmo que decide o checkpoint
        # (0,4·sensibilidade + 0,3·especificidade + 0,3·AUC), não uma
        # métrica solta, para a marca e a decisão de fato coincidirem sempre.
        #
        # Marcador em ASCII puro, de propósito: isto imprime em TODA época, e
        # um caractere fora de ASCII (ex.: ★) quebra com UnicodeEncodeError
        # em qualquer console preso ao codepage cp1252 — o padrão do Windows
        # quando a saída é redirecionada/capturada (`> log.txt`, pipes, CI).
        # Medido: derrubou o treino na primeira melhoria ao testar aqui.
        marca = " <- NEW BEST!" if eh_novo_melhor else ""
        # Uma linha só por época, com rótulos abreviados (AUC/F1/Sens/Spec)
        # em vez de nomes por extenso -- a versão com nomes longos passava de
        # 150 caracteres e ficava cortada em telas/painéis estreitos.
        print(
            f"Ep{epoch + 1:02d}/{epochs} L={train_loss:.3f} "
            f"tr AUC={train_m['roc_auc']:.3f} F1={train_m['f1']:.3f} "
            f"val AUC={val_m['roc_auc']:.3f} F1={val_m['f1']:.3f} "
            f"Sens={val_m['sensitivity_recall']:.2f} Spec={val_m['specificity']:.2f} "
            f"lr={current_lr:.1e} "
            f"best=ep{best_epoch:02d}({best_score:.3f}){marca}{teste_str}"
        )

        if not eh_novo_melhor and epochs_without_improvement >= patience:
            print(f"Early stopping na época {epoch + 1}.")
            break

    base_model.load_state_dict(best_state)

    # Temperature scaling: calibração pós-treino no conjunto de validação
    temperature = 1.0
    if temperature_scaling:
        try:
            temperature = _calibrate_temperature(base_model, loaders["val"], device)
        except Exception as e:
            print(f"  Aviso: temperature scaling falhou ({e}), usando T=1.0")

    checkpoint = {
        "model_state_dict": base_model.state_dict(),
        "architecture": architecture,
        "dropout": dropout,
        "image_size": image_size,
        "recortar_roi": bool(recortar_roi),
        "roi_dir": str(roi_dir) if recortar_roi else None,
        "roi_com_mascara": roi_com_mascara if recortar_roi else None,
        "roi_total": roi_total if recortar_roi else None,
        "batch_size": batch_size,
        "micro_lote": micro, "acumulacao": acumulacao,
        "threshold": best_threshold,
        # PROVISORIO, e o campo abaixo existe para dizer isso em voz alta.
        #
        # Este limiar foi estimado na validacao — 29 casos, 11 positivos. Nesse
        # tamanho ele e instavel: medido no acervo, ele sai 0,54 enquanto o
        # otimo no teste e 0,46, e esses 0,08 custaram 27 pontos de
        # sensibilidade. O limiar defensavel vem das 196 dobras:
        #
        #     python cervix_train.py crossval          (gera as predicoes)
        #     python cervix_train.py limiar --gravar-em <este .pt>
        #
        # O segundo comando sobrescreve `threshold` e troca este campo pela
        # procedencia real. Enquanto ele nao roda, quem ler o checkpoint sabe
        # que o corte ainda nao foi validado.
        "threshold_origem": {
            "metodo": "validacao_unica",
            "n_casos": int(len(c_tgt)),
            "provisorio": True,
            "nota": "estimado em split unico; use `limiar` sobre as dobras",
        },
        "temperature": temperature,
        "labels": ["negative_or_low_grade", "high_grade_or_cancer"],
        "target_definition": "IARC expert provisional impression: high-grade lesion or cancer",
    }
    checkpoint_path = output_dir / "best_model.pt"
    torch.save(checkpoint, checkpoint_path)
    write_json(output_dir / "training_history.json", history)

    results = evaluate_splits(
        model, loaders, device, best_threshold,
        output_dir, manifest, bootstrap_iterations, seed,
        temperature=temperature,
    )

    pred_test = predict_loader(model, loaders["test"], device, temperature=temperature)
    test_ids, test_targets, test_probs = aggregate_case_predictions(
        pred_test["patient_ids"], pred_test["targets"], pred_test["probabilities"])

    val_targets_plot: np.ndarray | None = None
    val_probs_plot: np.ndarray | None = None
    if "val" in loaders:
        pred_val = predict_loader(model, loaders["val"], device, temperature=temperature)
        _, val_targets_plot, val_probs_plot = aggregate_case_predictions(
            pred_val["patient_ids"], pred_val["targets"], pred_val["probabilities"])

    generate_plots(history, test_targets, test_probs, output_dir, best_threshold, results,
                   val_targets=val_targets_plot, val_probs=val_probs_plot)

    # Explicabilidade: painel de exemplares (TP/TN/FP/FN)
    exemplar_dir = ensure_dir(output_dir / "gradcam")
    if cervix_xai is not None:
        # Score-CAM só aqui (1 forward por canal — inviável na base toda);
        # Eigen-CAM entra como CONTROLE agnóstico de classe, não como evidência.
        cervix_xai.explain_exemplars(
            model=base_model,
            manifest=manifest,
            image_root=Path(image_root),
            image_size=image_size,
            threshold=best_threshold,
            output_dir=exemplar_dir,
            device=device,
            architecture=architecture,
            case_ids=test_ids,
            case_targets=test_targets,
            case_probabilities=test_probs,
            build_transforms_fn=build_transforms,
            config=cervix_xai.XAIConfig(
                methods=("gradcam++", "scorecam", "eigencam"),
            ),
        )
    else:
        generate_gradcam_exemplars(
            model=base_model,
            manifest=manifest,
            image_root=Path(image_root),
            image_size=image_size,
            threshold=best_threshold,
            output_dir=exemplar_dir,
            device=device,
            architecture=architecture,
            case_ids=test_ids,
            case_targets=test_targets,
            case_probabilities=test_probs,
        )

    # GradCAM: todas as imagens do dataset
    generate_gradcam_dataset(
        model=base_model,
        manifest=manifest,
        image_root=image_root,
        image_size=image_size,
        threshold=best_threshold,
        output_dir=exemplar_dir,
        device=device,
        architecture=architecture,
    )

    summary = {
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "elapsed_seconds": time.time() - started,
        "architecture": architecture,
        "positive_class_weight": positive_weight,
        "best_epoch": best_epoch,
        "best_auc": float(best_model_auc),
        "best_threshold": float(best_threshold),
        "best_selection_score": float(best_score),
        "results": results,
    }
    write_json(output_dir / "training_summary.json", summary)
    print_training_terminal(history, best_epoch, test_targets, test_probs, best_threshold)
    print_terminal_metrics(results, output_dir, split="test",
                           case_targets=test_targets, case_probs=test_probs)
    return summary
