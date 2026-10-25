"""Núcleo compartilhado de treino multi-rótulo — um sigmoid por critério.

Extraído de `multilabel.py` quando o segundo alvo multi-rótulo (localização
por quadrante/hora do relógio, `localizacao.py`) apareceu: a lógica de
treino, seleção de checkpoint por critério e avaliação é idêntica entre os
dois — só mudam os critérios, as colunas de rótulo e o prefixo dos arquivos.
Não é um módulo público: `cervix/training/multilabel.py` e
`cervix/training/localizacao.py` são as interfaces, esta é a implementação.

SELEÇÃO DE CHECKPOINT POR CRITÉRIO
-----------------------------------
Escolher UMA época pela média das N AUCs esconde transferência negativa: no
primeiro treino multi-rótulo real, "Vessels" atingiu seu pico bem cedo e
degradou continuamente depois, enquanto os outros critérios melhoravam — a
época "melhor" pela média já carregava um Vessels pior que o pico dele
sozinho. O backbone compartilhado se especializa na direção que ajuda a
maioria, sacrificando o critério que menos "grita" no gradiente conjunto.

Por isso esta função salva DOIS conjuntos de pesos: o checkpoint "conjunto"
(época de melhor média, um arquivo só, prático para inferência) E um
checkpoint POR CRITÉRIO (a época em que aquele critério específico teve seu
próprio pico, mesmo que os outros não estivessem no auge nesse instante).
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data.dataset import CervixMultiLabelDataset, load_manifest
from ..data.transforms import build_transforms
from ..models.build import build_model, set_backbone_trainable
from ..models.losses import MaskedBCEWithLogits, PerdaGrupoSoftmaxMaisSigmoides
from ..utils import ensure_dir, select_device, set_seed, write_json


def _train_epoch(
    model: nn.Module, loader: DataLoader, criterion: nn.Module,
    optimizer: torch.optim.Optimizer, device: torch.device,
    epoch: int, epochs: int, rotulo: str,
) -> float:
    model.train()
    perda_total, n = 0.0, 0
    barra = tqdm(loader, desc=f"{rotulo} {epoch + 1}/{epochs}", leave=False)
    for imagens, alvos, mascaras, _ in barra:
        imagens, alvos, mascaras = imagens.to(device), alvos.to(device), mascaras.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(imagens)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"Logits inválidos na época {epoch + 1}")
        loss = criterion(logits, alvos, mascaras)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        bs = imagens.size(0)
        perda_total += float(loss.item()) * bs
        n += bs
        barra.set_postfix(loss=f"{loss.item():.4f}")
    return perda_total / max(n, 1)


@torch.no_grad()
def _predict(model: nn.Module, loader: DataLoader, device: torch.device,
             indices_softmax: list[int] | None = None) -> dict[str, np.ndarray]:
    """Probabilidades por critério.

    Sigmoid em todas as saídas, EXCETO no grupo softmax (se houver), onde as
    saídas concorrem entre si e precisam ser normalizadas em conjunto — ler
    uma hora do relógio com sigmoid depois de treiná-la com softmax daria um
    número que não corresponde ao que a perda otimizou.
    """
    model.eval()
    probs, alvos, mascaras = [], [], []
    for imagens, alvo, mascara, _ in loader:
        imagens = imagens.to(device)
        logits = model(imagens)
        p = torch.sigmoid(logits)
        if indices_softmax:
            p[:, indices_softmax] = torch.softmax(logits[:, indices_softmax], dim=1)
        probs.append(p.cpu().numpy())
        alvos.append(alvo.numpy())
        mascaras.append(mascara.numpy())
    return {
        "probs": np.concatenate(probs, axis=0),
        "targets": np.concatenate(alvos, axis=0),
        "mask": np.concatenate(mascaras, axis=0),
    }


def _diagnostico_colapso(probs: np.ndarray, indices: list[int]) -> dict[str, float]:
    """Mede se as saídas do grupo viraram um fator único (o colapso).

    As três medidas atacam o mesmo sintoma por ângulos diferentes, e foram
    escolhidas por terem exposto o colapso do primeiro treino de localização:

      correlacao_media_entre_saidas  +0,95 lá — as saídas subiam juntas;
      variancia_1o_componente        96,7% lá — uma direção só explicava tudo;
      horas_distintas_no_pico        5 de 12 lá, com 65% caindo na mesma hora.

    ATENÇÃO AO LER A CORRELAÇÃO E O PC1: correlação BAIXA não é o alvo. Os
    próprios rótulos têm correlação média +0,58 entre as horas (+0,70 entre
    horas adjacentes, caindo para +0,48 nas opostas) e PC1 de 62%, porque
    lesão de verdade ocupa ARCO CONTÍGUO, não uma hora isolada — horas
    vizinhas se ativam juntas por construção do fenômeno. Um modelo que
    aprende essa estrutura DEVE mostrar correlação positiva; o que denuncia
    colapso é ela passar muito do teto dos rótulos (o +0,95 medido) e vir
    acompanhada de pico concentrado numa saída só.

    Por isso `_referencia_rotulos` calcula esse teto do próprio conjunto de
    treino e ele é impresso ao lado do valor medido: sem os dois números, o
    diagnóstico se lê ao contrário.

    A medida que continua sendo inequívoca é `saidas_distintas_no_pico`:
    localizar por imagem exige que o pico varie entre imagens.
    """
    return _estrutura(probs[:, indices])


def _referencia_rotulos(manifesto, colunas_grupo: list[str]) -> dict[str, float]:
    """Teto legítimo das métricas de estrutura, medido nos RÓTULOS de treino.

    É o que um modelo perfeito reproduziria — ver a ressalva em
    `_diagnostico_colapso` sobre por que correlação zero não é o alvo.
    """
    frame = manifesto[manifesto["split"] == "train"]
    rotulos = frame[colunas_grupo]
    rotulos = rotulos[rotulos.notna().all(axis=1)]
    if len(rotulos) < 3:
        return {}
    return _estrutura(rotulos.astype(float).to_numpy())


def _estrutura(M: np.ndarray) -> dict[str, float]:
    """Correlação média, PC1 e diversidade de pico de uma matriz (N, C)."""
    if M.shape[0] < 3 or M.shape[1] < 2:
        return {}

    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(M.T)
    fora_diagonal = C[~np.eye(C.shape[0], dtype=bool)]
    correlacao = float(np.nanmean(fora_diagonal))

    Z = M - M.mean(axis=0)
    variancias = np.linalg.svd(Z, compute_uv=False) ** 2
    total = float(variancias.sum())
    pc1 = float(variancias[0] / total) if total > 0 else float("nan")

    picos = np.argmax(M, axis=1)
    contagem = np.bincount(picos, minlength=M.shape[1])
    return {
        "correlacao_media_entre_saidas": correlacao,
        "variancia_1o_componente": pc1,
        "saidas_distintas_no_pico": int((contagem > 0).sum()),
        "fracao_no_pico_mais_comum": float(contagem.max() / len(picos)),
    }


def _metricas_por_criterio(
    probs: np.ndarray, targets: np.ndarray, mask: np.ndarray, criterios: list[str],
    indices_softmax: list[int] | None = None,
) -> dict[str, dict[str, float]]:
    """AUC-ROC e F1 por critério, só sobre linhas observadas.

    O LIMIAR DO F1 depende da normalização do critério. Num sigmoid, 0,5 é o
    ponto neutro. Num grupo softmax de N saídas, não é: as probabilidades
    somam 1, então a saída média vale 1/N (0,083 com as 12 horas) e um
    limiar de 0,5 praticamente nunca dispara — o F1 sairia 0,000 para todas
    as horas mesmo num modelo bom, como de fato saiu no primeiro treino com
    softmax antes desta correção. O ponto neutro do grupo é 1/N: "esta hora
    recebeu mais massa do que receberia se a distribuição fosse uniforme".

    A AUC não precisa de ajuste — é baseada em ordenação, não em limiar.

    Um critério sem os dois valores de classe entre os observados (comum com
    poucos dados) tem AUC reportado como NaN em vez de derrubar o cálculo dos
    outros.
    """
    grupo = set(indices_softmax or [])
    limiar_softmax = 1.0 / len(grupo) if grupo else 0.5

    saida: dict[str, dict[str, float]] = {}
    for i, criterio in enumerate(criterios):
        observado = mask[:, i] > 0.5
        y = targets[observado, i]
        p = probs[observado, i]
        limiar = limiar_softmax if i in grupo else 0.5
        n_pos, n_neg = int(y.sum()), int((1 - y).sum())
        auc = float(roc_auc_score(y, p)) if n_pos > 0 and n_neg > 0 else float("nan")
        f1 = (float(f1_score(y, (p >= limiar).astype(int), zero_division=0))
              if len(y) else float("nan"))
        saida[criterio] = {
            "roc_auc": auc, "f1": f1, "limiar_f1": float(limiar),
            "n_observado": int(observado.sum()), "n_positivos": n_pos,
        }
    return saida


def treinar_multirrotulo(
    *,
    criterios: list[str],
    colunas: list[str],
    manifest_path: str | Path,
    attach_labels_fn: Callable[[Any, str | Path], Any],
    meta_xlsx: str | Path,
    criterios_softmax: list[str] | None = None,
    image_root: str | Path,
    output_dir: str | Path,
    prefixo_arquivo: str,
    rotulo_treino: str,
    rotulo_cobertura: str,
    architecture: str = "efficientnet_b3",
    pretrained: bool = True,
    image_size: int = 384,
    batch_size: int = 8,
    epochs: int = 80,
    freeze_backbone_epochs: int = 5,
    patience: int = 15,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    dropout: float = 0.20,
    color_jitter: bool = True,
    device_name: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    manifesto = load_manifest(manifest_path)
    manifesto = attach_labels_fn(manifesto, meta_xlsx)
    cobertura = {c: int(manifesto[col].notna().sum()) for c, col in zip(criterios, colunas)}
    print(f"{rotulo_cobertura} (casos com rótulo observado):")
    for c, n in cobertura.items():
        print(f"  {c:<28} {n}/{len(manifesto)}")

    output_dir = ensure_dir(output_dir)
    device = select_device(device_name)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    nw = 2 * max(n_gpus, 1) if n_gpus > 0 else 0

    tfm = build_transforms(image_size, color_jitter=color_jitter)
    loaders: dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        frame = manifesto[manifesto["split"] == split]
        if frame.empty:
            continue
        ds = CervixMultiLabelDataset(
            frame, colunas, image_root,
            transform=tfm["train" if split == "train" else "eval"])
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=nw, pin_memory=torch.cuda.is_available())
    if "train" not in loaders or "val" not in loaders:
        raise ValueError("Manifesto precisa ter splits train e val.")

    model = build_model(architecture, pretrained=pretrained, dropout=dropout,
                        n_outputs=len(criterios)).to(device)

    desconhecidos = set(criterios_softmax or []) - set(criterios)
    if desconhecidos:
        raise ValueError(f"criterios_softmax fora da lista de critérios: "
                         f"{sorted(desconhecidos)}")
    indices_softmax = [criterios.index(c) for c in (criterios_softmax or [])]
    indices_sigmoide = [i for i in range(len(criterios)) if i not in set(indices_softmax)]

    referencia_rotulos: dict[str, float] = {}
    if indices_softmax:
        criterio_perda = PerdaGrupoSoftmaxMaisSigmoides(indices_softmax, indices_sigmoide)
        print(f"\nGrupo softmax ({len(indices_softmax)} saídas concorrentes): "
              f"{', '.join(criterios_softmax)}")
        if indices_sigmoide:
            print("Sigmoides independentes: "
                  f"{', '.join(criterios[i] for i in indices_sigmoide)}")
        referencia_rotulos = _referencia_rotulos(
            manifesto, [colunas[i] for i in indices_softmax])
        if referencia_rotulos:
            print("Teto legítimo medido nos rótulos de treino (o que um modelo "
                  "perfeito mostraria):")
            print(f"  correlação média entre saídas "
                  f"{referencia_rotulos['correlacao_media_entre_saidas']:+.3f}"
                  f"   PC1 {referencia_rotulos['variancia_1o_componente']:.1%}")
            print("  (lesão ocupa arco contíguo — correlação positiva é "
                  "esperada, zero NÃO é o alvo)")
    else:
        criterio_perda = MaskedBCEWithLogits()

    if architecture == "resnet34":
        backbone_params = list(model.conv1.parameters()) + list(model.layer1.parameters()) \
            + list(model.layer2.parameters()) + list(model.layer3.parameters()) \
            + list(model.layer4.parameters())
        head_params = list(model.fc.parameters())
    else:
        backbone_params = list(model.features.parameters())
        head_params = list(model.classifier.parameters())

    otimizador = AdamW([
        {"params": backbone_params, "lr": learning_rate * 0.1},
        {"params": head_params, "lr": learning_rate},
    ], weight_decay=weight_decay)
    agendador = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        otimizador, T_0=10, T_mult=2, eta_min=1e-6)

    melhor_escore = -np.inf
    melhor_estado = copy.deepcopy(model.state_dict())
    melhor_epoca = 0
    sem_melhora = 0

    # Um "melhor" independente POR CRITÉRIO, além do conjunto — ver docstring
    # do módulo. Guardado em memória (N cópias do state_dict cabem folgado
    # numa GPU de 6 GB: ~44 MB cada no EfficientNet-B3) e só vai a disco no
    # final, para não gravar dezenas de vezes por época à toa.
    melhor_escore_criterio: dict[str, float] = {c: -np.inf for c in criterios}
    melhor_epoca_criterio: dict[str, int] = {c: 0 for c in criterios}
    melhor_estado_criterio: dict[str, dict] = {c: copy.deepcopy(model.state_dict())
                                               for c in criterios}

    historico: list[dict[str, Any]] = []
    inicio = time.time()

    for epoca in range(epochs):
        set_backbone_trainable(model, architecture, epoca >= freeze_backbone_epochs)
        perda = _train_epoch(model, loaders["train"], criterio_perda, otimizador,
                             device, epoca, epochs, rotulo_treino)
        agendador.step(epoca + 1)

        pred = _predict(model, loaders["val"], device, indices_softmax)
        metricas_val = _metricas_por_criterio(
            pred["probs"], pred["targets"], pred["mask"], criterios, indices_softmax)
        aucs_validos = [m["roc_auc"] for m in metricas_val.values() if np.isfinite(m["roc_auc"])]
        escore = float(np.mean(aucs_validos)) if aucs_validos else -1.0

        linha = (f"Epoch {epoca + 1:03d}/{epochs} | Loss={perda:.4f} | "
                 f"AUC médio={escore:.4f}")
        diagnostico = (_diagnostico_colapso(pred["probs"], indices_softmax)
                       if indices_softmax else {})
        if diagnostico:
            linha += (f" | colapso: r={diagnostico['correlacao_media_entre_saidas']:+.2f} "
                      f"PC1={diagnostico['variancia_1o_componente']:.0%} "
                      f"picos={diagnostico['saidas_distintas_no_pico']}")
        print(linha)

        historico.append({"epoch": epoca + 1, "train_loss": perda,
                          "val_mean_auc": escore, "val_por_criterio": metricas_val,
                          "diagnostico_colapso": diagnostico})

        for c in criterios:
            auc_c = metricas_val[c]["roc_auc"]
            if np.isfinite(auc_c) and auc_c > melhor_escore_criterio[c]:
                melhor_escore_criterio[c] = auc_c
                melhor_epoca_criterio[c] = epoca + 1
                melhor_estado_criterio[c] = copy.deepcopy(model.state_dict())

        if escore > melhor_escore:
            melhor_escore, melhor_epoca = escore, epoca + 1
            melhor_estado = copy.deepcopy(model.state_dict())
            sem_melhora = 0
        else:
            sem_melhora += 1
            if sem_melhora >= patience:
                print(f"Parada antecipada na época {epoca + 1}")
                break

    print("\nMelhor época por critério (independente da média conjunta):")
    for c in criterios:
        marca = "  <- igual à do conjunto" if melhor_epoca_criterio[c] == melhor_epoca else ""
        print(f"  {c:<28} época {melhor_epoca_criterio[c]:>3}  "
             f"AUC(val)={melhor_escore_criterio[c]:.3f}{marca}")

    def _avaliar_no_teste(estado: dict) -> dict[str, dict[str, float]]:
        model.load_state_dict(estado)
        pred = _predict(model, loaders["test"], device, indices_softmax)
        return _metricas_por_criterio(pred["probs"], pred["targets"], pred["mask"],
                                      criterios, indices_softmax)

    resultados: dict[str, Any] = {}
    if "test" in loaders:
        resultados["checkpoint_conjunto"] = _avaliar_no_teste(melhor_estado)
        print("\nTeste, checkpoint CONJUNTO (época da melhor média):")
        for c, m in resultados["checkpoint_conjunto"].items():
            print(f"  {c:<28} AUC={m['roc_auc']:.3f}  F1={m['f1']:.3f}  "
                 f"n={m['n_observado']} ({m['n_positivos']} positivos)")

        # Cada critério avaliado com o PRÓPRIO checkpoint ótimo — não o
        # conjunto. Isso responde: quanto sobrou na mesa por escolher uma
        # única época para todos ao mesmo tempo?
        resultados["checkpoint_por_criterio"] = {}
        print("\nTeste, checkpoint PRÓPRIO de cada critério:")
        for c in criterios:
            m = _avaliar_no_teste(melhor_estado_criterio[c])[c]
            resultados["checkpoint_por_criterio"][c] = m
            delta = m["roc_auc"] - resultados["checkpoint_conjunto"][c]["roc_auc"]
            sinal = "+" if delta >= 0 else ""
            print(f"  {c:<28} AUC={m['roc_auc']:.3f}  F1={m['f1']:.3f}  "
                 f"({sinal}{delta:.3f} vs. checkpoint conjunto)")

    model.load_state_dict(melhor_estado)

    # `criterios_softmax` vai gravado no checkpoint porque a leitura DEPENDE
    # dele: aplicar sigmoid a saídas treinadas com softmax devolve um número
    # que não é o que a perda otimizou. Quem carrega (relatório, tabela
    # cruzada, concordância) usa esta chave para escolher a normalização.
    grupo_softmax = list(criterios_softmax or [])
    comum = {
        "architecture": architecture, "multilabel": True,
        "criterios": criterios, "colunas": colunas,
        "criterios_softmax": grupo_softmax,
        "dropout": dropout, "image_size": image_size,
    }

    checkpoint_path = output_dir / f"{prefixo_arquivo}_model.pt"
    torch.save({**comum, "model_state_dict": melhor_estado,
                "checkpoint_kind": "conjunto"}, checkpoint_path)

    checkpoints_por_criterio: dict[str, str] = {}
    for c, coluna in zip(criterios, colunas):
        caminho_c = output_dir / f"{prefixo_arquivo}_model_{coluna}.pt"
        torch.save({**comum, "model_state_dict": melhor_estado_criterio[c],
                    "checkpoint_kind": "por_criterio", "criterio_otimizado": c,
                    "best_epoch": melhor_epoca_criterio[c]}, caminho_c)
        checkpoints_por_criterio[c] = str(caminho_c)

    diagnostico_final = historico[-1].get("diagnostico_colapso") if historico else {}
    if diagnostico_final:
        print("\nDiagnóstico de colapso do grupo softmax (última época, validação):")
        print(f"  correlação média entre as saídas  "
              f"{diagnostico_final['correlacao_media_entre_saidas']:+.3f}")
        print(f"  variância no 1º componente        "
              f"{diagnostico_final['variancia_1o_componente']:.1%}")
        print(f"  saídas distintas no pico          "
              f"{diagnostico_final['saidas_distintas_no_pico']}/{len(indices_softmax)}")
        print(f"  fração no pico mais comum         "
              f"{diagnostico_final['fracao_no_pico_mais_comum']:.1%}")
        if referencia_rotulos:
            print(f"  --- teto dos rótulos: r="
                  f"{referencia_rotulos['correlacao_media_entre_saidas']:+.3f}, "
                  f"PC1={referencia_rotulos['variancia_1o_componente']:.1%} "
                  "(alvo, não zero)")
        print("  --- treino colapsado com sigmoides independentes: "
              "r=+0,953, PC1=96,7%, 5/12 saídas, 65%")

    resumo = {
        "checkpoint": str(checkpoint_path),
        "checkpoints_por_criterio": checkpoints_por_criterio,
        "architecture": architecture,
        "criterios": criterios, "criterios_softmax": grupo_softmax,
        "diagnostico_colapso_final": diagnostico_final,
        "referencia_estrutura_rotulos": referencia_rotulos,
        "cobertura": cobertura,
        "elapsed_seconds": time.time() - inicio,
        "best_epoch": melhor_epoca, "best_val_mean_auc": float(melhor_escore),
        "best_epoch_por_criterio": melhor_epoca_criterio,
        "best_val_auc_por_criterio": {c: float(v) for c, v in melhor_escore_criterio.items()},
        "results": resultados, "history": historico,
    }
    resumo_path = output_dir / f"{prefixo_arquivo}_summary.json"
    write_json(resumo_path, resumo)
    print(f"\nCheckpoint conjunto:      {checkpoint_path}")
    print(f"Checkpoints por critério: {output_dir}/{prefixo_arquivo}_model_<criterio>.pt")
    print(f"Resumo:                   {resumo_path}")
    return resumo
