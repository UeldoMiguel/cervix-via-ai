"""Pré-treino auto-supervisionado por predição de rotação (RotNet).

Gidaris, Singh & Komodakis, 2018 — "Unsupervised Representation Learning by
Predicting Image Rotations". Escolhido em vez de contrastivo (SimCLR/BYOL)
porque esses exigem lote grande ou banco de memória para funcionar bem, e o
lote aqui é 8 numa GPU de 6 GB — SimCLR com lote pequeno degrada bastante.
RotNet aprende com QUALQUER tamanho de lote, e é competitivo o bastante para
servir de inicialização de backbone, que é o único uso pretendido aqui.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from ..config import DEFAULT_ACERVO_DIR, DEFAULT_OUTPUT_DIR
from ..memoria import plano_de_lote
from ..data.unlabeled import RotationDataset, scan_images
from ..models.build import build_model
from ..utils import ensure_dir, select_device, set_seed, write_json


#: ConvNeXt tem `classifier` como Sequential(LayerNorm2d, Flatten, Linear) —
#: o flatten mora DENTRO da cabeça, ao contrário de resnet/efficientnet, onde
#: a cabeça já recebe vetor achatado. Trocar a cabeça inteira ali quebraria o
#: forward; melhor recusar do que produzir um checkpoint corrompido.
SUPPORTED_ARCHITECTURES = ("efficientnet_b3", "efficientnet_b4", "resnet34")


def _cabeca_de_rotacao(model: nn.Module, architecture: str, in_features: int) -> None:
    """Troca a cabeça de 1 saída (classificação) por 4 (rotação)."""
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Pré-treino não suportado para '{architecture}'. "
            f"Use uma de: {SUPPORTED_ARCHITECTURES}.")
    nova = nn.Linear(in_features, 4)
    if architecture == "resnet34":
        model.fc = nova
    else:
        model.classifier = nova


def exportar_backbone_imagenet(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    architecture: str = "efficientnet_b4",
    image_size: int = 384,
) -> dict[str, Any]:
    """Grava um `pretext_backbone.pt` com os pesos do ImageNet, sem treinar.

    É o método PADRÃO de pré-treino do projeto, e a razão é medida: numa sonda
    linear sobre as 293 imagens rotuladas (features congeladas, CV agrupada
    por caso), o ImageNet dá AUC 0,776 e nenhuma variante do pretexto de
    rotação passou disso — a melhor delas apenas empatou, e as demais pioraram:

        ImageNet ........................ 0,776
        RotNet do ImageNet, lr 1e-4 ..... 0,776   empata, custa 20 épocas
        RotNet do ImageNet, lr 1e-3 ..... 0,692
        peso aleatório .................. 0,674
        RotNet do zero, 20 épocas ....... 0,567

    Com 913 imagens sem rótulo não há como superar o que 1,28 milhão ensinou.
    O pretexto de rotação, além disso, é resolvido pelos ARTEFATOS: só a
    periferia do quadro dá 0,460 de acurácia de rotação contra 0,411 só com o
    tecido — um colo é um disco quase simétrico, e as pistas de orientação são
    espéculo, moldura preta e o timestamp gravado na imagem.

    SEJA EXPLÍCITO SOBRE O QUE ISTO FAZ: nada além de copiar o ImageNet para um
    arquivo. `train` já parte do ImageNet por padrão, então passar este
    checkpoint em `--pretrained-backbone` é equivalente a não passar nada. Ele
    existe para que a etapa de pré-treino do pipeline tenha uma saída
    concreta e auditável, e para deixar registrado no arquivo QUAL foi a
    inicialização usada.
    """
    output_dir = ensure_dir(output_dir)
    modelo = build_model(architecture, pretrained=True, dropout=0.10)
    caminho = output_dir / "pretext_backbone.pt"
    torch.save({
        "model_state_dict": modelo.state_dict(), "architecture": architecture,
        "image_size": image_size, "metodo": "imagenet",
        "iniciado_de": "imagenet", "val_rotation_accuracy": float("nan"),
    }, caminho)

    resumo = {
        "metodo": "imagenet", "architecture": architecture,
        "image_size": image_size, "backbone_checkpoint": str(caminho),
        "treinou": False,
        "nota": ("Pesos do ImageNet, sem treino de pretexto. `train` ja parte "
                 "do ImageNet por padrao, entao usar este checkpoint em "
                 "--pretrained-backbone e equivalente a nao usar."),
    }
    write_json(output_dir / "pretext_summary.json", resumo)

    print(f"Pre-treino: IMAGENET ({architecture}, {image_size}px)")
    for linha in (
        "  Nenhum treino de pretexto foi executado -- e o padrao do projeto.",
        "  Medido por sonda linear nas 293 rotuladas: ImageNet 0,776; a melhor",
        "  variante de RotNet apenas empata (0,776) gastando 20 epocas, e as",
        "  demais pioram (0,692 e 0,567). Para reproduzir a comparacao, use",
        "  --metodo rotnet.",
    ):
        print(linha)
    print(f"Backbone: {caminho}")
    return resumo


def pretrain_rotation(
    data_dir: str | Path = DEFAULT_ACERVO_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    architecture: str = "efficientnet_b3",
    image_size: int = 384,
    pretrained: bool = True,
    batch_size: int = 8,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.01,
    val_fraction: float = 0.10,
    device_name: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    caminhos = scan_images(data_dir)
    if len(caminhos) < 20:
        raise ValueError(
            f"Só {len(caminhos)} imagens em {data_dir} — pouco para pré-treino.")

    device = select_device(device_name)
    output_dir = ensure_dir(output_dir)
    print(f"Pré-treino RotNet: {len(caminhos)} imagens (sem rótulo) de {data_dir}")

    dataset = RotationDataset(caminhos, image_size)
    n_val = max(1, int(len(dataset) * val_fraction))
    n_treino = len(dataset) - n_val
    ds_treino, ds_val = random_split(
        dataset, [n_treino, n_val],
        generator=torch.Generator().manual_seed(seed))

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    nw = 2 * max(n_gpus, 1) if n_gpus > 0 else 0
    # O lote pedido pode nao caber; o que cabe vira MICRO-lote, e a acumulacao
    # de gradiente reconstroi o lote efetivo. O passo do otimizador continua
    # sendo dado sobre `batch_size` amostras, entao a trajetoria de treino e a
    # mesma; so o BatchNorm passa a ver `micro` amostras por vez, que e o
    # unico efeito colateral e e bem entendido (estatisticas mais ruidosas,
    # nao corrompidas).
    def _construir_pretexto():
        alvo = build_model(architecture, pretrained=pretrained, dropout=0.10)
        entradas = (alvo.fc[1].in_features if architecture == "resnet34"
                    else alvo.classifier[1].in_features)
        _cabeca_de_rotacao(alvo, architecture, entradas)
        return alvo

    micro, acumulacao = plano_de_lote(_construir_pretexto, image_size,
                                      batch_size, device, n_saidas=4)

    loader_treino = DataLoader(ds_treino, batch_size=micro, shuffle=True,
                               num_workers=nw, pin_memory=torch.cuda.is_available())
    loader_val = DataLoader(ds_val, batch_size=micro, shuffle=False,
                            num_workers=nw, pin_memory=torch.cuda.is_available())

    # Parte do ImageNet, nao do zero.
    #
    # A versao anterior partia de peso aleatorio, com o argumento de que assim
    # o pre-treino seria comparado contra o baseline mais honesto. O argumento
    # estava certo sobre metodologia e errado sobre o produto: o backbone que
    # saia dali ia SUBSTITUIR o ImageNet no treino seguinte, e 913 imagens nao
    # reconstroem o que 1,28 milhao ensinou. Medido por sonda linear nas 293
    # rotuladas, aquele backbone dava AUC 0,567 — abaixo dos 0,674 de peso
    # aleatorio e bem abaixo dos 0,776 do ImageNet.
    #
    # Partindo do ImageNet o pretexto vira ADAPTACAO DE DOMINIO: as features
    # de fotos naturais ja estao la, e a rotacao so as ajusta a colposcopia.
    # O risco muda de "nao aprender nada" para "esquecer o ImageNet", e quem
    # controla isso e a taxa de aprendizado. Medido, 5 epocas partindo do
    # ImageNet, avaliado por sonda linear nas 293 rotuladas:
    #
    #     ImageNet puro ............ AUC 0,776
    #     pretexto com lr 1e-4 ..... AUC 0,776   preserva
    #     pretexto com lr 1e-3 ..... AUC 0,692   esquece
    #
    # E o par mais instrutivo do arquivo: com lr 1e-3 a acuracia de ROTACAO
    # sobe (74,7% contra 61,5%) enquanto a representacao PIORA. Ir melhor no
    # pretexto e ir pior na tarefa real e o que se espera quando o pretexto e
    # resolvido por artefato — quanto mais o modelo se especializa em achar
    # especulo, moldura e timestamp para decidir orientacao, menos capacidade
    # sobra para tecido. Dai o padrao de `--lr` ter caido para 1e-4.
    #
    # `dropout` baixo: nao ha problema de overfitting tao severo com 913
    # imagens de pretexto quanto com 293 rotuladas.
    model = build_model(architecture, pretrained=pretrained,
                        dropout=0.10).to(device)
    if architecture == "resnet34":
        in_features = model.fc[1].in_features
    else:
        in_features = model.classifier[1].in_features
    _cabeca_de_rotacao(model, architecture, in_features)
    model = model.to(device)

    criterio = nn.CrossEntropyLoss()
    otimizador = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    agendador = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=epochs)

    melhor_acc, melhor_estado = -1.0, None
    historico: list[dict[str, Any]] = []
    inicio = time.time()

    for epoca in range(epochs):
        model.train()
        perda_total, n = 0.0, 0
        barra = tqdm(loader_treino, desc=f"Pretexto {epoca + 1}/{epochs}", leave=False)
        otimizador.zero_grad(set_to_none=True)
        for passo, (imagens, rotacoes) in enumerate(barra, start=1):
            imagens, rotacoes = imagens.to(device), rotacoes.to(device)
            logits = model(imagens)
            loss = criterio(logits, rotacoes)
            # Divide a perda pela acumulacao: os gradientes de `acumulacao`
            # micro-lotes SOMAM, e sem isto o gradiente efetivo ficaria
            # `acumulacao` vezes maior que o de um lote unico do mesmo tamanho
            # -- o mesmo que multiplicar a taxa de aprendizado sem querer.
            (loss / acumulacao).backward()
            if passo % acumulacao == 0 or passo == len(barra):
                # Recorte DEPOIS de acumular: recortar cada micro-lote
                # limitaria cada parcela em vez do gradiente do lote efetivo,
                # que e o que a norma maxima deveria governar.
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                otimizador.step()
                otimizador.zero_grad(set_to_none=True)
            bs = imagens.size(0)
            perda_total += float(loss.item()) * bs
            n += bs
            barra.set_postfix(loss=f"{loss.item():.4f}")
        perda_media = perda_total / max(n, 1)
        agendador.step()

        model.eval()
        acertos, total = 0, 0
        with torch.no_grad():
            for imagens, rotacoes in loader_val:
                imagens, rotacoes = imagens.to(device), rotacoes.to(device)
                pred = model(imagens).argmax(dim=1)
                acertos += int((pred == rotacoes).sum())
                total += rotacoes.size(0)
        acc_val = acertos / max(total, 1)
        print(f"Época {epoca + 1:03d}/{epochs} | Loss={perda_media:.4f} | "
              f"acurácia de rotação (val)={acc_val:.3f}")
        historico.append({"epoch": epoca + 1, "loss": perda_media, "val_accuracy": acc_val})

        if acc_val > melhor_acc:
            melhor_acc = acc_val
            melhor_estado = {k: v.detach().cpu().clone()
                             for k, v in model.state_dict().items()}

    if melhor_estado is not None:
        model.load_state_dict(melhor_estado)

    caminho = output_dir / "pretext_backbone.pt"
    # Salva o state_dict INTEIRO (backbone + cabeça de rotação, que ninguém
    # vai reaproveitar) — é `load_pretrained_backbone` quem filtra na hora de
    # carregar. Formato mais simples do que separar aqui e reconciliar lá.
    torch.save({
        "model_state_dict": model.state_dict(), "architecture": architecture,
        "image_size": image_size, "val_rotation_accuracy": melhor_acc,
        "iniciado_de": "imagenet" if pretrained else "aleatorio",
        "n_images": len(caminhos),
    }, caminho)

    resumo = {
        "backbone_checkpoint": str(caminho), "architecture": architecture,
        "n_images": len(caminhos), "n_train": n_treino, "n_val": n_val,
        "epochs_run": len(historico), "best_val_rotation_accuracy": melhor_acc,
        "iniciado_de": "imagenet" if pretrained else "aleatorio",
        "batch_size_pedido": batch_size, "micro_lote": micro,
        "acumulacao": acumulacao,
        "elapsed_seconds": time.time() - inicio, "history": historico,
    }
    write_json(output_dir / "pretext_summary.json", resumo)
    print(f"\nAcuracia de rotacao no acaso: 25% (4 classes). "
          f"Obtida: {melhor_acc:.1%}.")
    for _linha in (
        "  ATENCAO: esta acuracia NAO mede a qualidade do backbone.",
        "  Medido neste acervo, subir de 61,5% para 74,7% (so aumentando o lr)",
        "  fez a representacao PIORAR de AUC 0,776 para 0,692 na sonda linear.",
        "  O pretexto e resolvido pela periferia do quadro -- especulo, moldura,",
        "  timestamp --, nao pelo tecido. Para julgar o backbone, compare-o ao",
        "  ImageNet puro numa sonda linear.",
    ):
        print(_linha)
    print(f"Backbone: {caminho}")
    return resumo


def load_pretrained_backbone(model: nn.Module, checkpoint_path: str | Path,
                             architecture: str) -> int:
    """Carrega SÓ os pesos do backbone de um checkpoint de pré-treino.

    Ignora a cabeça de rotação (4 saídas) — incompatível por forma com a
    cabeça de classificação (1 saída) que `model` já tem. Devolve quantas
    chaves foram carregadas, para o chamador confirmar que não foi um no-op
    silencioso por nome de camada divergente.
    """
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Pré-treino não suportado para '{architecture}'. "
            f"Use uma de: {SUPPORTED_ARCHITECTURES}.")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    estado_fonte = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    prefixo_cabeca = "fc." if architecture == "resnet34" else "classifier."
    filtrado = {k: v for k, v in estado_fonte.items() if not k.startswith(prefixo_cabeca)}

    faltando, inesperadas = model.load_state_dict(filtrado, strict=False)
    carregadas = len(filtrado) - len(inesperadas)
    if carregadas == 0:
        raise RuntimeError(
            f"Nenhuma chave do backbone bateu entre {checkpoint_path} e o "
            f"modelo ({architecture}) — provavelmente arquiteturas diferentes.")
    print(f"  Backbone pré-treinado carregado: {carregadas} tensores de "
          f"{checkpoint_path}")
    return carregadas
