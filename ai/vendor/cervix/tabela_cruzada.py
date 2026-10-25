"""Tabela cruzada: junta as predições dos 3 modelos (binário, achados de
Swede, localização) por caso, num CSV só.

Diferente de `relatorio.py` (uma imagem, um comando), isto varre um split
inteiro e responde perguntas de correlação que nenhum modelo isolado
responde: "os casos que o binário erra são os que têm Vessels mal previsto
também?", "lesões em múltiplos quadrantes têm mais falso negativo?".

Cada checkpoint é CARREGADO UMA VEZ e reaproveitado para todas as imagens do
split — carregar de novo por imagem (como `relatorio.py` faz, ok para uma
imagem só) seria caro demais aqui.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .config import DEFAULT_DATA_DIR, DEFAULT_MANIFEST, DEFAULT_OUTPUT_DIR
from .data.dataset import load_manifest
from .data.transforms import build_transforms
from .inference import probabilidades_multirrotulo
from .models.build import build_model
from .utils import ensure_dir, select_device, write_json


def _carregar_binario(checkpoint_path: str | Path, device_name: str = "auto"):
    device = select_device(device_name)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    modelo = build_model(ckpt["architecture"], pretrained=False,
                         dropout=float(ckpt.get("dropout", 0.4)))
    modelo.load_state_dict(ckpt["model_state_dict"])
    modelo.to(device).eval()
    return modelo, ckpt, device


def _carregar_multirrotulo(checkpoint_path: str | Path, device_name: str = "auto"):
    device = select_device(device_name)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    modelo = build_model(ckpt["architecture"], pretrained=False,
                         dropout=float(ckpt.get("dropout", 0.4)),
                         n_outputs=len(ckpt["criterios"]))
    modelo.load_state_dict(ckpt["model_state_dict"])
    modelo.to(device).eval()
    return modelo, ckpt, device


@torch.no_grad()
def _prever_binario_lote(
    modelo, ckpt, device, itens: list[tuple[str, Path]],
) -> dict[str, list[float]]:
    """patient_id -> lista de probabilidades (uma por imagem do caso)."""
    transform = build_transforms(int(ckpt["image_size"]))["eval"]
    temperatura = float(ckpt.get("temperature", 1.0))
    saida: dict[str, list[float]] = {}
    for pid, caminho in itens:
        with Image.open(caminho) as img:
            tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
        logit = modelo(tensor).squeeze()
        prob = float(torch.sigmoid(logit / max(temperatura, 1e-3)).item())
        saida.setdefault(pid, []).append(prob)
    return saida


@torch.no_grad()
def _prever_multirrotulo_lote(
    modelo, ckpt, device, itens: list[tuple[str, Path]],
) -> dict[str, dict[str, list[float]]]:
    """patient_id -> {criterio: [probabilidades, uma por imagem do caso]}."""
    transform = build_transforms(int(ckpt["image_size"]))["eval"]
    criterios = ckpt["criterios"]
    saida: dict[str, dict[str, list[float]]] = {}
    for pid, caminho in itens:
        with Image.open(caminho) as img:
            tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
        probs = probabilidades_multirrotulo(modelo(tensor)[0], ckpt).cpu().numpy()
        registro = saida.setdefault(pid, {c: [] for c in criterios})
        for c, p in zip(criterios, probs):
            registro[c].append(float(p))
    return saida


def _prever_multirrotulo_por_criterio_lote(
    pasta_treino: Path, prefixo: str, itens: list[tuple[str, Path]],
    device_name: str = "auto",
) -> tuple[dict[str, dict[str, list[float]]], list[str]]:
    """Um modelo carregado POR CRITÉRIO (o ótimo de cada um), reaproveitado
    para todas as imagens do split — N cargas de modelo, não N-por-imagem.

    Não vale para critérios em GRUPO SOFTMAX: lidos de redes diferentes, os
    números do grupo deixam de somar 1 e a escala relativa entre eles vira
    arbitrária (ver `concordancia._probabilidades_localizacao`). Nesse caso
    cai no checkpoint conjunto, onde o grupo é um softmax de verdade.
    """
    resumo_path = pasta_treino / f"{prefixo}_summary.json"
    resumo = json.loads(resumo_path.read_text(encoding="utf-8")) if resumo_path.exists() else None
    # Resumos de treinos anteriores a seleção de checkpoint por critério não
    # tem "checkpoints_por_criterio" — cai no checkpoint conjunto (um forward
    # só) em vez de estourar KeyError.
    if (resumo is not None and "checkpoints_por_criterio" in resumo
            and not resumo.get("criterios_softmax")):
        criterios = resumo["criterios"]
        saida: dict[str, dict[str, list[float]]] = {}
        for c in criterios:
            modelo, ckpt, device = _carregar_multirrotulo(
                resumo["checkpoints_por_criterio"][c], device_name)
            idx = ckpt["criterios"].index(c)
            transform = build_transforms(int(ckpt["image_size"]))["eval"]
            for pid, caminho in itens:
                with Image.open(caminho) as img:
                    tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
                prob = float(
                    probabilidades_multirrotulo(modelo(tensor)[0], ckpt)[idx].item())
                saida.setdefault(pid, {c2: [] for c2 in criterios})[c].append(prob)
        return saida, criterios

    modelo, ckpt, device = _carregar_multirrotulo(
        pasta_treino / f"{prefixo}_model.pt", device_name)
    saida = _prever_multirrotulo_lote(modelo, ckpt, device, itens)
    return saida, list(ckpt["criterios"])


def _media_por_caso(por_imagem: dict[str, list[float]]) -> dict[str, float]:
    return {pid: float(np.mean(vs)) for pid, vs in por_imagem.items()}


def gerar_tabela_cruzada(
    checkpoint_binario: str | Path,
    pasta_multirrotulo: str | Path | None = None,
    pasta_localizacao: str | Path | None = None,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    image_root: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    split: str = "test",
    device_name: str = "auto",
) -> pd.DataFrame:
    """Uma linha por CASO, uma coluna por saída de cada modelo — o `split`
    inteiro, não uma imagem. Várias imagens do mesmo caso são agregadas pela
    média (mesmo critério de `aggregate_case_predictions` usado no resto do
    projeto).
    """
    manifesto = load_manifest(manifest_path)
    # "all" junta os 3 splits — os checkpoints foram treinados olhando o
    # "train", entao a correlacao dessa fatia fica inflada (o modelo ja viu
    # esses casos); ainda assim e o N mais alto disponivel para perguntar "que
    # achado acompanha gravidade", o que pesa mais que o vies de treino nessa
    # leitura exploratoria.
    frame = manifesto if split == "all" else manifesto[manifesto["split"] == split]
    if frame.empty:
        raise ValueError(f"Split '{split}' vazio em {manifest_path}")

    image_root = Path(image_root)
    itens = [(str(row["patient_id"]), image_root / row["image_path"])
             for _, row in frame.iterrows()]
    alvo_por_caso = (frame.drop_duplicates("patient_id")
                     .set_index("patient_id")["target"].to_dict())

    print(f"Tabela cruzada | split '{split}' | {len(itens)} imagens, "
         f"{len(alvo_por_caso)} casos")

    tabela = pd.DataFrame({"patient_id": list(alvo_por_caso.keys())})
    tabela["target"] = tabela["patient_id"].map(alvo_por_caso).astype(int)

    print("  Carregando checkpoint binário...")
    modelo_bin, ckpt_bin, device = _carregar_binario(checkpoint_binario, device_name)
    prob_bin = _media_por_caso(_prever_binario_lote(modelo_bin, ckpt_bin, device, itens))
    tabela["prob_binaria"] = tabela["patient_id"].map(prob_bin)
    del modelo_bin
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if pasta_multirrotulo is not None:
        print("  Carregando checkpoints do multi-rótulo (um por critério)...")
        por_imagem, criterios = _prever_multirrotulo_por_criterio_lote(
            Path(pasta_multirrotulo), "multilabel", itens, device_name)
        for c in criterios:
            valores = {pid: registro[c] for pid, registro in por_imagem.items()}
            tabela[f"achado_{c}"] = tabela["patient_id"].map(_media_por_caso(valores))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if pasta_localizacao is not None:
        print("  Carregando checkpoints da localização (um por critério)...")
        por_imagem, criterios = _prever_multirrotulo_por_criterio_lote(
            Path(pasta_localizacao), "localizacao", itens, device_name)
        for c in criterios:
            valores = {pid: registro[c] for pid, registro in por_imagem.items()}
            tabela[f"loc_{c}"] = tabela["patient_id"].map(_media_por_caso(valores))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    output_dir = ensure_dir(output_dir)
    csv_path = output_dir / f"tabela_cruzada_{split}.csv"
    tabela.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"\nTabela: {csv_path}  ({len(tabela)} casos, {len(tabela.columns)} colunas)")

    # Correlacao de Pearson de cada coluna numerica contra o alvo binario —
    # primeira leitura de "este achado/posicao acompanha gravidade?", sem
    # substituir uma analise estatistica de verdade feita depois.
    numericas = tabela.select_dtypes(include=[np.number]).columns.drop(
        ["target"], errors="ignore")
    correlacoes = {c: float(tabela[["target", c]].corr().iloc[0, 1])
                  for c in numericas if tabela[c].notna().sum() > 2}
    correlacoes = dict(sorted(correlacoes.items(), key=lambda kv: abs(kv[1]), reverse=True))

    print("\nCorrelação (Pearson) com o alvo binário (alto grau/câncer), maior |r| primeiro:")
    for c, r in correlacoes.items():
        print(f"  {c:<28} r={r:+.3f}")

    resumo_path = output_dir / f"tabela_cruzada_{split}_correlacoes.json"
    write_json(resumo_path, {"split": split, "n_casos": len(tabela),
                             "correlacao_com_alvo": correlacoes})
    print(f"Correlações: {resumo_path}")
    return tabela
