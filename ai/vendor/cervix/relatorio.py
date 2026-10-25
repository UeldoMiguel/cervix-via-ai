"""Relatório consolidado: classificação + achados (Swede) + localização,
numa imagem só, um comando só.

Os três modelos são independentes (checkpoints, treinos e telas separados) —
este módulo só os chama em sequência e junta as saídas num JSON. Achados e
localização usam, quando disponível, o checkpoint ÓTIMO de cada critério
(ver `cervix/training/_multilabel_core.py`), não o checkpoint conjunto — um
forward a mais por critério, mas é a melhor versão possível de cada saída.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .config import INDEX_TO_LABEL
from .data.transforms import build_transforms
from .inference import load_checkpoint_model, probabilidades_multirrotulo
from .models.build import build_model
from .utils import _json_default, select_device


def _carregar_multirrotulo(
    checkpoint_path: str | Path, device_name: str = "auto",
) -> tuple[torch.nn.Module, dict[str, Any], torch.device]:
    device = select_device(device_name)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    modelo = build_model(ckpt["architecture"], pretrained=False,
                         dropout=float(ckpt.get("dropout", 0.4)),
                         n_outputs=len(ckpt["criterios"]))
    modelo.load_state_dict(ckpt["model_state_dict"])
    modelo.to(device).eval()
    return modelo, ckpt, device


def _prever_um_criterio(
    image_path: Path, checkpoint_path: str | Path, criterio: str,
    device_name: str = "auto",
) -> float:
    modelo, ckpt, device = _carregar_multirrotulo(checkpoint_path, device_name)
    idx = ckpt["criterios"].index(criterio)
    transform = build_transforms(int(ckpt["image_size"]))["eval"]
    with Image.open(image_path) as img:
        tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        return float(probabilidades_multirrotulo(modelo(tensor)[0], ckpt)[idx].item())


def _prever_multirrotulo(
    image_path: Path, pasta_treino: Path, prefixo: str, device_name: str = "auto",
) -> dict[str, float]:
    """Probabilidade por critério — checkpoint ÓTIMO de cada um quando o
    resumo do treino está na pasta; cai para o checkpoint conjunto (um
    forward só) se não estiver.
    """
    resumo_path = pasta_treino / f"{prefixo}_summary.json"
    resumo = (json.loads(resumo_path.read_text(encoding="utf-8"))
              if resumo_path.exists() else None)
    # Resumos de treinos anteriores à seleção de checkpoint por critério não
    # têm "checkpoints_por_criterio" — cai no checkpoint conjunto em vez de
    # estourar KeyError (mesma guarda de `tabela_cruzada`).
    if resumo is not None and "checkpoints_por_criterio" in resumo:
        return {
            c: _prever_um_criterio(image_path, resumo["checkpoints_por_criterio"][c],
                                   c, device_name)
            for c in resumo["criterios"]
        }

    caminho_conjunto = pasta_treino / f"{prefixo}_model.pt"
    modelo, ckpt, device = _carregar_multirrotulo(caminho_conjunto, device_name)
    transform = build_transforms(int(ckpt["image_size"]))["eval"]
    with Image.open(image_path) as img:
        tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = probabilidades_multirrotulo(modelo(tensor)[0], ckpt).cpu().numpy()
    return {c: float(p) for c, p in zip(ckpt["criterios"], probs)}


def gerar_relatorio_completo(
    image_path: str | Path,
    checkpoint_binario: str | Path,
    pasta_multirrotulo: str | Path | None = None,
    pasta_localizacao: str | Path | None = None,
    limiar_achado: float = 0.5,
    device_name: str = "auto",
) -> dict[str, Any]:
    """Classificação + achados + localização, numa imagem só.

    `pasta_multirrotulo`/`pasta_localizacao` são as pastas de SAÍDA de um
    treino já rodado (`train-multilabel`/`train-localizacao`) — cada bloco é
    opcional; sem elas, o relatório sai só com a classificação binária,
    igual ao `predict` de sempre.
    """
    image_path = Path(image_path)

    modelo, ckpt, device = load_checkpoint_model(checkpoint_binario, device_name)
    limiar = float(ckpt.get("threshold", 0.50))
    temperatura = float(ckpt.get("temperature", 1.0))
    transform = build_transforms(int(ckpt["image_size"]))["eval"]
    with Image.open(image_path) as img:
        tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        logit = modelo(tensor).squeeze()
        probabilidade = float(torch.sigmoid(logit / max(temperatura, 1e-3)).item())

    relatorio: dict[str, Any] = {
        "image_path": str(image_path),
        "classificacao": {
            "probability_high_grade_or_cancer": probabilidade,
            "threshold": limiar,
            "prediction": INDEX_TO_LABEL[int(probabilidade >= limiar)],
        },
    }

    if pasta_multirrotulo is not None:
        probs = _prever_multirrotulo(image_path, Path(pasta_multirrotulo),
                                     "multilabel", device_name)
        relatorio["achados"] = {
            c: {"probabilidade": p, "presente": p >= limiar_achado}
            for c, p in probs.items()
        }

    if pasta_localizacao is not None:
        probs = _prever_multirrotulo(image_path, Path(pasta_localizacao),
                                     "localizacao", device_name)
        horas = {c: p for c, p in probs.items() if c.endswith("h")}
        auxiliares = {c: p for c, p in probs.items() if not c.endswith("h")}
        relatorio["localizacao"] = {
            "horas_presentes": [h for h, p in horas.items() if p >= limiar_achado],
            "horas_probabilidade": horas,
            "multiplos_quadrantes": auxiliares.get("multiplos_quadrantes", 0.0) >= limiar_achado,
            "lesao_extensa": auxiliares.get("lesao_extensa", 0.0) >= limiar_achado,
        }

    print(json.dumps(relatorio, indent=2, ensure_ascii=False, default=_json_default))
    return relatorio
