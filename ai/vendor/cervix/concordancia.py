"""Validação cruzada localização<->XAI.

Dois modelos treinados separadamente respondem "onde está a lesão" por
caminhos que não se tocam:

  - o de LOCALIZAÇÃO aprendeu a hora do mostrador a partir dos rótulos da
    planilha, e nunca viu um mapa de calor;
  - o BINÁRIO só aprendeu "grave / não grave", e o Grad-CAM dele revela onde
    ele olhou — sem que nenhum rótulo de posição tenha entrado nesse treino.

Se os dois apontam para a mesma hora, é evidência independente de que ambos
se apoiam em tecido de verdade, e não em atalho de enquadramento; onde
divergem, ao menos um está errado, e o caso vale inspeção manual. É um
terceiro eixo de validação, ao lado do ranking de fidelidade (ROAD +
Occlusion) e da própria tabela cruzada.

A leitura honesta desta métrica depende de duas ressalvas, ambas materiais:
o centro do mostrador é o centroide da ROI e não o óstio (ver
`cervix_xai/relogio.py`), e a concordância só faz sentido onde existe lesão
— num colo normal não há hora certa para o mapa apontar. Por isso o resumo
separa positivos de negativos em vez de dar um número só.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from cervix_xai.cam import compute_cam
from cervix_xai.config import XAIConfig
from cervix_xai.relogio import (HORAS, concordancia, concordancia_aleatoria,
                                perfil_horario)
from cervix_xai.roi import resolve_roi, roi_leakage
from cervix_xai.torch_utils import base_module, free_cuda, predict_probability

from .config import DEFAULT_DATA_DIR, DEFAULT_MANIFEST, DEFAULT_OUTPUT_DIR
from .data.dataset import load_manifest
from .data.transforms import build_transforms
from .inference import load_checkpoint_model, probabilidades_multirrotulo
from .tabela_cruzada import _carregar_multirrotulo
from .utils import ensure_dir, write_json

#: Nomes dos critérios de setor COMO GRAVADOS no checkpoint de localização:
#: 'Q1'..'Q4' (quadrantes), sem o prefixo `loc_` (esse é
#: acrescentado só na saída, por `tabela_cruzada` e pelo CSV daqui).
#: Coincidem com `HORAS` e na mesma ordem, então o perfil do XAI e o do
#: modelo são comparáveis posição a posição, sem tradução no meio.
#:
#: EXIGE que o checkpoint de localização tenha sido treinado na mesma
#: granularidade (quadrantes). Um checkpoint da geração antiga (12 horas)
#: não tem os critérios 'Q1'..'Q4' e falha com mensagem clara em
#: `_indices_dos_setores`, em vez de comparar setores que não correspondem.
_COLUNAS_HORA = HORAS


def _indices_dos_setores(criterios_do_checkpoint: list[str]) -> list[int]:
    """Posição de cada setor de `_COLUNAS_HORA` dentro do checkpoint.

    Falha cedo e com contexto quando o checkpoint foi treinado noutra
    granularidade (ex.: 12 horas) — sem isto, `.index()` levantaria um
    `ValueError` genérico sem dizer o que fazer a respeito.
    """
    faltando = [c for c in _COLUNAS_HORA if c not in criterios_do_checkpoint]
    if faltando:
        raise ValueError(
            f"O checkpoint de localização não tem os critérios {faltando} — "
            f"ele tem {criterios_do_checkpoint}. Provavelmente foi treinado "
            f"noutra granularidade (12 horas em vez de quadrantes, ou "
            f"vice-versa). Refaça o treino de localização com a mesma "
            f"granularidade desta comparação.")
    return [criterios_do_checkpoint.index(c) for c in _COLUNAS_HORA]


def _probabilidades_localizacao(
    pasta_treino: Path,
    caminhos: list[Path],
    device_name: str = "auto",
) -> dict[str, np.ndarray]:
    """caminho da imagem -> vetor de probabilidades por quadrante, na ordem
    de `HORAS`.

    Por IMAGEM, não por caso: o mapa de calor é de uma imagem específica, e
    agregar o caso antes de comparar perderia justamente a variação que a
    concordância mede.

    Usa o checkpoint ótimo de cada hora quando o treino registrou um
    (`checkpoints_por_criterio`); treinos anteriores a esse recurso caem no
    checkpoint conjunto, como em `tabela_cruzada`.

    EXCETO quando as horas formam um GRUPO SOFTMAX. Aí o checkpoint por
    critério é inutilizável aqui: cada hora viria de uma rede diferente, os
    12 números não somariam 1 e a escala relativa entre eles seria
    arbitrária — deixa de ser distribuição, e comparar o pico disso com o
    do Grad-CAM não mede nada. Medido: com os 12 checkpoints separados o
    pico caía em 12h em 54% das imagens e só 6 horas apareciam, contra
    10 de 12 horas do mesmo modelo lido junto. Softmax exige UM modelo.
    """
    resumo_path = pasta_treino / "localizacao_summary.json"
    resumo = (json.loads(resumo_path.read_text(encoding="utf-8"))
              if resumo_path.exists() else None)
    por_criterio = (resumo or {}).get("checkpoints_por_criterio")
    if (resumo or {}).get("criterios_softmax"):
        por_criterio = None

    saida: dict[str, np.ndarray] = {
        str(c): np.zeros(len(_COLUNAS_HORA), dtype=np.float32) for c in caminhos}

    if por_criterio:
        for i, coluna in enumerate(_COLUNAS_HORA):
            modelo, ckpt, device = _carregar_multirrotulo(
                por_criterio[coluna], device_name)
            criterios_ckpt = list(ckpt["criterios"])
            if coluna not in criterios_ckpt:
                raise ValueError(
                    f"Checkpoint de '{coluna}' não tem esse critério — ele "
                    f"tem {criterios_ckpt}. Granularidade incompatível "
                    f"(quadrantes vs. 12 horas)?")
            idx = criterios_ckpt.index(coluna)
            transform = build_transforms(int(ckpt["image_size"]))["eval"]
            with torch.no_grad():
                for caminho in caminhos:
                    with Image.open(caminho) as img:
                        tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
                    saida[str(caminho)][i] = float(
                        probabilidades_multirrotulo(modelo(tensor)[0], ckpt)[idx].item())
            del modelo
            free_cuda()
        return saida

    modelo, ckpt, device = _carregar_multirrotulo(
        pasta_treino / "localizacao_model.pt", device_name)
    indices = _indices_dos_setores(list(ckpt["criterios"]))
    transform = build_transforms(int(ckpt["image_size"]))["eval"]
    with torch.no_grad():
        for caminho in caminhos:
            with Image.open(caminho) as img:
                tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
            probs = probabilidades_multirrotulo(modelo(tensor)[0], ckpt).cpu().numpy()
            saida[str(caminho)] = probs[indices].astype(np.float32)
    del modelo
    free_cuda()
    return saida


def _resumir(frame: pd.DataFrame) -> dict[str, float]:
    """Médias das métricas de concordância de um subconjunto de linhas."""
    if frame.empty:
        return {}
    return {
        "n": int(len(frame)),
        "pico_igual": float(frame["pico_igual"].mean()),
        "pico_proximo": float(frame["pico_proximo"].mean()),
        "distancia_pico": float(frame["distancia_pico"].mean()),
        "r_pearson": float(frame["r_pearson"].mean(skipna=True)),
        "cosseno": float(frame["cosseno"].mean(skipna=True)),
    }


def avaliar_concordancia(
    checkpoint_binario: str | Path,
    pasta_localizacao: str | Path,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    image_root: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    split: str = "test",
    metodo: str = "gradcam",
    limiar: float = 0.5,
    device_name: str = "auto",
) -> pd.DataFrame:
    """Uma linha por IMAGEM: perfil do Grad-CAM x perfil do modelo de
    localização, e as métricas de concordância entre os dois.
    """
    manifesto = load_manifest(manifest_path)
    frame = manifesto if split == "all" else manifesto[manifesto["split"] == split]
    if frame.empty:
        raise ValueError(f"Split '{split}' vazio em {manifest_path}")

    image_root = Path(image_root)
    linhas_manifesto = [
        (str(r["patient_id"]), int(r["target"]), image_root / r["image_path"])
        for _, r in frame.iterrows()
    ]
    caminhos = [c for _, _, c in linhas_manifesto]

    print(f"Concordância localização<->XAI | split '{split}' | "
          f"{len(caminhos)} imagens | método {metodo}")

    print("  Prevendo horas com o modelo de localização...")
    probs_loc = _probabilidades_localizacao(
        Path(pasta_localizacao), caminhos, device_name)

    print("  Carregando checkpoint binário...")
    modelo, ckpt, device = load_checkpoint_model(checkpoint_binario, device_name)
    arquitetura = ckpt["architecture"]
    image_size = int(ckpt["image_size"])
    transform = build_transforms(image_size)["eval"]
    cfg = XAIConfig()
    base = base_module(modelo)

    registros: list[dict] = []
    for i, (pid, alvo, caminho) in enumerate(linhas_manifesto, start=1):
        if i % 25 == 0 or i == len(linhas_manifesto):
            print(f"    {i}/{len(linhas_manifesto)} imagens")

        with Image.open(caminho) as img:
            imagem_rgb = np.asarray(img.convert("RGB"))
        altura, largura = imagem_rgb.shape[:2]
        tensor = transform(Image.fromarray(imagem_rgb)).unsqueeze(0).to(device)

        prob = predict_probability(base, tensor)
        # A direção do CAM acompanha a PREDIÇÃO, como em `explain_image`: num
        # falso negativo interessa a evidência que levou ao "negativo".
        mapa = compute_cam(base, arquitetura, tensor, method=metodo,
                           positive=bool(prob >= limiar), config=cfg)
        mapa = cv2.resize(mapa, (largura, altura))
        free_cuda(tensor)

        roi, origem_roi = resolve_roi(imagem_rgb, None, margin=cfg.roi_margin,
                                      hue_tolerance=cfg.roi_hue_tolerance)
        perfil_xai = perfil_horario(mapa, roi)
        perfil_modelo = probs_loc[str(caminho)]

        registro = {
            "patient_id": pid,
            "image_path": str(Path(caminho).relative_to(image_root)),
            "target": alvo,
            "prob_binaria": float(prob),
            "roi_origem": origem_roi,
            "vazamento_roi": float(roi_leakage(mapa, roi)),
        }
        registro.update(concordancia(perfil_xai, perfil_modelo))
        for j, hora in enumerate(HORAS):
            registro[f"xai_{hora}"] = float(perfil_xai[j])
            registro[f"loc_{hora}"] = float(perfil_modelo[j])
        registros.append(registro)

    tabela = pd.DataFrame(registros)

    output_dir = ensure_dir(output_dir)
    csv_path = output_dir / f"concordancia_{split}.csv"
    tabela.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"\nTabela: {csv_path}  ({len(tabela)} imagens)")

    aleatorio = concordancia_aleatoria()
    resumo = {
        "split": split,
        "metodo": metodo,
        "n_imagens": int(len(tabela)),
        "linha_de_base_aleatoria": aleatorio,
        "positivos": _resumir(tabela[tabela["target"] == 1]),
        "negativos": _resumir(tabela[tabela["target"] == 0]),
        "todos": _resumir(tabela),
    }

    print("\nConcordância entre o pico do Grad-CAM e o do modelo de localização:")
    print(f"  {'grupo':<12}{'n':>5}{'pico igual':>12}{'±1 setor':>9}"
          f"{'dist. média':>13}{'r Pearson':>11}{'cosseno':>10}")
    for nome in ("positivos", "negativos", "todos"):
        r = resumo[nome]
        if not r:
            continue
        print(f"  {nome:<12}{r['n']:>5}{r['pico_igual']:>11.1%}"
              f"{r['pico_proximo']:>9.1%}{r['distancia_pico']:>13.2f}"
              f"{r['r_pearson']:>+11.3f}{r['cosseno']:>+10.3f}")
    print(f"  {'acaso':<12}{'—':>5}{aleatorio['pico_igual']:>11.1%}"
          f"{aleatorio['pico_proximo']:>9.1%}{aleatorio['distancia_pico']:>13.2f}")
    print("\n  Só supera o acaso se 'pico igual' > "
          f"{aleatorio['pico_igual']:.1%} e '±1 setor' > "
          f"{aleatorio['pico_proximo']:.1%}.")
    print("  A concordância em NEGATIVOS não deve ser lida como acerto: num "
          "colo\n  sem lesão não há hora certa para o mapa apontar.")

    resumo_path = output_dir / f"concordancia_{split}_resumo.json"
    write_json(resumo_path, resumo)
    print(f"\nResumo: {resumo_path}")
    return tabela
