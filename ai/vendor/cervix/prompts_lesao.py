"""Gera os box prompts setoriais do acervo e um painel visual para conferi-los.

Orquestra `cervix_xai.prompts` sobre o manifesto: para cada imagem com posição
anotada, estima a ROI, converte horas + "% of cervix" em caixas, grava tudo num
JSON e desenha painéis de conferência.

A conferência VISUAL é o ponto. A caixa sai de uma anotação clínica setorial
("lesão de 07h a 09h, 25-50% do colo"), e se ela cai fora do tecido ou aponta
para o lado errado do colo, isso aparece na hora numa figura e não aparece
nenhum pouco num número agregado. Só depois de olhar é que faz sentido decidir
sobre MedSAM ou SAM-HQ.

Imagens "All around" (as 12 horas) entram no JSON mas são marcadas: a caixa
delas é o colo inteiro, o que não restringe nada e não serve de prompt útil.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import cv2

from cervix_xai.prompts import boxes_setoriais, mascara_setor
from cervix_xai.relogio import centro_do_relogio
from cervix_xai.roi import find_roi_mask_for, resolve_roi

from .config import DEFAULT_DATA_DIR, DEFAULT_MANIFEST, DEFAULT_META_XLSX, DEFAULT_OUTPUT_DIR
from .data.dataset import load_manifest
from .data.localizacao import attach_localizacao_labels
from .utils import ensure_dir, write_json

_HORAS = [f"loc_{h:02d}h" for h in range(1, 13)]


def _horas_do_caso(linha) -> set[int] | None:
    """Horas anotadas de uma linha do manifesto; None se não observadas."""
    valores = [linha.get(c) for c in _HORAS]
    # As colunas de hora são Int64 anulável do pandas: o ausente é pd.NA, que
    # não é float e não responde a np.isnan — só pd.isna cobre os dois casos.
    if any(v is None or pd.isna(v) for v in valores):
        return None
    return {i + 1 for i, v in enumerate(valores) if int(v) == 1}


def qualidade_roi(roi: np.ndarray) -> dict:
    """Sinaliza ROI provavelmente errada — a caixa inteira depende dela.

    Toda a geometria (centro do mostrador, raio, setor) se apoia na ROI. Se
    ela engoliu espéculo e parede vaginal, o centroide sai do colo e o setor
    aponta para o lugar errado, sem que nada no JSON denuncie isso. Medido no
    acervo IARC com a heurística automática: 86% das 293 imagens acionam ao
    menos um destes sinais, e a mediana da ROI cobre 71,6% do quadro — muito
    para um colo, que é um disco no meio do campo.

    Os limiares vêm dessa medição, não de teoria:
      fração > 0,75  — disco cervical não ocupa três quartos do quadro;
      fração < 0,15  — sobrou um fragmento;
      solidez < 0,85 — colo é convexo; recorte picotado é artefato;
      centro fora da faixa vertical central — âncora do relógio deslocada.
    """
    altura, largura = roi.shape
    fracao = float(roi.sum()) / float(altura * largura)

    contornos, _ = cv2.findContours(roi.astype(np.uint8), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    solidez = float("nan")
    if contornos:
        maior = max(contornos, key=cv2.contourArea)
        casco = cv2.contourArea(cv2.convexHull(maior))
        if casco > 0:
            solidez = float(cv2.contourArea(maior) / casco)

    centro = centro_do_relogio(roi)
    desvio = abs(centro[0] / altura - 0.5)

    motivos = []
    if fracao > 0.75:
        motivos.append("roi_grande_demais")
    if fracao < 0.15:
        motivos.append("roi_pequena_demais")
    if np.isfinite(solidez) and solidez < 0.85:
        motivos.append("recorte_irregular")
    if desvio > 0.22:
        motivos.append("centro_deslocado")
    return {"fracao_quadro": fracao, "solidez": solidez,
            "desvio_centro": float(desvio), "suspeita": motivos}


def _desenhar_relogio(ax, centro, raio) -> None:
    """Marcas de hora — sem elas não dá para julgar se o setor está certo."""
    for h in range(1, 13):
        ang = (h % 12) * (2 * np.pi / 12)
        y = centro[0] - np.cos(ang) * raio * 1.06
        x = centro[1] + np.sin(ang) * raio * 1.06
        ax.text(x, y, f"{h}", color="white", fontsize=7, ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.12", fc="black", alpha=0.55, lw=0))
        ax.plot([centro[1], centro[1] + np.sin(ang) * raio],
                [centro[0], centro[0] - np.cos(ang) * raio],
                color="white", lw=0.35, alpha=0.30)


def _painel(imagem, roi, caixas, horas, extensao, titulo, destino: Path) -> None:
    centro = centro_do_relogio(roi)
    raio = caixas[0]["raio_roi"] if caixas else 0.0

    fig, eixos = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for ax in eixos:
        ax.axis("off")

    eixos[0].imshow(imagem)
    eixos[0].set_title("Original", fontsize=10)

    eixos[1].imshow(imagem)
    sombra = np.zeros((*roi.shape, 4))
    sombra[~roi] = (0, 0, 0, 0.55)
    eixos[1].imshow(sombra)
    if raio:
        _desenhar_relogio(eixos[1], centro, raio)
        eixos[1].plot(centro[1], centro[0], "+", color="white", ms=9, mew=1.6)
    eixos[1].set_title("ROI + mostrador (centro = centroide)", fontsize=10)

    eixos[2].imshow(imagem)
    setor_total = np.zeros(roi.shape, bool)
    for c in caixas:
        setor_total |= (mascara_setor(roi.shape, centro, c["horas"], c["raio_lesao"]) & roi)
    realce = np.zeros((*roi.shape, 4))
    realce[setor_total] = (1.0, 0.85, 0.0, 0.35)
    eixos[2].imshow(realce)
    for c in caixas:
        x0, y0, x1, y1 = c["box"]
        eixos[2].add_patch(patches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0, fill=False, color="#00E5FF", lw=2.0))
        eixos[2].text(x0, max(y0 - 5, 8),
                      f"{c['horas'][0]:02d}-{c['horas'][-1]:02d}h",
                      color="#00E5FF", fontsize=8, weight="bold")
    eixos[2].set_title(f"Setor anotado + box prompt ({len(caixas)})", fontsize=10)

    extenso = extensao if isinstance(extensao, str) else "sem extensão"
    fig.suptitle(f"{titulo}   |   horas {sorted(horas)}   |   {extenso}", fontsize=10)
    fig.tight_layout()
    fig.savefig(destino, dpi=130, bbox_inches="tight")
    plt.close(fig)


def gerar_boxes(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    meta_xlsx: str | Path = DEFAULT_META_XLSX,
    image_root: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    split: str = "all",
    roi_dir: str | Path | None = None,
    margem: float = 0.05,
    n_painéis: int = 12,
    seed: int = 42,
) -> dict:
    """Box prompts de todo o acervo + `n_painéis` figuras de conferência."""
    manifesto = attach_localizacao_labels(load_manifest(manifest_path), meta_xlsx)

    # `attach_localizacao_labels` devolve só as 14 colunas de rótulo — a
    # extensão ("% of cervix") não vem junto e precisa ser buscada à parte,
    # senão toda caixa sairia com o raio permissivo (ROI inteira).
    coluna_extensao = "% of cervix"
    bruto = pd.read_excel(meta_xlsx, header=1)[["Case Number", coluna_extensao]]
    manifesto = manifesto.merge(
        bruto.rename(columns={"Case Number": "case_number"}),
        on="case_number", how="left")
    tem_extensao = coluna_extensao in manifesto.columns

    if split != "all":
        manifesto = manifesto[manifesto["split"] == split]
    if manifesto.empty:
        raise ValueError(f"Split '{split}' vazio")

    image_root = Path(image_root)
    output_dir = ensure_dir(output_dir)
    dir_painéis = ensure_dir(output_dir / "paineis")

    registros: list[dict] = []
    sem_anotacao = 0
    print(f"Box prompts setoriais | {len(manifesto)} imagens")

    for i, (_, linha) in enumerate(manifesto.iterrows(), start=1):
        if i % 50 == 0 or i == len(manifesto):
            print(f"  {i}/{len(manifesto)}")
        horas = _horas_do_caso(linha)
        if not horas:
            sem_anotacao += 1
            continue

        caminho = image_root / linha["image_path"]
        with Image.open(caminho) as img:
            imagem = np.asarray(img.convert("RGB"))
        # Máscara manual quando existir: a heurística automática erra na
        # maioria das imagens deste acervo (ver `qualidade_roi`).
        roi, origem = resolve_roi(imagem, find_roi_mask_for(caminho, roi_dir))
        qualidade = qualidade_roi(roi)

        extensao = linha.get(coluna_extensao) if tem_extensao else None
        if extensao is not None and not isinstance(extensao, str):
            extensao = None
        caixas = boxes_setoriais(roi, horas, extensao, margem=margem)
        if not caixas:
            continue

        registros.append({
            "patient_id": str(linha["patient_id"]),
            "image_path": str(linha["image_path"]),
            "split": str(linha["split"]),
            "target": int(linha["target"]),
            "horas": sorted(horas),
            "extensao": extensao,
            "roi_origem": origem,
            "roi_qualidade": qualidade,
            # Prompt confiável = ROI sem suspeita E lesão delimitada. É o
            # subconjunto que se pode mandar para um segmentador sem revisar
            # a geometria antes.
            "prompt_confiavel": (not qualidade["suspeita"]) and len(horas) < 12,
            # "All around" produz caixa do colo inteiro: entra no JSON, mas
            # marcada, porque como prompt ela não restringe nada.
            "todo_o_colo": len(horas) == 12,
            "boxes": [{"horas": c["horas"], "box": list(c["box"]),
                       "box_justa": list(c["box_justa"]),
                       "area_setor_px": c["area_setor_px"]} for c in caixas],
        })

    caminho_json = output_dir / f"box_prompts_{split}.json"
    uteis = [r for r in registros if not r["todo_o_colo"]]
    confiaveis = [r for r in registros if r["prompt_confiavel"]]
    write_json(caminho_json, {
        "n_imagens": len(manifesto), "n_com_anotacao": len(registros),
        "n_sem_anotacao": sem_anotacao,
        "n_uteis_como_prompt": len(uteis),
        "n_prompt_confiavel": len(confiaveis),
        "margem": margem, "roi_dir": str(roi_dir) if roi_dir else None,
        "registros": registros,
    })

    # Painéis sorteados entre os ÚTEIS — conferir "All around" não informa
    # nada, a caixa é sempre o colo inteiro.
    rng = np.random.default_rng(seed)
    escolhidos = (rng.choice(len(uteis), size=min(n_painéis, len(uteis)), replace=False)
                  if uteis else [])
    # Metade dos painéis vai para casos COM suspeita de ROI: são esses que
    # precisam de olho humano, e sortear uniforme os deixaria sub-representados.
    suspeitos = [k for k, r in enumerate(uteis) if r["roi_qualidade"]["suspeita"]]
    if suspeitos and n_painéis >= 4:
        metade = n_painéis // 2
        sorteio = rng.choice(suspeitos, size=min(metade, len(suspeitos)), replace=False)
        escolhidos = list(dict.fromkeys(list(sorteio) + list(escolhidos)))[:n_painéis]
    for k in escolhidos:
        r = uteis[int(k)]
        with Image.open(image_root / r["image_path"]) as img:
            imagem = np.asarray(img.convert("RGB"))
        # A MESMA ROI usada para gerar a caixa — desenhar o painel com a
        # heurística enquanto o JSON saiu da máscara manual faria a figura de
        # conferência mostrar algo que não é o que está gravado.
        roi, _ = resolve_roi(imagem, find_roi_mask_for(image_root / r["image_path"], roi_dir))
        caixas = boxes_setoriais(roi, set(r["horas"]), r["extensao"], margem=margem)
        if caixas:
            _painel(imagem, roi, caixas, set(r["horas"]), r["extensao"],
                    f"{r['patient_id']} ({'alto grau' if r['target'] else 'baixo grau'})",
                    dir_painéis / f"{Path(r['image_path']).stem}.png")

    print(f"\n  com anotação de posição ....... {len(registros)}")
    print(f"  sem anotação (puladas) ........ {sem_anotacao}")
    print(f"  úteis como prompt (não 'todo') . {len(uteis)}")
    print(f"  COM ROI CONFIÁVEL .............. {len(confiaveis)}"
          f"   <- prontos para segmentador sem revisar geometria")
    print(f"\nJSON:    {caminho_json}")
    print(f"Painéis: {dir_painéis}  ({len(escolhidos)} figuras)")
    return {"json": str(caminho_json), "n_uteis": len(uteis)}
