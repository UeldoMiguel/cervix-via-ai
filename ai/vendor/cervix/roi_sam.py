"""Gera as máscaras de ROI do acervo com SAM zero-shot, em lote.

Grava no MESMO formato e na mesma pasta que a tela de anotação manual usa, de
propósito: o SAM produz o rascunho das 293, e a tela vira revisão e correção
do que ele errou, em vez de trabalho braçal integral. Uma máscara já existente
não é sobrescrita sem `--sobrescrever` — anotação humana revisada não pode ser
apagada por uma passada automática.

Cada máscara sai convertida para ELIPSE ajustada, não a máscara livre do SAM:
é o formato que a tela edita com quatro alças. Borda recortada de máscara
livre ninguém corrige a mão, e o colo é aproximadamente elíptico de qualquer
modo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from cervix_xai.roi_auto import segmentar_colo
from cervix_xai.sam_roi import carregar_sam, elipse_ajustada

from .config import DEFAULT_DATA_DIR, DEFAULT_MANIFEST, ROI_AUTO_DIR
from .data.dataset import load_manifest
from .roi_anotacao import caminho_mascara, elipse_para_mascara, salvar_mascara
from .utils import write_json

#: Checkpoint padrão — ViT-B basta para a ROI (alvo de alto contraste) e cabe
#: folgado numa GPU de 6 GB, ao lado de outros processos.
CHECKPOINT_PADRAO = Path("modelos_sam/sam_vit_b_01ec64.pth")


def gerar_roi_sam(
    roi_dir: str | Path = ROI_AUTO_DIR,
    checkpoint: str | Path = CHECKPOINT_PADRAO,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    image_root: str | Path = DEFAULT_DATA_DIR,
    tipo: str = "vit_b",
    device: str = "auto",
    sobrescrever: bool = False,
    como_elipse: bool = False,
) -> dict:
    """Uma máscara de ROI por imagem do manifesto."""
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint do SAM não encontrado: {checkpoint}\n"
            "Baixe com: curl -L -o modelos_sam/sam_vit_b_01ec64.pth "
            "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth")

    manifesto = load_manifest(manifest_path)
    imagens = list(dict.fromkeys(manifesto["image_path"].tolist()))
    image_root, roi_dir = Path(image_root), Path(roi_dir)
    roi_dir.mkdir(parents=True, exist_ok=True)

    print(f"SAM ({tipo}) para ROI | {len(imagens)} imagens -> {roi_dir}")
    preditor = carregar_sam(checkpoint, tipo, device)

    registros, n_plausivel, n_pulado = [], 0, 0
    for i, caminho in enumerate(imagens, start=1):
        if i % 25 == 0 or i == len(imagens):
            print(f"  {i}/{len(imagens)}")

        destino = caminho_mascara(roi_dir, caminho)
        if destino.exists() and not sobrescrever:
            n_pulado += 1
            continue

        with Image.open(image_root / caminho) as img:
            imagem = np.asarray(img.convert("RGB"))
        saida = segmentar_colo(preditor, imagem)
        mascara, qualidade = saida["mascara"], saida["qualidade"]

        elipse = elipse_ajustada(mascara) if como_elipse else None
        if elipse:
            mascara = elipse_para_mascara(
                imagem.shape[:2], elipse["centro_x"], elipse["centro_y"],
                elipse["raio_x"], elipse["raio_y"], elipse["angulo"])

        salvar_mascara(roi_dir, caminho, mascara)
        n_plausivel += int(qualidade["plausivel"])
        registros.append({"image_path": caminho, "qualidade": qualidade,
                          "elipse": elipse})

    resumo = {
        "roi_dir": str(roi_dir), "checkpoint": str(checkpoint), "tipo": tipo,
        "n_imagens": len(imagens), "n_geradas": len(registros),
        "n_puladas_ja_existentes": n_pulado,
        "n_plausiveis": n_plausivel,
        "registros": registros,
    }
    caminho_resumo = roi_dir / "_sam_resumo.json"
    write_json(caminho_resumo, resumo)

    print(f"\n  geradas ................ {len(registros)}")
    if n_pulado:
        print(f"  puladas (já existiam) .. {n_pulado}")
    if registros:
        print(f"  plausíveis ............. {n_plausivel}/{len(registros)} "
              f"({n_plausivel / len(registros):.0%})")
        print("\n  As NÃO plausíveis estão listadas no resumo — revise-as na tela")
        print("  'Anotação de ROI'. O SAM não sabe o que é um colo: quando o")
        print("  enquadramento foge do típico, ele segmenta o que está no centro.")
    print(f"\nResumo: {caminho_resumo}")
    return resumo
