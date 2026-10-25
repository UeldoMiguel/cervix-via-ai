"""SAM zero-shot para delimitar o campo cervical (a ROI).

Por que a ROI e não a lesão, sendo a lesão o alvo do projeto: o SAM segmenta
OBJETOS COM BORDA DEFINIDA, e é aí que ele é forte. O colo é um disco de alto
contraste no meio do campo — caso fácil. A margem acetobranca é difusa e de
baixo contraste — o caso mais difícil para ele, e onde colposcopistas
experientes já divergem entre si.

E a ROI é o gargalo real: a heurística de `roi.estimate_cervix_roi` é
suspeita em 86% das 293 imagens do acervo (mediana cobrindo 71,6% do quadro,
engolindo espéculo e paredes vaginais), e dela dependem o centro do
mostrador, o raio, o setor do box prompt e o perfil horário do Grad-CAM.
Resolver a ROI destrava tudo isso de uma vez; resolver a lesão primeiro não
destrava nada, porque o prompt da lesão sai da geometria da ROI.

    O SAM NÃO SABE O QUE É UM COLO. Ele devolve a região coerente sob o
    prompt. O prompt aqui é um ponto no centro do quadro, o que assume o
    enquadramento típico da colposcopia — colo centralizado. Quando esse
    pressuposto falha, ele segmenta o que estiver no centro (espéculo, parede)
    com a mesma confiança. Por isso `pontuar_mascara` existe e por isso a tela
    de anotação continua sendo a palavra final.

Requer `segment-anything` e um checkpoint (ViT-B basta e cabe em 6 GB).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

#: Fração do quadro que um colo plausivelmente ocupa. Os limites saem da
#: mesma medição que reprovou a heurística — abaixo disso é fragmento, acima
#: é campo inteiro em vez de colo.
FRACAO_MIN, FRACAO_MAX = 0.12, 0.75


def carregar_sam(checkpoint: str | Path, tipo: str = "vit_b", device: str = "auto"):
    """Devolve um `SamPredictor` pronto.

    Import tardio: o resto do projeto não deve quebrar por falta de uma
    dependência opcional que só esta função usa.
    """
    import torch
    from segment_anything import SamPredictor, sam_model_registry

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    modelo = sam_model_registry[tipo](checkpoint=str(checkpoint))
    modelo.to(device)
    return SamPredictor(modelo)


def pontuar_mascara(mascara: np.ndarray) -> dict:
    """Mede se a máscara PARECE um colo, sem saber se é.

    As três medidas são as mesmas que reprovaram a heurística automática, para
    que os dois caminhos sejam julgados pela mesma régua:
    fração do quadro, solidez (colo é convexo) e distância do centro.
    """
    altura, largura = mascara.shape
    fracao = float(mascara.sum()) / float(altura * largura)

    contornos, _ = cv2.findContours(mascara.astype(np.uint8), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    solidez = 0.0
    if contornos:
        maior = max(contornos, key=cv2.contourArea)
        casco = cv2.contourArea(cv2.convexHull(maior))
        if casco > 0:
            solidez = float(cv2.contourArea(maior) / casco)

    if mascara.any():
        linhas, colunas = np.nonzero(mascara)
        desvio = float(np.hypot(linhas.mean() / altura - 0.5,
                                colunas.mean() / largura - 0.5))
    else:
        desvio = 1.0

    plausivel = (FRACAO_MIN <= fracao <= FRACAO_MAX and solidez >= 0.88
                 and desvio <= 0.20)
    return {"fracao_quadro": fracao, "solidez": solidez, "desvio_centro": desvio,
            "plausivel": bool(plausivel)}


def segmentar_colo(predictor, imagem_rgb: np.ndarray) -> dict:
    """Máscara do colo a partir de pontos no centro, cantos negativos e caixa.

    A combinação dos três não é arbitrária — foi medida em 30 imagens do
    acervo, contando quantas máscaras saem plausíveis:

        só pontos positivos ................ 77%
        + cantos negativos ................. 73%
        + cantos negativos + caixa ......... 93%   <- esta

    Cada peça resolve um modo de falha:

    POSITIVOS em anel (centro + 4 a 18% do quadro): um ponto só costuma pegar
    um reflexo ou uma prega e devolver fragmento; o anel força a máscara a
    envolver o centro inteiro.

    CANTOS NEGATIVOS: em colposcopia os cantos são espéculo, parede em sombra
    ou borda preta do campo — quase nunca colo. Marcá-los como fora impede a
    resposta "a imagem inteira", que era a falha restante dos positivos.

    CAIXA central: fecha o caso em que o tecido preenche o quadro e nem os
    cantos negativos bastam. Sozinha ela pioraria (recorta colo que passa da
    borda), mas somada aos negativos é o que leva de 73% a 93%.

    Entre as candidatas escolhe pela PLAUSIBILIDADE, não pelo score do SAM: o
    score dele mede coerência da região, e a região mais coerente da imagem é
    com frequência o espéculo, que é liso e de borda dura.
    """
    altura, largura = imagem_rgb.shape[:2]
    cx, cy = largura / 2.0, altura / 2.0
    rx, ry = largura * 0.18, altura * 0.18

    pontos = [[cx, cy], [cx - rx, cy], [cx + rx, cy], [cx, cy - ry], [cx, cy + ry]]
    rotulos = [1] * len(pontos)
    for fx, fy in ((0.03, 0.03), (0.97, 0.03), (0.03, 0.97), (0.97, 0.97)):
        pontos.append([largura * fx, altura * fy])
        rotulos.append(0)
    caixa = np.array([largura * 0.08, altura * 0.05,
                      largura * 0.92, altura * 0.95], dtype=np.float32)

    predictor.set_image(imagem_rgb)
    mascaras, scores, _ = predictor.predict(
        point_coords=np.array(pontos, dtype=np.float32),
        point_labels=np.array(rotulos, dtype=np.int32),
        box=caixa, multimask_output=True)

    candidatas = []
    for mascara, score in zip(mascaras, scores):
        m = mascara.astype(bool)
        nota = pontuar_mascara(m)
        nota["score_sam"] = float(score)
        candidatas.append((m, nota))

    plausiveis = [c for c in candidatas if c[1]["plausivel"]]
    escolha = max(plausiveis or candidatas,
                  key=lambda c: (c[1]["plausivel"], c[1]["solidez"]))
    mascara, nota = escolha
    nota["n_candidatas"] = len(candidatas)
    nota["alguma_plausivel"] = bool(plausiveis)
    return {"mascara": mascara, "qualidade": nota}


def elipse_ajustada(mascara: np.ndarray) -> dict | None:
    """Elipse que cobre a máscara — o formato que a tela de anotação edita.

    Converter para elipse não é perda: o colo é aproximadamente elíptico, e
    uma elipse é o que o anotador consegue corrigir com quatro alças. Máscara
    livre do SAM teria bordas recortadas que ninguém ajusta a mão.
    """
    bruto = np.asarray(mascara, dtype=np.uint8)
    if not bruto.any():
        return None
    contornos, _ = cv2.findContours(bruto, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    maior = max(contornos, key=cv2.contourArea)
    if len(maior) < 5:
        x, y, w, h = cv2.boundingRect(maior)
        return {"centro_x": x + w / 2, "centro_y": y + h / 2,
                "raio_x": w / 2, "raio_y": h / 2, "angulo": 0.0}
    (cx, cy), (eixo_a, eixo_b), angulo = cv2.fitEllipse(maior)
    return {"centro_x": float(cx), "centro_y": float(cy),
            "raio_x": float(eixo_a) / 2, "raio_y": float(eixo_b) / 2,
            "angulo": float(angulo)}
