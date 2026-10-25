"""Anotação manual da ROI: elipse do campo cervical, uma por imagem.

Existe porque a heurística automática (`cervix_xai.roi.estimate_cervix_roi`)
é suspeita em 86% das 293 imagens do acervo — a mediana da máscara cobre
71,6% do quadro, engolindo espéculo e paredes vaginais. E TUDO que é
geométrico neste projeto se apoia nela: o centro do mostrador, o raio, o
setor do box prompt, o perfil horário do Grad-CAM. ROI errada não produz
erro visível em número nenhum, só resultado sem sentido.

Delimitar o disco cervical é tarefa rápida e de baixa ambiguidade — uma
elipse por imagem — ao contrário da margem acetobranca, que é difusa e em
que colposcopistas experientes divergem. É o passo manual de menor custo e
maior retorno do pipeline.

As máscaras são gravadas no formato que `cervix_xai.roi.find_roi_mask_for`
já lê: PNG em tons de cinza, mesmo nome-base da imagem, >127 = tecido.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

#: Sufixos que `find_roi_mask_for` procura, na ordem em que ele procura.
#: Gravamos PNG por ser sem perdas — JPEG borraria a borda binária.
SUFIXO = ".png"


def elipse_para_mascara(
    shape: tuple[int, int],
    centro_x: float, centro_y: float,
    raio_x: float, raio_y: float,
    angulo: float = 0.0,
) -> np.ndarray:
    """Máscara booleana da elipse, no tamanho da imagem."""
    altura, largura = shape
    mascara = np.zeros((altura, largura), np.uint8)
    cv2.ellipse(mascara,
                (int(round(centro_x)), int(round(centro_y))),
                (max(1, int(round(raio_x))), max(1, int(round(raio_y)))),
                float(angulo), 0, 360, 1, -1)
    return mascara.astype(bool)


def elipse_da_heuristica(roi: np.ndarray) -> dict[str, float] | None:
    """Elipse que melhor cobre a máscara automática — ponto de PARTIDA.

    Serve para o anotador ajustar em vez de desenhar do zero. Mesmo quando a
    heurística erra, ela costuma errar por excesso (inclui espéculo), então
    encolher uma elipse pré-posta é mais rápido que criar uma.

    Usa `fitEllipse` no maior contorno quando há pontos suficientes; cai na
    caixa delimitadora quando não há.
    """
    mascara = np.asarray(roi, dtype=np.uint8)
    if not mascara.any():
        return None

    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    maior = max(contornos, key=cv2.contourArea)

    if len(maior) >= 5:
        (cx, cy), (eixo_a, eixo_b), angulo = cv2.fitEllipse(maior)
        return {"centro_x": float(cx), "centro_y": float(cy),
                "raio_x": float(eixo_a) / 2.0, "raio_y": float(eixo_b) / 2.0,
                "angulo": float(angulo)}

    x, y, w, h = cv2.boundingRect(maior)
    return {"centro_x": x + w / 2.0, "centro_y": y + h / 2.0,
            "raio_x": w / 2.0, "raio_y": h / 2.0, "angulo": 0.0}


def elipse_de_dois_cantos(
    x0: float, y0: float, x1: float, y1: float, raio_minimo: float = 3.0,
) -> dict[str, float] | None:
    """Elipse inscrita na caixa definida por dois cantos opostos.

    Fora da tela para poder ser testada sem navegador: é a única conta da
    interação de anotar, e errá-la desloca todas as máscaras sem que nada
    acuse.

    Devolve None quando os cantos estão perto demais — clique duplo acidental
    ou desistência não devem virar uma elipse degenerada.
    """
    raio_x, raio_y = abs(x1 - x0) / 2.0, abs(y1 - y0) / 2.0
    if raio_x < raio_minimo or raio_y < raio_minimo:
        return None
    return {"centro_x": (x0 + x1) / 2.0, "centro_y": (y0 + y1) / 2.0,
            "raio_x": raio_x, "raio_y": raio_y, "angulo": 0.0}


#: Quantos pontos de controle um contorno ganha por padrão. 24 foi escolhido
#: por caber o colo: menos que ~16 não acompanha as reentrâncias do orifício e
#: das pregas; muito mais vira trabalho manual sem ganho, porque a borda entre
#: dois pontos vizinhos já fica menor que a incerteza de onde o colo termina.
N_PONTOS_PADRAO = 24


def _catmull_rom_fechado(pontos: np.ndarray, por_segmento: int = 12) -> np.ndarray:
    """Curva suave FECHADA passando por todos os pontos.

    Catmull-Rom interpola (a curva passa exatamente pelos pontos, ao
    contrário de B-spline), que é o que se espera ao arrastar um ponto para
    cima da borda do colo: ele fica onde foi posto.

    Esta função é gêmea de `catmullRom` em `cervix_gui/editor_roi.py`. As
    duas TÊM de concordar — o navegador desenha com uma e a máscara é
    rasterizada com a outra, e qualquer divergência grava um recorte
    diferente do que se viu na tela. A conversão para Bézier cúbica usa o
    fator 1/6 canônico nos dois lados.
    """
    n = len(pontos)
    if n < 3:
        return pontos.astype(np.float32)

    saida = []
    for i in range(n):
        p0 = pontos[(i - 1) % n]
        p1 = pontos[i]
        p2 = pontos[(i + 1) % n]
        p3 = pontos[(i + 2) % n]
        c1 = p1 + (p2 - p0) / 6.0
        c2 = p2 - (p3 - p1) / 6.0
        for k in range(por_segmento):
            t = k / por_segmento
            u = 1.0 - t
            saida.append(u**3 * p1 + 3 * u**2 * t * c1
                         + 3 * u * t**2 * c2 + t**3 * p2)
    return np.asarray(saida, dtype=np.float32)


def pontos_de_elipse(centro_x: float, centro_y: float, raio_x: float,
                     raio_y: float, angulo: float = 0.0,
                     n: int = N_PONTOS_PADRAO) -> list[list[float]]:
    """Pontos de controle igualmente espaçados sobre uma elipse."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = raio_x * np.cos(t), raio_y * np.sin(t)
    rad = np.radians(angulo)
    return [[float(centro_x + px * np.cos(rad) - py * np.sin(rad)),
             float(centro_y + px * np.sin(rad) + py * np.cos(rad))]
            for px, py in zip(x, y)]


def pontos_de_mascara(mascara: np.ndarray,
                      n: int = N_PONTOS_PADRAO) -> list[list[float]] | None:
    """Pontos de controle sobre o CONTORNO REAL de uma máscara.

    É o que permite partir da borda que o SAM encontrou em vez da elipse
    ajustada a ela: a elipse joga fora justamente a informação de forma que
    se quer aproveitar. Reamostra o contorno em `n` pontos de perímetro
    igualmente espaçado, para que os pontos fiquem distribuídos em vez de se
    acumularem onde o contorno tem mais vértices.
    """
    bruto = np.asarray(mascara, dtype=np.uint8)
    if not bruto.any():
        return None
    contornos, _ = cv2.findContours(bruto, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contornos:
        return None

    contorno = max(contornos, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    if len(contorno) < n:
        return [[float(x), float(y)] for x, y in contorno]

    # Comprimento de arco acumulado -> amostragem por perímetro, não por
    # índice de vértice.
    passos = np.linalg.norm(np.diff(np.vstack([contorno, contorno[:1]]), axis=0), axis=1)
    acumulado = np.concatenate([[0.0], np.cumsum(passos)])
    alvos = np.linspace(0, acumulado[-1], n, endpoint=False)
    indices = np.searchsorted(acumulado, alvos, side="right") - 1
    return [[float(contorno[i % len(contorno)][0]),
             float(contorno[i % len(contorno)][1])] for i in indices]


def mascara_de_pontos(shape: tuple[int, int],
                      pontos: list[list[float]],
                      suavizar: bool = True) -> np.ndarray:
    """Máscara preenchida pela curva fechada que passa pelos pontos."""
    altura, largura = shape
    mascara = np.zeros((altura, largura), np.uint8)
    p = np.asarray(pontos, dtype=np.float32)
    if len(p) < 3:
        return mascara.astype(bool)
    curva = _catmull_rom_fechado(p) if suavizar else p
    cv2.fillPoly(mascara, [np.round(curva).astype(np.int32)], 1)
    return mascara.astype(bool)


def salvar_pontos(roi_dir: str | Path, image_path: str | Path,
                  shape: tuple[int, int], pontos: list[list[float]],
                  suavizar: bool = True) -> Path:
    """Rasteriza o contorno no tamanho original da imagem e grava."""
    return salvar_mascara(roi_dir, image_path,
                          mascara_de_pontos(shape, pontos, suavizar))


def caminho_mascara(roi_dir: str | Path, image_path: str | Path) -> Path:
    """Onde a máscara desta imagem é gravada/procurada."""
    return Path(roi_dir) / f"{Path(image_path).stem}{SUFIXO}"


def salvar_mascara(roi_dir: str | Path, image_path: str | Path,
                   mascara: np.ndarray) -> Path:
    """Grava a máscara booleana como PNG 0/255."""
    destino = caminho_mascara(roi_dir, image_path)
    destino.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destino), np.asarray(mascara, bool).astype(np.uint8) * 255):
        raise RuntimeError(f"Falha ao gravar máscara: {destino}")
    return destino


def salvar_elipse(
    roi_dir: str | Path, image_path: str | Path, shape: tuple[int, int],
    centro_x: float, centro_y: float, raio_x: float, raio_y: float,
    angulo: float = 0.0,
) -> Path:
    """Rasteriza a elipse no tamanho ORIGINAL da imagem e grava.

    O navegador mostra a imagem redimensionada; as coordenadas precisam
    chegar aqui já convertidas para pixels do original, senão a máscara sai
    deslocada em relação à foto que alimenta o resto do pipeline.
    """
    mascara = elipse_para_mascara(shape, centro_x, centro_y, raio_x, raio_y, angulo)
    return salvar_mascara(roi_dir, image_path, mascara)


def progresso(image_paths: list[str], roi_dir: str | Path) -> dict:
    """Quantas imagens já têm máscara, e quais faltam."""
    roi_dir = Path(roi_dir)
    feitas, faltando = [], []
    for caminho in image_paths:
        (feitas if caminho_mascara(roi_dir, caminho).exists() else faltando).append(caminho)
    return {"total": len(image_paths), "feitas": len(feitas),
            "faltando": faltando, "lista_feitas": feitas}
