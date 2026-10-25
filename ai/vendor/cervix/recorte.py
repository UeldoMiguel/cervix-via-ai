"""Recorte da imagem pela caixa da ROI, antes de redimensionar.

Medido por sonda linear (EfficientNet-B4 com ImageNet, backbone congelado,
regressão logística sobre as 293 rotuladas, validação cruzada agrupada por
caso, varrendo a regularização):

    quadro cheio 300px .... 0,767      RECORTE DA ROI 384px ... 0,806
    quadro cheio 384px .... 0,776      RECORTE DA ROI 448px ... 0,800
    quadro cheio 448px .... 0,776
    quadro cheio 512px .... 0,778

Em 8 partições diferentes da validação cruzada o recorte ganhou nas 8, com
diferença média de +0,020 (faixa +0,004 a +0,037). O ganho médio honesto é
+0,020, não os +0,030 da partição única.

Para comparação, na mesma sonda: a diferença entre B3 e B4 é 0,003, entre
300px e 512px é 0,011, e entre o melhor e o pior conjunto de pesos de ImageNet
é 0,032. O recorte é a alavanca mais eficaz medida neste projeto, e é de graça
— as máscaras já existem em `outputs/roi_auto`.

O mecanismo é direto: no quadro cheio, boa parte dos 384x384 é gasta com
espéculo, moldura preta e o timestamp gravado. Recortando, esses pixels somem
e o colo recebe a resolução inteira.

    O QUE ISTO CUSTA. O recorte muda o REFERENCIAL DE COORDENADAS. Grad-CAM,
    vazamento fora da ROI e perfil horário passam a viver no quadro recortado,
    não no original. E a métrica de vazamento perde quase todo o sentido:
    depois do recorte a ROI ocupa quase o quadro inteiro, então "atenção fora
    da ROI" tende a zero por construção, não por mérito do modelo. Por isso o
    padrão continua sendo NÃO recortar: a comparação de XAI já feita continua
    válida, e quem ligar o recorte precisa refazer essa análise no novo
    referencial.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

#: Folga proporcional em volta da caixa. Um pouco de tecido peripérico ajuda o
#: modelo a situar a borda do colo, e protege de máscaras levemente apertadas
#: demais — mas a folga é somada ao PIXEL, então numa ROI que já toca a borda
#: do quadro ela simplesmente não tem para onde crescer.
MARGEM = 0.02

#: Abaixo disto a máscara é considerada quebrada e o recorte é ignorado. Uma
#: ROI minúscula recortada viraria um close num artefato, o que é pior que não
#: recortar.
FRACAO_MINIMA = 0.05


def caixa_da_roi(image_path: str | Path, roi_dir: str | Path,
                 forma: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Caixa (esquerda, topo, direita, base) da ROI, no tamanho da imagem.

    Devolve `None` quando não há máscara ou ela é pequena demais para ser
    crível — nesses casos o chamador usa o quadro inteiro, que é o
    comportamento antigo e nunca é catastrófico.
    """
    altura, largura = forma
    caminho = Path(roi_dir) / f"{Path(image_path).stem}.png"
    if not caminho.exists():
        return None

    bruto = cv2.imread(str(caminho), cv2.IMREAD_GRAYSCALE)
    if bruto is None:
        return None
    if bruto.shape[:2] != (altura, largura):
        bruto = cv2.resize(bruto, (largura, altura),
                           interpolation=cv2.INTER_NEAREST)

    mascara = bruto > 127
    if mascara.mean() < FRACAO_MINIMA:
        return None

    linhas, colunas = np.nonzero(mascara)
    folga_y = int(round(altura * MARGEM))
    folga_x = int(round(largura * MARGEM))
    return (
        max(0, int(colunas.min()) - folga_x),
        max(0, int(linhas.min()) - folga_y),
        min(largura, int(colunas.max()) + 1 + folga_x),
        min(altura, int(linhas.max()) + 1 + folga_y),
    )


class RecorteROI:
    """Recorta uma PIL.Image pela caixa da ROI daquela imagem.

    As caixas são guardadas em memória porque o mesmo arquivo é reaberto a
    cada época, e ler o PNG da máscara toda vez seria trabalho repetido.
    O cache é por processo — com `num_workers>0` cada worker monta o seu, o
    que é aceitável: são algumas centenas de tuplas.
    """

    def __init__(self, roi_dir: str | Path) -> None:
        self.roi_dir = Path(roi_dir)
        self._cache: dict[str, tuple[int, int, int, int] | None] = {}
        self.n_sem_mascara = 0

    def __call__(self, imagem: Image.Image,
                 image_path: str | Path) -> Image.Image:
        chave = Path(image_path).stem
        if chave not in self._cache:
            largura, altura = imagem.size
            caixa = caixa_da_roi(image_path, self.roi_dir, (altura, largura))
            self._cache[chave] = caixa
            if caixa is None:
                self.n_sem_mascara += 1
        caixa = self._cache[chave]
        return imagem if caixa is None else imagem.crop(caixa)

    def __repr__(self) -> str:
        return f"RecorteROI({self.roi_dir}, {len(self._cache)} em cache)"

    @property
    def n_consultadas(self) -> int:
        """Quantas imagens já passaram por `__call__` (com ou sem máscara)."""
        return len(self._cache)


def cobertura(caminhos, roi_dir: str | Path) -> tuple[int, int]:
    """(com_máscara, total) entre `caminhos`, por EXISTÊNCIA do arquivo.

    Não é a mesma checagem de `caixa_da_roi` (que abre a máscara e mede a
    fração coberta) — mais rápida, e suficiente para um resumo de cobertura
    antes do treino começar. Existe como função própria (e não como método de
    `RecorteROI`) porque o cache dessa classe só é confiável em processo
    único: com `num_workers>0` cada worker do DataLoader tem sua PRÓPRIA
    cópia (Windows usa `spawn`), e o que os workers preenchem nunca volta
    para o processo principal — medir a cobertura por ali reportaria 0
    consultas mesmo depois do treino inteiro rodar.
    """
    total = com = 0
    for caminho in caminhos:
        total += 1
        if (Path(roi_dir) / f"{Path(caminho).stem}.png").exists():
            com += 1
    return com, total


def construir(recortar: bool, roi_dir: str | Path | None) -> RecorteROI | None:
    """`RecorteROI` quando pedido e a pasta existe; `None` caso contrário."""
    if not recortar:
        return None
    if roi_dir is None or not Path(roi_dir).is_dir():
        raise FileNotFoundError(
            f"Recorte pela ROI pedido, mas a pasta de máscaras não existe: "
            f"{roi_dir}\nGere-as com: python cervix_train.py roi-sam")
    return RecorteROI(roi_dir)
