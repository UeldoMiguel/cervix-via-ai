"""Augmentacao de treino e transformacao de avaliacao.

O achado clinico de VIA (inspecao visual com acido acetico) E A MUDANCA DE COR
do tecido para branco. Jitter de matiz/saturacao/contraste forte demais treina
o modelo a IGNORAR a propria cor que ele precisa aprender a reconhecer — o
augmentation vira ruido em cima do sinal, nao so em cima do fundo.

`color_jitter=True` (default) mantem o jitter agressivo. `color_jitter=False`
tira ColorJitter, RandomGrayscale e afrouxa o RandomErasing — mas preserva
toda a augmentacao GEOMETRICA, que nao mexe na cor.

TESTADO com validacao cruzada aninhada nos 196 casos (2026-08-16): a hipotese
de que o jitter apagaria o sinal acetobranco NAO se confirmou. Com jitter,
AUC fora-da-dobra subiu de 0,807 para 0,832, especificidade de 0,615 para
0,713, e — o mais decisivo — o desvio de AUC entre dobras caiu de 0,069 para
0,024 (uma dobra especifica colapsava o treino em poucas epocas sem jitter,
epoca 4 contra epoca 25 com jitter, mesmos 39 casos held-out nas duas
rodadas). Com so 293 imagens rotuladas, o jitter parece funcionar mais como
regularizador contra colapso de treino do que como ruido sobre o sinal
clinico. `color_jitter=True` e o default por essa razao, nao so por inercia.
"""

from __future__ import annotations

from PIL import Image, ImageOps
from torchvision import transforms


class RedimensionarComLetterbox:
    """Redimensiona mantendo a PROPORÇÃO original e preenche o resto (letterbox)
    — em vez de esticar a imagem para um quadrado.

    As imagens deste acervo são 800x600 (proporção 4:3). `transforms.Resize`
    recebendo uma TUPLA `(tam, tam)` — como este código fazia antes —
    estica cada imagem para 1:1, distorcendo a anatomia: uma lesão redonda
    vira uma elipse, e a distorção muda com o tamanho de entrada escolhido
    (o modelo aprenderia uma distorção diferente em cada `--image-size`).

    Aqui, o lado MAIOR da imagem vira `size` (mantendo a proporção original)
    e o espaço que sobra nas bordas é preenchido com uma cor sólida. Cinza-
    médio (114,114,114), não preto: depois da normalização por
    média/desvio-padrão do ImageNet, cinza-médio fica perto de zero — a
    borda de padding contribui pouco de sinal artificial para a rede,
    diferente de preto puro (que normaliza para um valor bem negativo).
    """

    def __init__(self, size: int, fill: tuple[int, int, int] = (114, 114, 114)):
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        largura, altura = img.size
        escala = self.size / max(largura, altura)
        nova_largura = max(1, round(largura * escala))
        nova_altura = max(1, round(altura * escala))
        img = img.resize((nova_largura, nova_altura), Image.BILINEAR)

        pad_largura = self.size - nova_largura
        pad_altura = self.size - nova_altura
        esquerda = pad_largura // 2
        topo = pad_altura // 2
        direita = pad_largura - esquerda
        baixo = pad_altura - topo
        return ImageOps.expand(img, border=(esquerda, topo, direita, baixo),
                               fill=self.fill)


def build_transforms(image_size: int, color_jitter: bool = True) -> dict[str, transforms.Compose]:
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    pad  = int(image_size * 0.15)

    geometricas = [
        RedimensionarComLetterbox(image_size + pad),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=30),
        transforms.RandomPerspective(distortion_scale=0.35, p=0.5),
        transforms.RandomAffine(degrees=20, translate=(0.12, 0.12),
                                scale=(0.80, 1.20), shear=12),
    ]

    if color_jitter:
        cor = [
            transforms.ColorJitter(brightness=0.45, contrast=0.40,
                                   saturation=0.35, hue=0.12),
            transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.4),
            transforms.RandomAutocontrast(p=0.3),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.RandomGrayscale(p=0.05),
        ]
        apagamentos = [
            transforms.RandomErasing(p=0.35, scale=(0.02, 0.20), ratio=(0.3, 3.3)),
            transforms.RandomErasing(p=0.25, scale=(0.01, 0.10), ratio=(0.5, 2.0)),
        ]
    else:
        # Brilho e nitidez ainda variam — imitam iluminacao de colposcopio, nao
        # mexem em matiz/saturacao. Sem RandomGrayscale: apagar a cor por
        # completo destruiria o unico canal que carrega o achado acetobranco.
        cor = [
            transforms.ColorJitter(brightness=0.30, contrast=0.20,
                                   saturation=0.0, hue=0.0),
            transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        ]
        apagamentos = [
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
        ]

    return {
        "train": transforms.Compose([
            *geometricas, *cor,
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            *apagamentos,
        ]),
        "eval": transforms.Compose([
            RedimensionarComLetterbox(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]),
    }
