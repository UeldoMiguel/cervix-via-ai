"""ROI automática do colo: campo de tecido cervical, sem os artefatos.

Substitui `roi.estimate_cervix_roi`, que foi medida e reprovada — suspeita em
86% das 293 imagens, mediana cobrindo 71,6% do quadro, engolindo espéculo e
paredes. O problema dela não era o limiar e sim a premissa: ela procura "o
maior blob de tecido", e num close de colposcopia esse blob inclui tudo que
for rosado, inclusive parede vaginal e reflexo no espéculo.

Aqui a ordem se inverte: primeiro se identifica o que NÃO é colo, com regras
que saem de medição no próprio acervo, e o colo é o que sobra em volta do
centro. As três assinaturas foram medidas em 216 mil pixels do núcleo central
de 40 imagens (região quase certamente colo):

    matiz     circular média 176,5 (vermelho-rosa); 95% dentro de ±20,5
    saturação mediana 101, p1 = 4     (o p1 baixo é o brilho especular)
    valor     mediana 236, p1 = 61    (tecido é CLARO; sombra não é tecido)

Daí as três regras, cada uma pegando um artefato distinto:

    MATIZ FORA  -> campo azul/ciano, luva, instrumento, texto verde do
                   timestamp. Nada disso é tecido, e a distância de matiz
                   separa sem ambiguidade.
    ESCURO      -> borda preta do quadro, fundo do canal, parede em sombra.
    DESSATURADO -> espéculo metálico E brilho especular na mucosa. Cor não
                   distingue os dois; POSIÇÃO distingue. Ver `_especulo`.

O brilho especular é o caso que exige cuidado: ele está DENTRO do colo, e
removê-lo furaria a ROI. Como a medida que a ROI serve é vazamento de atenção
(quanto do Grad-CAM cai fora dela), furos viram vazamento falso. Por isso os
furos internos são preenchidos ao final, e só o dessaturado que ENCOSTA NA
BORDA do quadro — a assinatura do espéculo, que entra pelo lado — é excluído.
"""

from __future__ import annotations

import cv2
import numpy as np

from .utils import to_uint8

#: Tolerância de matiz, em unidades OpenCV (0-180). O p95 medido no núcleo é
#: 20,5; 25 dá folga para a variação entre imagens sem alcançar o ciano (90),
#: que fica a 4 tolerâncias de distância.
TOL_MATIZ = 25

#: Valor mínimo para contar como tecido. O p1 medido é 61.
VALOR_MIN = 60

#: Brilho especular: dessaturado E claro.
SAT_ESPECULAR, VALOR_ESPECULAR = 45, 200

#: Fração do quadro que um colo plausivelmente ocupa NESTE acervo. São closes
#: de colposcopia, em que o colo realmente domina o quadro — daí o limite
#: superior alto. Acima disso não sobrou artefato nenhum, o que na prática
#: significa que a segmentação falhou e devolveu o quadro inteiro.
FRACAO_MIN, FRACAO_MAX = 0.12, 0.80


def _matiz_dominante(hsv: np.ndarray) -> float:
    """Matiz do tecido NESTA imagem, medida no núcleo central.

    Não se usa a média global de 176,5 porque várias imagens do acervo têm
    dominante de cor própria (filtro verde, campo azul iluminado). Nem se usa
    o matiz dominante do quadro inteiro, como fazia a heurística antiga: numa
    imagem com campo azul grande o azul ganha a votação e a ROI vira o campo.

    O núcleo central é o único lugar do quadro que se pode assumir colo sem
    circularidade, e é dele que sai a referência.
    """
    altura, largura = hsv.shape[:2]
    yy, xx = np.mgrid[0:altura, 0:largura]
    nucleo = (((yy - altura / 2) ** 2 / (altura * 0.15) ** 2)
              + ((xx - largura / 2) ** 2 / (largura * 0.15) ** 2)) <= 1
    matiz = hsv[..., 0][nucleo & (hsv[..., 1] > 30) & (hsv[..., 2] > VALOR_MIN)]
    if matiz.size < 50:
        matiz = hsv[..., 0][nucleo]
    if matiz.size == 0:
        return 176.5
    # Média CIRCULAR: o matiz do tecido fica em cima da descontinuidade
    # 180/0, e a média aritmética de 179 e 2 daria 90 — ciano, o oposto.
    angulo = matiz.astype(np.float64) * 2 * np.pi / 180.0
    medio = np.arctan2(np.sin(angulo).mean(), np.cos(angulo).mean())
    return float((np.degrees(medio) % 360) / 2)


def _distancia_matiz(matiz: np.ndarray, referencia: float) -> np.ndarray:
    """Distância circular ao matiz de referência."""
    delta = np.abs(matiz.astype(np.float32) - referencia)
    return np.minimum(delta, 180.0 - delta)


def _nucleo_central(forma: tuple, raio: float = 0.35) -> np.ndarray:
    """Elipse central do quadro — a região que o enquadramento reserva ao colo."""
    altura, largura = forma
    yy, xx = np.mgrid[0:altura, 0:largura]
    return ((((yy - altura / 2) ** 2 / (altura * raio) ** 2)
             + ((xx - largura / 2) ** 2 / (largura * raio) ** 2)) <= 1)


def _especulo(dessaturado: np.ndarray, forma: tuple[int, int]) -> np.ndarray:
    """Do dessaturado, o que é espéculo — e não brilho nem ACETOBRANCO.

    Cor não separa os três: espéculo metálico, brilho especular e epitélio
    acetobranco são todos claros e pouco saturados. Medido no acervo, a
    saturação mediana do espéculo é 8 e a do acetobranco 23 — perto demais
    para um limiar seguro. O que separa é POSIÇÃO, em duas condições:

        ENCOSTA NA BORDA  -> o espéculo entra pelo lado e continua para fora
                             do quadro; o brilho é uma poça no meio do tecido.
        FICA FORA DO MIOLO -> e esta é a que importa. O espéculo não ocupa o
                             centro do quadro, que a colposcopia reserva ao
                             colo.

    A segunda condição foi acrescentada depois de uma falha concreta: em
    AADI1 o acetobranco encosta na borda e cobria 36% do quadro, então a
    primeira regra sozinha o classificava como espéculo e o RECORTAVA DA ROI —
    apagando justamente a lesão que o projeto quer explicar. Medindo, 45%
    daquela componente cai no miolo central, contra 0% do espéculo real de
    AAFP2. O limite de 15% separa os dois com folga larga.
    """
    altura, largura = forma
    miolo = _nucleo_central(forma)
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(
        dessaturado.astype(np.uint8), connectivity=8)
    saida = np.zeros(forma, bool)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        encosta = x <= 1 or y <= 1 or x + w >= largura - 1 or y + h >= altura - 1
        if not (encosta and area >= 0.004 * altura * largura):
            continue
        componente = rotulos == i
        if (componente & miolo).sum() / float(area) > 0.15:
            continue  # invade o miolo: é acetobranco, não espéculo
        saida |= componente
    return saida


def mapa_artefatos(imagem_rgb: np.ndarray) -> dict:
    """Máscaras booleanas dos artefatos, uma por tipo.

    Devolvidas separadas de propósito: viram pontos negativos de prompt para o
    SAM (cada tipo num lugar diferente do quadro) e servem de diagnóstico
    quando uma ROI sai errada.
    """
    img = to_uint8(imagem_rgb)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    matiz, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    referencia = _matiz_dominante(hsv)

    # Matiz fora só conta onde há cor de fato: numa região cinzenta o matiz é
    # ruído numérico, e ela já é tratada como dessaturada logo abaixo.
    cromatico = (_distancia_matiz(matiz, referencia) > TOL_MATIZ) & (sat > 60)
    escuro = val < VALOR_MIN
    especular = (sat < SAT_ESPECULAR) & (val > VALOR_ESPECULAR)
    dessaturado = (sat < 40) & ~escuro
    especulo = _especulo(dessaturado, img.shape[:2])
    return {
        "cromatico": cromatico,
        "escuro": escuro,
        "especular": especular & ~especulo,
        "especulo": especulo,
        "matiz_referencia": referencia,
    }


def _maior_componente_central(mascara: np.ndarray) -> np.ndarray:
    """Componente que contém o centro do quadro; se nenhuma contém, a maior.

    O colo é o objeto do enquadramento — está no centro por construção da
    colposcopia. Pegar a maior componente sem mais, como fazia a heurística
    antiga, elege a parede vaginal sempre que ela é maior que o colo.
    """
    bruto = mascara.astype(np.uint8)
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(bruto, connectivity=8)
    if n <= 1:
        return np.zeros_like(mascara, bool)
    altura, largura = mascara.shape
    central = rotulos[altura // 2, largura // 2]
    if central != 0:
        return rotulos == central
    return rotulos == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))


def _preencher_buracos(mascara: np.ndarray) -> np.ndarray:
    """Fecha furos internos, preservando o contorno externo.

    Por inundação a partir de fora: o que a inundação NÃO alcança está cercado
    por tecido — brilho especular, muco, sangue, o próprio orifício — e
    pertence ao colo.

    A inundação parte de uma MOLDURA de um pixel acrescentada em volta, não do
    canto (0,0) da própria imagem. A diferença não é cosmética: quando a
    máscara cobre o canto — e ela cobre, sempre que o colo enche o quadro — a
    inundação começaria DENTRO dela, não sairia do lugar, e o complemento
    inteiro seria declarado buraco. A ROI virava o quadro todo. Foi o que
    acontecia em AAFP2, onde uma máscara de 0,72 saía com 0,99.
    """
    bruto = mascara.astype(np.uint8)
    moldurado = cv2.copyMakeBorder(bruto, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    fundo = np.zeros((moldurado.shape[0] + 2, moldurado.shape[1] + 2), np.uint8)
    cv2.floodFill(moldurado, fundo, (0, 0), 1)
    externo = moldurado[1:-1, 1:-1]
    return (bruto | (1 - externo)).astype(bool)


def campo_de_tecido(imagem_rgb: np.ndarray) -> tuple:
    """Máscara do tecido cervical por cor, antes do refino do SAM."""
    img = to_uint8(imagem_rgb)
    artefatos = mapa_artefatos(img)
    tecido = ~(artefatos["cromatico"] | artefatos["escuro"] | artefatos["especulo"])

    # O brilho especular volta para dentro: é reflexo NA mucosa, não outro
    # objeto. Fica de fora só o que a inundação alcançar pela borda.
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    limpo = cv2.morphologyEx(tecido.astype(np.uint8), cv2.MORPH_OPEN, nucleo)
    limpo = cv2.morphologyEx(limpo, cv2.MORPH_CLOSE, nucleo)
    mascara = _preencher_buracos(_maior_componente_central(limpo.astype(bool)))
    return mascara, artefatos


def pontuar(mascara: np.ndarray) -> dict:
    """Mede se a máscara PARECE um colo — mesma régua para todos os caminhos."""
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
        cobre_centro = bool(mascara[altura // 2, largura // 2])
    else:
        desvio, cobre_centro = 1.0, False

    plausivel = (FRACAO_MIN <= fracao <= FRACAO_MAX and solidez >= 0.88
                 and desvio <= 0.22 and cobre_centro)
    return {"fracao_quadro": fracao, "solidez": solidez, "desvio_centro": desvio,
            "cobre_centro": cobre_centro, "plausivel": bool(plausivel)}


def _regularizar(bruta: np.ndarray, nao_artefato: np.ndarray) -> np.ndarray:
    """Máscara crua do SAM -> ROI com formato de colo e sem artefato dentro.

    Duas etapas que não comutam, e a ordem importa:

    1. ELIPSE. A borda crua do SAM é recortada — ele contorna cada prega e cada
       reflexo, e o resultado tem solidez baixa e um contorno que não é o do
       colo. O colo é um disco levemente elíptico; ajustar a elipse recupera a
       EXTENSÃO INTEIRA dele, inclusive a parte que o SAM cortou fora por
       causa de uma sombra ou de um reflexo no meio.

    2. CARVE. Só então os artefatos são removidos. Invertida, a ordem daria a
       elipse ajustada ao que sobrou do carve — e ela voltaria a cobrir o
       artefato, que é justamente o que a versão anterior fazia de errado ao
       salvar a elipse depois de medir a qualidade na máscara livre.

    O resultado não é elíptico: é a elipse MENOS o espéculo, o campo azul e a
    sombra. É esse recorte que dá "toda a extensão do colo, sem os artefatos".
    """
    inicial = _preencher_buracos(_maior_componente_central(bruta & nao_artefato))
    if not inicial.any():
        return inicial

    contornos, _ = cv2.findContours(inicial.astype(np.uint8), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    maior = max(contornos, key=cv2.contourArea)
    if len(maior) >= 5:
        elipse = np.zeros_like(inicial, np.uint8)
        cv2.ellipse(elipse, cv2.fitEllipse(maior), 1, -1)
        # A elipse serve para RECUPERAR a parte do colo que o SAM cortou por
        # causa de uma sombra ou reflexo — não para inchar. Num colo que já
        # enche o quadro, a elipse ajustada estoura a moldura e vira o quadro
        # inteiro; aí a máscara livre é a melhor descrição que existe.
        if elipse.sum() <= 1.6 * inicial.sum():
            inicial = elipse.astype(bool)

    recortada = inicial & nao_artefato
    # Abertura com núcleo grande: apaga as franjas de um pixel que sobram na
    # fronteira do carve, sem mexer no corpo da ROI.
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    limpa = cv2.morphologyEx(recortada.astype(np.uint8), cv2.MORPH_OPEN, nucleo)
    return _preencher_buracos(_maior_componente_central(limpa.astype(bool)))


def _pontos_negativos(artefatos: dict, forma: tuple, maximo: int = 8) -> list:
    """Um ponto negativo no centro de cada artefato grande.

    É o que diferencia esta chamada do SAM da anterior. Antes os negativos
    eram os quatro cantos fixos, uma aposta na composição típica; aqui eles
    caem em cima do artefato que ESTA imagem tem — a lâmina do espéculo onde
    ela estiver, o campo azul onde ele estiver. Ponto negativo dentro do
    artefato é a instrução mais direta que o SAM aceita para não anexá-lo.
    """
    altura, largura = forma
    minimo = 0.004 * altura * largura
    pontos = []
    for tipo in ("especulo", "cromatico", "escuro"):
        bruto = artefatos[tipo].astype(np.uint8)
        n, rotulos, stats, centroides = cv2.connectedComponentsWithStats(
            bruto, connectivity=8)
        ordem = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
        for i in ordem[:3]:
            if stats[i, cv2.CC_STAT_AREA] < minimo:
                break
            cx, cy = centroides[i]
            # O centroide de uma componente em C cai fora dela; nesse caso o
            # ponto negativo pousaria no tecido e afastaria o SAM do colo.
            if not rotulos[int(cy), int(cx)] == i:
                ys, xs = np.nonzero(rotulos == i)
                cx, cy = float(xs[len(xs) // 2]), float(ys[len(ys) // 2])
            pontos.append([float(cx), float(cy)])
    return pontos[:maximo]


def segmentar_colo(predictor, imagem_rgb: np.ndarray) -> dict:
    """ROI do colo: SAM acha a borda, o mapa de artefatos limpa o resultado.

    A divisão de trabalho vem de uma medição: sozinho, o estágio de cor devolve
    o quadro inteiro (fração 1,00) na maioria das imagens, porque colo e parede
    vaginal são o MESMO tecido, no mesmo matiz — não há fronteira de cor entre
    eles. O que separa os dois é estrutura: o colo é a saliência iluminada e em
    foco, e a fórnice faz uma dobra em sombra em volta. Isso o SAM enxerga e a
    cor não.

    A recíproca também vale: o SAM não sabe o que é artefato. Se a lâmina do
    espéculo encosta no colo, ele anexa a lâmina, que é lisa e de borda dura —
    exatamente o que ele mais gosta. Por isso a interseção final.
    """
    imagem = to_uint8(imagem_rgb)
    altura, largura = imagem.shape[:2]
    artefatos = mapa_artefatos(imagem)
    nao_artefato = ~(artefatos["cromatico"] | artefatos["escuro"]
                     | artefatos["especulo"])

    cx, cy = largura / 2.0, altura / 2.0
    rx, ry = largura * 0.18, altura * 0.18
    pontos = [[cx, cy], [cx - rx, cy], [cx + rx, cy], [cx, cy - ry], [cx, cy + ry]]
    rotulos = [1] * len(pontos)
    # Positivo que caiu em cima de artefato é instrução errada; puxa de volta
    # para o centro, que o enquadramento da colposcopia garante ser colo.
    pontos = [p if nao_artefato[int(p[1]), int(p[0])] else [cx, cy] for p in pontos]

    negativos = _pontos_negativos(artefatos, (altura, largura))
    pontos += negativos
    rotulos += [0] * len(negativos)

    caixa = np.array([largura * 0.05, altura * 0.03,
                      largura * 0.95, altura * 0.97], dtype=np.float32)

    predictor.set_image(imagem)
    mascaras, scores, _ = predictor.predict(
        point_coords=np.array(pontos, dtype=np.float32),
        point_labels=np.array(rotulos, dtype=np.int32),
        box=caixa, multimask_output=True)

    candidatas = []
    for bruta, score in zip(mascaras, scores):
        m = _regularizar(bruta.astype(bool), nao_artefato)
        nota = pontuar(m)
        nota["score_sam"] = float(score)
        candidatas.append((m, nota))

    # Escolhe por PLAUSIBILIDADE, não pelo score do SAM: o score mede coerência
    # da região, e a região mais coerente do quadro costuma ser o espéculo.
    # Entre as plausíveis, a mais SÓLIDA. Tentei antes a maior, na ideia de que
    # "toda a extensão do colo" pedisse generosidade; o resultado foi a ROI
    # encostar nas quatro bordas do quadro em 3 das 12 imagens de teste. A
    # extensão certa vem do formato, não do tamanho.
    plausiveis = [c for c in candidatas if c[1]["plausivel"]]
    if plausiveis:
        mascara, nota = max(plausiveis, key=lambda c: c[1]["solidez"])
    else:
        # Nenhuma plausível. Aqui NÃO se pode ordenar por solidez: o quadro
        # inteiro tem solidez 1,0, então a candidata degenerada ganharia
        # sempre — foi o que aconteceu em AAFP2, que saiu com fração 0,99.
        # Ordena-se pela distância à fração típica de um colo neste acervo.
        alvo = (FRACAO_MIN + FRACAO_MAX) / 2
        mascara, nota = min(
            candidatas, key=lambda c: abs(c[1]["fracao_quadro"] - alvo))
    nota["n_candidatas"] = len(candidatas)
    nota["alguma_plausivel"] = bool(plausiveis)
    nota["n_pontos_negativos"] = len(negativos)
    nota["matiz_referencia"] = artefatos["matiz_referencia"]
    return {"mascara": mascara, "qualidade": nota, "artefatos": artefatos}
