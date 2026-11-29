"""Painéis de figura para os resultados de explicabilidade."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .config import CLASS_AGNOSTIC
from .detection import draw_mask_contour, draw_regions, draw_regions_by_method
from .utils import overlay_heatmap, to_uint8


def _signed_axis(ax, image_rgb: np.ndarray, signed: np.ndarray, title: str) -> None:
    limit = float(np.abs(signed).max()) or 1.0
    ax.imshow(image_rgb)
    ax.imshow(signed, cmap="bwr", vmin=-limit, vmax=limit, alpha=0.55)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def _grid(panels: list[tuple[str, Any, str]], image_rgb: np.ndarray,
          suptitle: str, save_path: Path, ncols_max: int = 4) -> Path:
    n = len(panels)
    ncols = min(ncols_max, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 5.2 * nrows),
                             squeeze=False)
    # list() e obrigatorio: axes.flat e iterador e o zip abaixo o consumiria,
    # deixando as celulas sobrando visiveis com eixos 0-1 desenhados.
    flat = list(axes.flat)

    for ax, (kind, data, title) in zip(flat, panels):
        if kind == "signed":
            _signed_axis(ax, image_rgb, data, title)
        else:
            ax.imshow(data)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
    for ax in flat[n:]:
        ax.axis("off")
        ax.set_visible(False)

    fig.suptitle(suptitle, fontsize=13)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def build_total_merge(explanation: dict[str, Any]) -> np.ndarray:
    """Merge de todas as metodologias numa imagem só.

    Camadas, de baixo para cima:
      1. mapa de atenção (fusão, senão consenso, senão o CAM primário);
      2. contorno da ROI, em amarelo — nada fora dela foi lido;
      3. contorno do epitélio acetobranco, em ciano;
      4. caixas de cada método, na cor do método, com legenda;
      5. caixas de consenso, em branco grosso — a leitura final.
    """
    image_rgb = to_uint8(explanation["image_rgb"])
    cams = explanation.get("cams") or {}
    attention = (explanation.get("fused")
                 if explanation.get("fused") is not None
                 else explanation.get("consensus"))
    if attention is None and cams:
        attention = next(iter(cams.values()))

    merged = overlay_heatmap(image_rgb, attention, alpha=0.38) if attention is not None \
        else image_rgb.copy()

    roi = explanation.get("roi")
    if roi is not None:
        merged = draw_mask_contour(merged, roi, (255, 220, 0), thickness=2)

    white_mask = explanation.get("acetowhite_mask")
    if white_mask is not None:
        merged = draw_mask_contour(merged, white_mask, (0, 255, 255), thickness=2)

    by_method = explanation.get("regions_by_method") or {}
    if by_method:
        merged = draw_regions_by_method(merged, by_method, legend=True)

    regions = explanation.get("regions") or []
    if regions:
        thickness = max(3, int(round(min(merged.shape[:2]) / 220)))
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.55, min(merged.shape[:2]) / 850)
        for rank, region in enumerate(regions):
            x0, y0, x1, y1 = region["bbox"]
            cv2.rectangle(merged, (x0, y0), (x1, y1), (255, 255, 255), thickness)
            text = f"CONSENSUS {rank + 1}: {region['score']:.2f}"
            white = region.get("acetowhite_coverage")
            if white is not None and np.isfinite(white):
                text += f" | AW {white:.0%}"
            (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
            ty = y1 + th + 8 if y1 + th + 12 < merged.shape[0] else y0 - 8
            cv2.rectangle(merged, (x0, ty - th - 5), (x0 + tw + 8, ty + 5),
                          (255, 255, 255), -1)
            cv2.putText(merged, text, (x0 + 4, ty), font, scale, (10, 10, 10),
                        max(1, thickness - 2), cv2.LINE_AA)
    return merged


def _total_merge_caption(explanation: dict[str, Any]) -> str:
    metrics = explanation.get("metrics", {})
    regions = explanation.get("regions") or []
    by_method = explanation.get("regions_by_method") or {}
    masked = explanation.get("maps_masked_to_roi", False)
    area = sum(r["area_frac"] for r in regions)
    return (
        "MERGE — ALL METHODS\n"
        f"{len(by_method)} method(s) + acetowhite + ROI"
        f"{' (reading restricted to ROI)' if masked else ''}\n"
        f"consensus: {len(regions)} region(s), {area:.1%} of frame  |  "
        f"mean leakage = {metrics.get('roi_leakage_mean', float('nan')):.1%}"
    )


def save_explanation_panel(
    explanation: dict[str, Any],
    save_path: str | Path,
    suptitle: str = "",
) -> Path:
    """Painel completo: deteccao, ROI, acetobranco, cada CAM, consenso e IG."""
    image_rgb = to_uint8(explanation["image_rgb"])
    metrics = explanation.get("metrics", {})
    panels: list[tuple[str, Any, str]] = [("image", image_rgb, "Original Image")]

    regions = explanation.get("regions") or []
    by_method = explanation.get("regions_by_method") or {}

    if regions:
        total = sum(r["area_frac"] for r in regions)
        panels.append((
            "image", draw_regions(image_rgb, regions),
            f"Detected regions ({len(regions)})\n"
            f"consensus of {regions[0].get('n_methods', 1)} method(s) | "
            f"area = {total:.1%}   (AW = acetowhite)",
        ))
    elif explanation.get("cams"):
        panels.append(("image", image_rgb,
                       "No region above consensus\n(lower --min-methods)"))

    if by_method:
        resumo = " | ".join(f"{m}:{len(r)}" for m, r in by_method.items())
        panels.append(("image", draw_regions_by_method(image_rgb, by_method),
                       f"Boxes per method (individual area)\n{resumo}"))

    white_mask = explanation.get("acetowhite_mask")
    if white_mask is not None:
        frac = metrics.get("acetowhite_fraction", float("nan"))
        panels.append(("image", draw_mask_contour(image_rgb, white_mask, (0, 255, 255)),
                       f"Acetowhite epithelium (CIELAB)\n{frac:.1%} of ROI"))

    roi = explanation.get("roi")
    if roi is not None:
        origem = explanation.get("roi_source", "automatica")
        origem = {"automatica": "automatic"}.get(origem, origem)
        panels.append(("image", draw_mask_contour(image_rgb, roi, (255, 220, 0)),
                       f"ROI ({origem})"))

    fused = explanation.get("fused")
    if fused is not None:
        vis = overlay_heatmap(image_rgb, fused)
        if by_method:
            vis = draw_regions_by_method(vis, by_method, legend=False)
        panels.append(("image", vis,
                       "CAM x acetowhite fusion\n(basis of the region score)"))

    for method, cam_map in (explanation.get("cams") or {}).items():
        leak = metrics.get(f"roi_leakage_{method}", float("nan"))
        tag = "  [control]" if method in CLASS_AGNOSTIC else ""
        panels.append(("image", overlay_heatmap(image_rgb, cam_map),
                       f"{method}{tag}\nout-of-ROI leakage = {leak:.1%}"))

    if "consensus" in explanation:
        vis = overlay_heatmap(image_rgb, explanation["consensus"])
        if by_method:
            vis = draw_regions_by_method(vis, by_method, legend=False)
        panels.append(("image", vis, "Consensus (class-specific methods)"))

    if "occlusion" in explanation:
        primary = explanation.get("metrics", {}).get("road_method")
        dice = metrics.get(f"dice_{primary}_vs_occlusion", float("nan")) if primary else float("nan")
        panels.append(("image", overlay_heatmap(image_rgb, explanation["occlusion"]),
                       "Occlusion Sensitivity (qualitative check)\n"
                       "confidence drop when each block is masked"
                       + (f" | Dice x {primary} = {dice:.2f}" if primary else "")))

    if "ig" in explanation:
        neg = metrics.get("ig_negative_mass_fraction", float("nan"))
        panels.append(("signed", explanation["ig"],
                       "Integrated Gradients (superpixels)\n"
                       f"red = for | blue = against ({neg:.0%} of mass)"))

    for i, concept in enumerate(explanation.get("concepts") or []):
        panels.append(("image", overlay_heatmap(image_rgb, concept),
                       f"DFF concept {i + 1}  [exploratory]"))

    # --- Ultimo painel: merge de todas as metodologias ---
    panels.append(("image", build_total_merge(explanation),
                   _total_merge_caption(explanation)))

    if not suptitle:
        verdict = metrics.get("conformal_verdict")
        verdict = {"alto_grau": "high-grade", "negativo": "negative",
                   "indeterminado": "indeterminate",
                   "fora_de_distribuicao": "out-of-distribution"}.get(verdict, verdict)
        extra = f"  |  conformal: {verdict}" if verdict else ""
        suptitle = (f"Explainability — P(high-grade) = {explanation['prob']:.3f}  |  "
                    f"direction: {explanation['explained_direction']}{extra}")

    return _grid(panels, image_rgb, suptitle, Path(save_path))


def save_latent_scatter(
    coords: np.ndarray,
    targets: np.ndarray,
    method_name: str,
    save_path: str | Path,
    probabilities: np.ndarray | None = None,
    highlight_idx: int | None = None,
    threshold: float | None = None,
) -> Path:
    """Dispersão 2D do espaço latente: cor = verdade, forma = decisão.

    Classes bem separadas aqui evidenciam que a rede aprendeu representações
    discriminativas — mais forte como argumento de qualidade do que qualquer
    mapa de saliência isolado, porque olha o espaço inteiro de uma vez, não
    imagem por imagem. `highlight_idx` marca uma consulta específica (uso do
    kNN), quando fornecido.

    Com `threshold` e `probabilities`, a figura passa a mostrar DUAS
    informações ao mesmo tempo, em canais visuais separados:

        COR    = rótulo verdadeiro (histopatologia)
        FORMA  = decisão do modelo naquele limiar

    O ganho é que o erro fica visível como discordância entre os dois canais:
    um ponto VERMELHO com marcador de "predito negativo" é um falso negativo,
    e enxergar ONDE eles caem no espaço latente diz mais que a contagem —
    falsos negativos agrupados numa região indicam um subtipo que o modelo
    não representa, enquanto espalhados indicam ruído de fronteira.

    Sem threshold, a função mantém o comportamento anterior (só cor).
    """
    fig, ax = plt.subplots(figsize=(8.4, 7.4))
    cores = {0: "#1976D2", 1: "#C62828", -1: "#9E9E9E"}
    rotulos = {0: "negativo/baixo grau", 1: "alto grau/câncer", -1: "sem rótulo"}

    usa_limiar = threshold is not None and probabilities is not None
    # Marcador redondo = o modelo previu positivo; losango vazado = negativo.
    # Formas (e não tons) porque o canal de cor já está ocupado pela verdade,
    # e sobrepor as duas informações na mesma cor tornaria ambas ilegíveis.
    grupos = ((True, "o", "predito POSITIVO"), (False, "D", "predito negativo")) \
        if usa_limiar else ((None, "o", None),)

    for classe in (0, 1, -1):
        m_classe = targets == classe
        if not m_classe.any():
            continue
        for positivo, marcador, _ in grupos:
            mask = m_classe if positivo is None else (
                m_classe & ((probabilities >= threshold) == positivo))
            if not mask.any():
                continue
            estilo = dict(s=52, alpha=0.78, linewidths=0.9, marker=marcador)
            if positivo is False:
                estilo.update(facecolors="none", edgecolors=cores[classe],
                              linewidths=1.5)
            else:
                estilo.update(c=cores[classe], edgecolors="white")
            if probabilities is not None and positivo is not False:
                estilo["alpha"] = 0.35 + 0.5 * probabilities[mask]
            ax.scatter(coords[mask, 0], coords[mask, 1], **estilo)

    # ------------------------------------------------------ fronteira
    # A pergunta natural diante desta figura é "o limiar não seria uma linha
    # separando os grupos?". A resposta exata é NÃO, e vale registrar por quê:
    #
    #   No espaço do embedding a fronteira É um hiperplano — a cabeça termina
    #   em Linear(256→1), então logit = W·e + b, e o limiar é o conjunto
    #   W·e + b = logit_limiar. Verificado neste projeto: reconstruir o logit
    #   por essa fórmula bate com o real a menos de 7e-07.
    #
    #   Mas UMAP/t-SNE são projeções NÃO LINEARES e NÃO INVERTÍVEIS. A imagem
    #   de um hiperplano sob elas não é uma reta, e nem sequer precisa ser
    #   conexa. Não existe a linha "correta" para desenhar.
    #
    # O que existe é uma APROXIMAÇÃO: ajustar uma reta às decisões já
    # projetadas. Medido neste acervo, ela concorda com o modelo em ~96% dos
    # pontos. Desenhá-la ajuda a leitura; apresentá-la como a fronteira real
    # seria erro. Por isso a legenda declara a concordância medida.
    x0, x1 = coords[:, 0].min(), coords[:, 0].max()
    y0, y1 = coords[:, 1].min(), coords[:, 1].max()
    margem = 0.04 * max(x1 - x0, y1 - y0)

    def _reta(rotulos: np.ndarray, cor: str, tracejado, largura: float):
        """Ajusta e desenha a reta que melhor separa `rotulos`; devolve o acerto.

        O ajuste é feito nas coordenadas JÁ PROJETADAS — não é a projeção de
        uma fronteira de dimensão maior, é a melhor reta neste plano. O
        acerto devolvido é sobre os próprios pontos desenhados, que é o que a
        legenda precisa declarar para a figura ser honesta.
        """
        if len(coords) < 10 or not (0 < int(rotulos.sum()) < len(rotulos)):
            return None
        from sklearn.linear_model import LogisticRegression
        modelo = LogisticRegression(max_iter=5000).fit(coords, rotulos)
        w1, w2 = modelo.coef_[0]
        w0 = modelo.intercept_[0]
        if abs(w2) > 1e-9:
            xs = np.linspace(x0 - margem, x1 + margem, 200)
            ax.plot(xs, -(w0 + w1 * xs) / w2, linestyle=tracejado, color=cor,
                    linewidth=largura, alpha=0.85, zorder=1)
        elif abs(w1) > 1e-9:
            ax.axvline(-w0 / w1, linestyle=tracejado, color=cor,
                       linewidth=largura, alpha=0.85, zorder=1)
        else:
            return None
        return float((modelo.predict(coords) == rotulos).mean())

    acordo_fronteira = None
    acordo_classes = None
    try:
        if usa_limiar:
            acordo_fronteira = _reta((probabilities >= threshold).astype(int),
                                     "#37474F", (0, (7, 5)), 1.7)
        # Segunda reta, respondendo outra pergunta: quão separáveis são as
        # CLASSES REAIS nesta representação? É a medida direta de qualidade
        # do que a rede aprendeu — e a distância entre os dois acertos é
        # diagnóstica: o modelo separa as próprias decisões quase
        # perfeitamente (elas SÃO função do embedding), mas separar a
        # histopatologia é mais difícil, e a diferença é onde ele erra com
        # confiança.
        rotulados = np.isin(targets, (0, 1))
        if rotulados.sum() >= 10:
            acordo_classes = _reta(targets.astype(int), "#2E7D32", (0, (2, 3)), 1.9)
    except Exception:
        pass

    # As retas podem extrapolar para longe da nuvem; limitar aos dados evita
    # sugerir fronteira onde não há observação nenhuma.
    ax.set_xlim(x0 - margem, x1 + margem)
    ax.set_ylim(y0 - margem, y1 + margem)

    # Legenda construída à mão: com duas dimensões visuais, deixar o matplotlib
    # gerar a partir dos scatter produziria até 6 entradas redundantes.
    from matplotlib.lines import Line2D
    itens = [Line2D([], [], marker="o", linestyle="none", markersize=9,
                    markerfacecolor=cores[c], markeredgecolor="white",
                    label=rotulos[c])
             for c in (0, 1, -1) if (targets == c).any()]
    if usa_limiar:
        itens += [
            Line2D([], [], linestyle="none", label=" "),
            Line2D([], [], marker="o", linestyle="none", markersize=9,
                   markerfacecolor="#555555", markeredgecolor="white",
                   label=f"predito POSITIVO  (p ≥ {threshold:.2f})"),
            Line2D([], [], marker="D", linestyle="none", markersize=8,
                   markerfacecolor="none", markeredgecolor="#555555",
                   markeredgewidth=1.5,
                   label=f"predito negativo  (p < {threshold:.2f})"),
        ]
        if acordo_fronteira is not None:
            itens.append(Line2D([], [], linestyle=(0, (7, 5)), color="#37474F",
                                linewidth=1.7,
                                label=f"separa a DECISÃO do modelo  "
                                      f"({acordo_fronteira:.0%})"))
    if acordo_classes is not None:
        itens.append(Line2D([], [], linestyle=(0, (2, 3)), color="#2E7D32",
                            linewidth=1.9,
                            label=f"separa a HISTOPATOLOGIA  ({acordo_classes:.0%})"))
    if highlight_idx is not None:
        ax.scatter(*coords[highlight_idx], s=300, facecolors="none",
                   edgecolors="black", linewidths=2.4, marker="o", zorder=5)
        itens.append(Line2D([], [], marker="o", linestyle="none", markersize=11,
                            markerfacecolor="none", markeredgecolor="black",
                            markeredgewidth=2.0, label="consulta (kNN)"))
    ax.legend(handles=itens, loc="best", fontsize=8.5, framealpha=0.92)

    titulo = f"Espaço latente projetado em 2D ({method_name})"
    if usa_limiar:
        titulo += f"\ncor = histopatologia · forma = decisão do modelo em p = {threshold:.2f}"
    ax.set_title(titulo, fontsize=11)

    # Os eixos de UMAP/t-SNE NÃO têm unidade nem significado individual: só a
    # vizinhança relativa informa. Rotulá-los "UMAP 1/2" sugeria uma
    # interpretabilidade que não existe, e é erro comum lê-los como se fossem
    # componentes principais.
    ax.set_xlabel(f"Componente 1 da projeção {method_name}  (eixo sem unidade)",
                  fontsize=9.5)
    ax.set_ylabel(f"Componente 2 da projeção {method_name}  (eixo sem unidade)",
                  fontsize=9.5)
    ax.set_xticks([])
    ax.set_yticks([])
    nota = ("Somente a proximidade entre pontos é interpretável; a posição "
            "absoluta e a escala dos eixos, não.")
    if acordo_fronteira is not None:
        nota += ("\nA fronteira de decisão real é um hiperplano no espaço de "
                 "256-D; a reta cinza é a melhor aproximação dela nesta projeção.")
    if acordo_fronteira is not None and acordo_classes is not None:
        nota += ("\nEntre as duas retas ficam os casos em que o modelo decide "
                 "com confiança e a histopatologia discorda.")
    fig.text(0.5, 0.005, nota, ha="center", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.018 * (nota.count("\n") + 1) + 0.006, 1, 1))
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_knn_panel(
    query_path: str | Path,
    query_prob: float,
    query_target: int,
    neighbors: list[dict[str, Any]],
    save_path: str | Path,
) -> Path:
    """Consulta + os k vizinhos mais próximos no espaço latente, lado a lado.

    Responde "este caso foi classificado assim porque se parece com estes N
    casos anteriores" — a forma de explicação mais próxima do raciocínio
    clínico por analogia, e a única deste pacote que não depende de pixel.
    """
    from .utils import load_rgb

    inv_label = {0: "negativo/baixo grau", 1: "alto grau/câncer", -1: "sem rótulo"}
    panels: list[tuple[str, Any, str]] = [(
        "image", load_rgb(query_path),
        f"CONSULTA\nP(alto grau) = {query_prob:.3f}\nrótulo real: "
        f"{inv_label.get(query_target, '?')}",
    )]
    for rank, nb in enumerate(neighbors, start=1):
        panels.append((
            "image", load_rgb(nb["image_path"]),
            f"#{rank}  similaridade = {nb['similarity']:.3f}\n"
            f"P(alto grau) = {nb['probability']:.3f}\n"
            f"rótulo real: {inv_label.get(nb['target'], '?')}"
            f"{'  [caso ' + str(nb['patient_id']) + ']' if nb.get('patient_id') else ''}",
        ))
    dummy_rgb = panels[0][1]
    return _grid(panels, dummy_rgb,
                f"Casos mais semelhantes no espaço latente (k={len(neighbors)})",
                Path(save_path), ncols_max=min(len(panels), 4))


def save_exemplars_summary(
    explanations: dict[str, dict[str, Any]],
    primary: str,
    save_path: str | Path,
) -> Path:
    """Painel-resumo 2x2 com um exemplar por tipo de classificacao."""
    titles = {
        "TP": "Verdadeiro Positivo (TP)", "TN": "Verdadeiro Negativo (TN)",
        "FP": "Falso Positivo (FP)", "FN": "Falso Negativo (FN)",
    }
    colors = {"TP": "green", "TN": "steelblue", "FP": "crimson", "FN": "darkorange"}

    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    for ax, outcome in zip(axes.flatten(), ["TP", "TN", "FP", "FN"]):
        exp = explanations.get(outcome)
        if exp is not None and primary in (exp.get("cams") or {}):
            # O resumo usa o merge total: e a imagem mais informativa por caso,
            # com as caixas de cada metodo e a de consenso sobrepostas.
            ax.imshow(build_total_merge(exp))
            leak = exp["metrics"].get(f"roi_leakage_{primary}", float("nan"))
            ax.set_title(
                f"{titles[outcome]}\nPredito: {exp['pred_label']}\n"
                f"Real: {exp['true_label']}\n"
                f"P(alto grau) = {exp['prob']:.3f}  |  fora-ROI = {leak:.1%}  |  "
                f"{len(exp.get('regions') or [])} regiao(oes)",
                color=colors[outcome], fontsize=10, pad=6,
            )
        else:
            ax.set_title(f"{titles[outcome]}\n(sem exemplar no conjunto de teste)",
                         color="gray", fontsize=10)
        ax.axis("off")

    fig.suptitle(f"{primary} — Um Exemplar por Tipo de Classificacao", fontsize=15)
    plt.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
