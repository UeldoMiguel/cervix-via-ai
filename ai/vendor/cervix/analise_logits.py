"""Análise de logits e calibração a partir das predições de um ou mais modelos.

Alimenta duas telas do painel — LOGITS e CALIBRAÇÃO — com a MESMA execução,
porque as duas leem da mesma tabela de predições e separá-las em dois
comandos faria o usuário rodar o modelo duas vezes pelo mesmo número.

A distinção que organiza o módulo inteiro:

    DISCRIMINAÇÃO  o modelo ORDENA bem? (ROC-AUC)
    CALIBRAÇÃO     as probabilidades são LITERAIS? (Brier, ECE, confiabilidade)

São propriedades independentes: dividir todas as probabilidades por 2
preserva a AUC exatamente e destrói a calibração. Um modelo pode ordenar
muito bem e ainda assim dizer "92%" para casos que acertam 60% das vezes —
e é a segunda propriedade que decide se a saída pode ser mostrada a um
clínico como probabilidade.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from .config import (DEFAULT_DATA_DIR, DEFAULT_MANIFEST, DEFAULT_OUTPUT_DIR,
                     ROI_MANUAL_DIR, pasta_roi)
from .data.dataset import load_manifest
from .data.transforms import build_transforms
from .inference import load_checkpoint_model
from .utils import ensure_dir, write_json

COR_NEG, COR_POS = "#1976D2", "#C62828"
COR_LINHA, COR_SUAVE = "#37474F", "#90A4AE"


# ---------------------------------------------------------------- predição
@torch.no_grad()
def _prever(checkpoint: str | Path, itens: list[tuple[str, int, Path]],
            device_name: str = "auto") -> pd.DataFrame:
    """Logit bruto, logit calibrado e probabilidades de cada imagem.

    Guarda o LOGIT, não só a probabilidade: é nele que a temperatura age, e
    o boxplot por modelo só é comparável em logits — probabilidades vivem
    espremidas contra 0 e 1 e escondem a diferença de escala entre modelos.
    """
    modelo, ckpt, device = load_checkpoint_model(checkpoint, device_name)
    transform = build_transforms(int(ckpt["image_size"]))["eval"]
    temperatura = float(ckpt.get("temperature", 1.0)) or 1.0
    limiar = float(ckpt.get("threshold", 0.5))

    linhas = []
    for pid, alvo, caminho in itens:
        with Image.open(caminho) as img:
            tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
        logit = float(modelo(tensor).squeeze().item())
        logit_cal = logit / max(temperatura, 1e-3)
        linhas.append({
            "patient_id": pid,
            "image_path": str(caminho),
            "target": int(alvo),
            "logit": logit,
            "logit_calibrado": logit_cal,
            "prob": float(1 / (1 + np.exp(-logit))),
            "prob_calibrada": float(1 / (1 + np.exp(-logit_cal))),
        })
    del modelo
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tabela = pd.DataFrame(linhas)
    tabela["arquitetura"] = ckpt["architecture"]
    tabela["temperatura"] = temperatura
    tabela["limiar"] = limiar
    return tabela


def _erro_confianca(prob: np.ndarray, alvo: np.ndarray) -> np.ndarray:
    """|p − y|: quão longe a confiança ficou da verdade.

    Escolhido em vez de "errou/acertou" porque ordena por GRAVIDADE: um caso
    de alto grau com p=0,02 (erro 0,98) é muito pior que outro com p=0,45
    (erro 0,55), embora os dois sejam falsos negativos no limiar 0,5. É essa
    ordenação que a tabela dos 20 piores precisa.
    """
    return np.abs(prob - alvo)


# --------------------------------------------------------------- métricas
def _ece(prob: np.ndarray, alvo: np.ndarray, n_faixas: int = 10) -> tuple[float, list[dict]]:
    """Expected Calibration Error + os dados do diagrama de confiabilidade.

    Faixas de largura fixa. Uma faixa VAZIA não entra na média — incluí-la
    como erro zero inflaria artificialmente a calibração de um modelo que
    simplesmente nunca emite aquela faixa de probabilidade.
    """
    bordas = np.linspace(0.0, 1.0, n_faixas + 1)
    faixas, erro_total = [], 0.0
    for i in range(n_faixas):
        lo, hi = bordas[i], bordas[i + 1]
        dentro = (prob >= lo) & (prob < hi if i < n_faixas - 1 else prob <= hi)
        n = int(dentro.sum())
        if n == 0:
            faixas.append({"lo": lo, "hi": hi, "n": 0,
                           "confianca": float("nan"), "acerto": float("nan")})
            continue
        confianca = float(prob[dentro].mean())
        acerto = float(alvo[dentro].mean())
        erro_total += (n / len(prob)) * abs(confianca - acerto)
        faixas.append({"lo": float(lo), "hi": float(hi), "n": n,
                       "confianca": confianca, "acerto": acerto})
    return float(erro_total), faixas


def _metricas(tabela: pd.DataFrame, coluna_prob: str) -> dict:
    from sklearn.metrics import brier_score_loss, roc_auc_score
    y = tabela["target"].to_numpy()
    p = tabela[coluna_prob].to_numpy()
    ece, faixas = _ece(p, y)
    saida = {
        "n": int(len(y)),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece,
        "confianca_media": float(p.mean()),
        "acerto_medio": float(y.mean()),
        "faixas": faixas,
    }
    if 0 < y.sum() < len(y):
        saida["roc_auc"] = float(roc_auc_score(y, p))
    return saida


# ---------------------------------------------------------------- figuras
def _fig(destino: Path, fig) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destino


def grafico_boxplot_logits(tabela: pd.DataFrame, destino: Path) -> Path:
    """Distribuição dos logits por modelo, separada por classe.

    Em logits e não em probabilidades: a sigmoid comprime tudo contra 0 e 1,
    e dois modelos com separação muito diferente podem parecer iguais depois
    dela. A distância entre as duas caixas de um modelo é a separação que
    ele de fato produz.
    """
    modelos = list(dict.fromkeys(tabela["modelo"]))
    fig, ax = plt.subplots(figsize=(max(7, 1.9 * len(modelos) + 3), 5.6))
    largura = 0.34
    for i, modelo in enumerate(modelos):
        sub = tabela[tabela["modelo"] == modelo]
        for deslocamento, classe, cor in ((-largura / 2 - 0.03, 0, COR_NEG),
                                          (largura / 2 + 0.03, 1, COR_POS)):
            vals = sub[sub["target"] == classe]["logit"].to_numpy()
            if not len(vals):
                continue
            bp = ax.boxplot([vals], positions=[i + deslocamento], widths=largura,
                            patch_artist=True, showfliers=False,
                            medianprops=dict(color="white", linewidth=1.6))
            bp["boxes"][0].set(facecolor=cor, alpha=0.75, edgecolor=cor)
            # Pontos individuais por cima: com n pequeno, a caixa sozinha
            # esconde quantas observações a sustentam.
            jitter = (np.random.default_rng(0).random(len(vals)) - 0.5) * largura * 0.7
            ax.scatter(i + deslocamento + jitter, vals, s=11, color=cor,
                       alpha=0.5, edgecolors="none", zorder=3)

    ax.axhline(0.0, color=COR_LINHA, linestyle="--", linewidth=1.2, alpha=0.7)
    ax.text(len(modelos) - 0.45, 0.06, "logit 0  =  p 0,50", fontsize=8,
            color=COR_LINHA, ha="right")
    ax.set_xticks(range(len(modelos)))
    ax.set_xticklabels(modelos, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("Logit (saída bruta, antes da sigmoid)")
    ax.set_title("Distribuição dos logits por modelo e classe verdadeira", fontsize=11)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=COR_NEG, alpha=0.75, label="negativo/baixo grau"),
                       Patch(facecolor=COR_POS, alpha=0.75, label="alto grau/câncer")],
              fontsize=9, loc="best")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return _fig(destino, fig)


def grafico_histograma(tabela: pd.DataFrame, coluna: str, destino: Path,
                       limiar: float | None = None) -> Path:
    """Histograma das probabilidades, empilhado por classe verdadeira."""
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    faixas = np.linspace(0, 1, 26)
    for classe, cor, rotulo in ((0, COR_NEG, "negativo/baixo grau"),
                                (1, COR_POS, "alto grau/câncer")):
        vals = tabela[tabela["target"] == classe][coluna].to_numpy()
        if len(vals):
            ax.hist(vals, bins=faixas, alpha=0.62, color=cor, label=rotulo,
                    edgecolor="white", linewidth=0.5)
    if limiar is not None:
        ax.axvline(limiar, color=COR_LINHA, linestyle="--", linewidth=1.8)
        ax.text(limiar, ax.get_ylim()[1] * 0.97, f" limiar {limiar:.2f}",
                fontsize=9, color=COR_LINHA, va="top")
    ax.set_xlabel("Probabilidade prevista de alto grau")
    ax.set_ylabel("Número de imagens")
    ax.set_title("Distribuição das probabilidades por classe verdadeira", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return _fig(destino, fig)


def grafico_dispersao(tabela: pd.DataFrame, coluna: str, destino: Path,
                      limiar: float | None = None) -> Path:
    """Swarm por classe: cada imagem é um ponto, com dispersão horizontal.

    Mostra o que o histograma agrega: quantos casos vivem na zona cinzenta e
    quantos estão nos extremos. Com n pequeno, ver os pontos individuais é
    mais honesto que ver barras.
    """
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    rng = np.random.default_rng(0)
    for classe, cor, rotulo in ((0, COR_NEG, "negativo/baixo grau"),
                                (1, COR_POS, "alto grau/câncer")):
        vals = tabela[tabela["target"] == classe][coluna].to_numpy()
        if not len(vals):
            continue
        # Espalhamento proporcional à densidade local, para pontos próximos
        # não se sobreporem — um "swarm" simples sem dependência extra.
        ordem = np.argsort(vals)
        espalha = np.zeros(len(vals))
        passo = 0.055
        for posicao, idx in enumerate(ordem):
            vizinhos = np.abs(vals - vals[idx]) < 0.02
            espalha[idx] = ((posicao % int(max(2, vizinhos.sum()))) -
                            max(1, vizinhos.sum()) / 2) * passo
        espalha += (rng.random(len(vals)) - 0.5) * 0.02
        ax.scatter(espalha + classe, vals, s=34, color=cor, alpha=0.7,
                   edgecolors="white", linewidths=0.4, label=rotulo)
    if limiar is not None:
        ax.axhline(limiar, color=COR_LINHA, linestyle="--", linewidth=1.8)
        ax.text(1.48, limiar, f"limiar {limiar:.2f}", fontsize=9,
                color=COR_LINHA, va="bottom", ha="right")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["negativo/baixo grau", "alto grau/câncer"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Probabilidade prevista de alto grau")
    ax.set_title("Cada imagem, por classe verdadeira", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return _fig(destino, fig)


def grafico_confiabilidade(faixas: list[dict], destino: Path,
                           ece: float, brier: float, titulo_extra: str = "") -> Path:
    """Diagrama de confiabilidade: previsto x observado, faixa a faixa.

    A diagonal é a calibração perfeita. Acima dela o modelo é SUBconfiante;
    abaixo, SUPERconfiante — que é o desvio típico de redes profundas, e o
    que o temperature scaling corrige.
    """
    # `gridspec_kw` com hspace fixo é incompatível com tight_layout; o
    # subplots_adjust no fim faz o mesmo sem o aviso.
    fig, (ax, ax_n) = plt.subplots(
        2, 1, figsize=(6.8, 7.4), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]})

    ax.plot([0, 1], [0, 1], linestyle="--", color=COR_SUAVE, linewidth=1.5,
            label="calibração perfeita")
    validas = [f for f in faixas if f["n"] > 0]
    if validas:
        x = [f["confianca"] for f in validas]
        y = [f["acerto"] for f in validas]
        n = np.array([f["n"] for f in validas], dtype=float)
        tamanho = 40 + 260 * (n / n.max())
        ax.plot(x, y, color=COR_POS, linewidth=1.6, zorder=2)
        ax.scatter(x, y, s=tamanho, color=COR_POS, alpha=0.8,
                   edgecolors="white", linewidths=1.0, zorder=3,
                   label="observado (área = nº de casos)")
        for f in validas:
            ax.plot([f["confianca"], f["confianca"]], [f["confianca"], f["acerto"]],
                    color=COR_POS, alpha=0.3, linewidth=1.0, zorder=1)

    ax.set_ylabel("Fração REAL de positivos na faixa")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(f"Diagrama de confiabilidade{titulo_extra}\n"
                 f"ECE = {ece:.3f}   ·   Brier = {brier:.3f}", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)
    ax.text(0.98, 0.06, "abaixo da diagonal = superconfiante", fontsize=8,
            color=COR_SUAVE, ha="right")

    ax_n.bar([f["confianca"] for f in validas] or [0],
             [f["n"] for f in validas] or [0], width=0.07,
             color=COR_SUAVE, alpha=0.85)
    ax_n.set_xlabel("Probabilidade média prevista na faixa")
    ax_n.set_ylabel("nº")
    ax_n.grid(axis="y", alpha=0.25)
    fig.subplots_adjust(hspace=0.08, left=0.12, right=0.97, top=0.90, bottom=0.08)
    return _fig(destino, fig)


# -------------------------------------------------- Grad-CAM por método
def cams_por_metodo(
    checkpoint: str | Path,
    image_path: str | Path,
    output_dir: str | Path,
    metodos: list[str] | None = None,
    device_name: str = "auto",
    roi_dir: str | Path | None = None,
) -> dict:
    """Um mapa POR MÉTODO **e** o painel combinado, para a mesma imagem.

    Produz três coisas a partir de UMA passada:

        1. `cam_<metodo>.png`  — um arquivo por método, em tamanho cheio;
        2. `<nome>_xai.png`    — o painel combinado (ROI, acetobranco, cada
                                 CAM, fusão, consenso, gradientes integrados);
        3. `<nome>_merge.png`  — todas as metodologias sobrepostas numa imagem.

    O painel responde "qual é o quadro geral"; os arquivos individuais
    respondem "como este método específico se comporta", que a grade do
    painel não deixa ver em tamanho útil. São perguntas diferentes, e é por
    isso que os dois existem.

    `explain_image` é chamado UMA vez e já calcula todos os CAMs; os
    overlays individuais são desenhados a partir desses mesmos mapas. Calcular
    de novo por método dobraria o custo pelo mesmo resultado — e o Score-CAM
    sozinho faz um forward por canal.
    """
    import cv2

    from cervix_xai.config import CLASS_AGNOSTIC, XAIConfig
    from cervix_xai.pipeline import explain_image
    from cervix_xai.roi import find_roi_mask_for
    from cervix_xai.utils import overlay_heatmap, to_uint8
    from cervix_xai.viz import build_total_merge, save_explanation_panel

    metodos = metodos or ["gradcam", "hirescam", "xgradcam", "gradcam++",
                          "layercam", "eigencam", "scorecam"]
    modelo, ckpt, device = load_checkpoint_model(checkpoint, device_name)
    arquitetura = ckpt["architecture"]
    limiar = float(ckpt.get("threshold", 0.5))
    temperatura = float(ckpt.get("temperature", 1.0)) or 1.0

    caminho = Path(image_path)
    output_dir = ensure_dir(output_dir)
    cfg = XAIConfig(methods=tuple(metodos))

    # O painel usa a ROI para medir vazamento de atenção, então de onde ela
    # vem muda o número: uma ROI frouxa, que inclui espéculo e parede, conta
    # como "dentro" atenção que está fora do colo e SUBESTIMA o vazamento.
    # `pasta_roi` prefere a correção humana quando ela existe para esta
    # imagem e cai na automática quando não existe.
    if roi_dir is None:
        roi_dir = pasta_roi(caminho)
    roi = find_roi_mask_for(caminho, roi_dir) if Path(roi_dir).is_dir() else None

    # A origem vem da PASTA, não de `resolve_roi`: ele chama de "manual"
    # qualquer máscara vinda de arquivo, o que era verdade quando só existia
    # uma pasta e deixou de ser quando o gerador automático ganhou a sua. Com
    # três estados, o painel diz o que de fato aconteceu.
    if roi is None:
        origem_roi = "heuristica"
    elif Path(roi_dir).name == ROI_MANUAL_DIR.name:
        origem_roi = "manual"
    else:
        origem_roi = "automatica"

    print(f"Grad-CAM por método | {caminho.name}")
    explicacao = explain_image(
        model=modelo, image_path=caminho, image_size=int(ckpt["image_size"]),
        architecture=arquitetura, device=device,
        build_transforms_fn=build_transforms, threshold=limiar,
        config=cfg, roi_mask=roi)

    logit = float(np.log(explicacao["prob"] / (1 - explicacao["prob"]))) \
        if 0 < explicacao["prob"] < 1 else 0.0
    prob = float(explicacao["prob"])
    print(f"  logit {logit:+.3f} | p {prob:.3f} | direção "
          f"{explicacao['explained_direction']}")

    imagem = to_uint8(explicacao["image_rgb"])
    cams = explicacao.get("cams") or {}

    # ---- 1. um arquivo por método ----
    saida: dict[str, str] = {}
    for metodo, mapa in cams.items():
        mapa = cv2.resize(mapa, (imagem.shape[1], imagem.shape[0]))
        destino = output_dir / f"cam_{metodo.replace('+', 'p')}.png"
        Image.fromarray(overlay_heatmap(imagem, mapa, alpha=0.42)).save(destino)
        saida[metodo] = str(destino)
        marca = "  [agnóstico de classe — controle]" if metodo in CLASS_AGNOSTIC else ""
        print(f"  {metodo:<12} OK{marca}")
    falhas = {m: "não produzido" for m in metodos if m not in cams}
    for m in falhas:
        print(f"  {m:<12} FALHOU")

    # ---- 2. painel combinado (o que o comando `xai` gerava) ----
    painel = save_explanation_panel(
        explicacao, output_dir / f"{caminho.stem}_xai.png",
        suptitle=f"{caminho.name}  |  {arquitetura}  |  logit {logit:+.3f}  |  "
                 f"p {prob:.3f}  |  limiar {limiar:.2f}")
    print(f"  painel combinado: {Path(painel).name}")

    # ---- 3. merge de todas as metodologias ----
    caminho_merge = output_dir / f"{caminho.stem}_merge.png"
    Image.fromarray(build_total_merge(explicacao)).save(caminho_merge)
    print(f"  merge: {caminho_merge.name}")

    del modelo
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    resumo = {
        "image_path": str(caminho), "checkpoint": str(checkpoint),
        "arquitetura": arquitetura, "logit": logit, "prob": prob,
        "limiar": limiar, "temperatura": temperatura,
        "direcao": explicacao["explained_direction"],
        "roi_origem": origem_roi,
        "roi_dir": str(roi_dir),
        "mapas": saida, "falhas": falhas,
        "agnosticos": sorted(CLASS_AGNOSTIC),
        "painel": str(painel), "merge": str(caminho_merge),
        "metricas": {k: v for k, v in (explicacao.get("metrics") or {}).items()
                     if isinstance(v, (int, float, str))},
    }
    write_json(output_dir / "cams_resumo.json", resumo)
    return resumo


# ------------------------------------------------------------ orquestração
def analisar(
    checkpoints: list[str | Path],
    manifest_path: str | Path = DEFAULT_MANIFEST,
    image_root: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    split: str = "test",
    device_name: str = "auto",
    n_piores: int = 20,
) -> dict:
    """Roda os checkpoints sobre um split e produz tabela, métricas e figuras."""
    manifesto = load_manifest(manifest_path)
    frame = manifesto if split == "all" else manifesto[manifesto["split"] == split]
    if frame.empty:
        raise ValueError(f"Split '{split}' vazio em {manifest_path}")

    image_root = Path(image_root)
    itens = [(str(r["patient_id"]), int(r["target"]), image_root / r["image_path"])
             for _, r in frame.iterrows()]
    output_dir = ensure_dir(output_dir)

    print(f"Análise de logits | split '{split}' | {len(itens)} imagens | "
          f"{len(checkpoints)} modelo(s)")

    partes = []
    for caminho in checkpoints:
        nome = Path(caminho).parent.name or Path(caminho).stem
        print(f"  {nome}...")
        t = _prever(caminho, itens, device_name)
        t["modelo"] = nome
        t["checkpoint"] = str(caminho)
        partes.append(t)
    tabela = pd.concat(partes, ignore_index=True)

    tabela["erro_confianca"] = _erro_confianca(
        tabela["prob_calibrada"].to_numpy(), tabela["target"].to_numpy())
    tabela["acertou"] = ((tabela["prob_calibrada"] >= tabela["limiar"]).astype(int)
                         == tabela["target"])

    csv_path = output_dir / f"logits_{split}.csv"
    tabela.to_csv(csv_path, index=False, encoding="utf-8")

    # ---- figuras ----
    figuras: dict[str, str] = {}
    figuras["boxplot"] = str(grafico_boxplot_logits(
        tabela, output_dir / "boxplot_logits.png"))

    resumo_modelos = {}
    for nome, sub in tabela.groupby("modelo", sort=False):
        limiar = float(sub["limiar"].iloc[0])
        seguro = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(nome))
        antes = _metricas(sub, "prob")
        depois = _metricas(sub, "prob_calibrada")
        resumo_modelos[str(nome)] = {
            "arquitetura": str(sub["arquitetura"].iloc[0]),
            # Guardado para a tela conseguir gerar o Grad-CAM do caso com o
            # MESMO modelo que produziu aquele logit — usar outro checkpoint
            # explicaria uma decisão que não é a da tabela.
            "checkpoint": str(sub["checkpoint"].iloc[0]),
            "temperatura": float(sub["temperatura"].iloc[0]),
            "limiar": limiar,
            "sem_calibracao": {k: v for k, v in antes.items() if k != "faixas"},
            "com_calibracao": {k: v for k, v in depois.items() if k != "faixas"},
        }
        figuras[f"histograma__{nome}"] = str(grafico_histograma(
            sub, "prob_calibrada", output_dir / f"histograma_{seguro}.png", limiar))
        figuras[f"dispersao__{nome}"] = str(grafico_dispersao(
            sub, "prob_calibrada", output_dir / f"dispersao_{seguro}.png", limiar))
        figuras[f"confiabilidade__{nome}"] = str(grafico_confiabilidade(
            depois["faixas"], output_dir / f"confiabilidade_{seguro}.png",
            depois["ece"], depois["brier"], f" — {nome}"))

    piores = (tabela.sort_values("erro_confianca", ascending=False)
              .head(n_piores)
              [["modelo", "patient_id", "image_path", "target", "logit",
                "prob_calibrada", "erro_confianca"]]
              .to_dict("records"))

    resumo = {
        "split": split, "n_imagens": len(itens),
        "csv": str(csv_path), "figuras": figuras,
        "modelos": resumo_modelos,
        "piores": piores,
    }
    caminho_resumo = output_dir / f"logits_{split}_resumo.json"
    write_json(caminho_resumo, resumo)

    print(f"\n{'modelo':<28}{'T':>6}{'AUC':>8}{'Brier':>9}{'ECE':>8}")
    for nome, m in resumo_modelos.items():
        d = m["com_calibracao"]
        print(f"{nome[:27]:<28}{m['temperatura']:>6.2f}"
              f"{d.get('roc_auc', float('nan')):>8.3f}{d['brier']:>9.3f}{d['ece']:>8.3f}")
    print(f"\nTabela:  {csv_path}\nResumo:  {caminho_resumo}")
    return resumo
