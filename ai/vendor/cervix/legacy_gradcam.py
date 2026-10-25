"""Grad-CAM vanilla e paineis de 5 vistas.

Mantido como fallback: se o pacote cervix_xai nao estiver disponivel, o
pipeline ainda produz mapas, com as limitacoes documentadas (sem direcao de
classe, sem consenso, sem restricao a ROI).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import INDEX_TO_LABEL
from .data.dataset import CervixImageDataset
from .data.transforms import build_transforms
from .models.build import _gradcam_target_layer
from .utils import ensure_dir
from .xai_bridge import cervix_xai

class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients: torch.Tensor | None = None
        self.activations: torch.Tensor | None = None
        self._handles: list = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def fwd(module, inp, out):
            self.activations = out.detach()

        def bwd(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(fwd))
        self._handles.append(self.target_layer.register_full_backward_hook(bwd))

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(self, tensor: torch.Tensor) -> np.ndarray:
        self.gradients = self.activations = None
        self.model.zero_grad()
        out = self.model(tensor)
        out.squeeze().backward()
        if self.gradients is None or self.activations is None:
            raise RuntimeError("Hooks não capturaram gradientes/ativações.")
        w = self.gradients.mean(dim=[0, 2, 3])
        cam = torch.zeros(self.activations.shape[2:],
                          device=self.activations.device, dtype=torch.float32)
        for i, wi in enumerate(w):
            cam += wi * self.activations[0, i]
        cam = torch.relu(cam)
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam.cpu().numpy()


def _overlay_heatmap(
    image_np: np.ndarray,
    heatmap: np.ndarray,
    bbox: tuple[int, int, int, int] | None = None,
    label: str = "",
) -> np.ndarray:
    if image_np.dtype != np.uint8:
        image_np = np.clip(image_np, 0, 255).astype(np.uint8)
    if image_np.ndim == 2:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
    elif image_np.shape[-1] == 4:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)

    hm_u8 = (np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8)
    hm_color = cv2.cvtColor(cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image_np, 0.6, hm_color, 0.4, 0)

    if bbox is not None:
        x0, y0, x1, y1 = bbox
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 255, 255), 2)
    if label:
        cv2.putText(overlay, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return overlay


def get_bbox(heatmap: np.ndarray, threshold: float = 0.5) -> tuple[int, int, int, int] | None:
    mask = heatmap >= threshold
    if not np.any(mask):
        return None
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _make_gradcam_5panel(
    img_np: np.ndarray,
    heatmap: np.ndarray,
    label: str,
    prob: float,
    suptitle: str = "",
    save_path: str | Path | None = None,
    regions: list | None = None,
) -> None:

    if img_np.dtype != np.uint8:
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)

    h, w = img_np.shape[:2]
    hm_resized = cv2.resize(heatmap, (w, h))
    hm_u8 = (np.clip(hm_resized, 0, 1) * 255).astype(np.uint8)
    hm_color = cv2.cvtColor(cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_np, 0.6, hm_color, 0.4, 0)

    YELLOW = (255, 220, 0)
    font, fscale, fthick = cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
    label_y = max(26, h // 20)

    # regions vem de cervix_xai.detect_lesion_regions: uma caixa por lesao,
    # ja restrita a ROI. O get_bbox abaixo e o fallback antigo — caixa unica do
    # min/max global, que no split de teste ancorava no canto em 67,6% dos casos.
    bbox = None if regions else get_bbox(hm_resized, threshold=0.5)

    def _draw(base: np.ndarray) -> np.ndarray:
        out = base.copy()
        if regions:
            out = cervix_xai.draw_regions(out, regions)
        elif bbox is not None:
            cv2.rectangle(out, (bbox[0], bbox[1]), (bbox[2], bbox[3]), YELLOW, 2)
        cv2.putText(out, label, (8, label_y), font, fscale, YELLOW, fthick, cv2.LINE_AA)
        return out

    panels = [img_np, hm_color, overlay, _draw(img_np), _draw(overlay)]
    titles = [
        "Imagem Original", "Grad-CAM Colorido", "Grad-CAM Sobreposto",
        "Bounding Box", "Heatmap + Bounding Box",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    for ax, panel, title in zip(axes.flat, panels, titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    axes.flat[5].set_visible(False)

    fig.suptitle(suptitle or f"GradCAM — {label} | P(alto grau) = {prob:.3f}", fontsize=14)
    plt.tight_layout()
    if save_path is not None:
        ensure_dir(Path(save_path).parent)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def generate_gradcam_for_image(
    model: nn.Module,
    image_path: str | Path,
    image_size: int,
    threshold: float,
    output_file: str | Path,
    device: torch.device,
    architecture: str,
) -> None:
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    tensor = build_transforms(image_size)["eval"](image).unsqueeze(0).to(device)

    with torch.no_grad():
        prob = float(torch.sigmoid(model(tensor).squeeze()).item())

    if cervix_xai is not None:
        # Grad-CAM++ é o mapa de rotina: discriminativo de classe e desenhado
        # para múltiplas ocorrências da mesma classe — lesão multifocal.
        # A direção acompanha a PREDIÇÃO: num falso negativo o que interessa é
        # a evidência que levou o modelo ao "negativo", que o Grad-CAM vanilla
        # (sempre o logit cru) não mostra.
        heatmap = cervix_xai.compute_cam(
            model, architecture, tensor,
            method="gradcam++", positive=bool(prob >= threshold),
        )
    else:
        target_layer = _gradcam_target_layer(model, architecture)
        gradcam = GradCAM(model, target_layer)
        heatmap = gradcam.generate(tensor)
        gradcam.remove_hooks()

    heatmap = cv2.resize(heatmap, (w, h))
    label = "Lesao Alto Grau/Cancer" if prob >= threshold else "Negativo/Baixo Grau"
    img_np = np.asarray(image.convert("RGB"))

    # Caixas por componente conexo, restritas ao tecido. Aqui so ha um metodo
    # (Grad-CAM++), entao min_methods=1; o consenso de 2 metodos so acontece
    # nos exemplares, onde o Score-CAM tambem roda.
    regions = None
    if cervix_xai is not None:
        regions = cervix_xai.detect_lesion_regions(
            heatmap,
            roi_mask=cervix_xai.estimate_cervix_roi(img_np),
            min_methods=1,
        )

    _make_gradcam_5panel(img_np, heatmap, label, prob,
                         save_path=output_file, regions=regions)


def generate_gradcam_exemplars(
    model: nn.Module,
    manifest: pd.DataFrame,
    image_root: Path,
    image_size: int,
    threshold: float,
    output_dir: Path,
    device: torch.device,
    architecture: str,
    case_ids: list[str],
    case_targets: np.ndarray,
    case_probabilities: np.ndarray,
) -> None:
  
    ensure_dir(output_dir)
    preds = (case_probabilities >= threshold).astype(int)

    indices = np.arange(len(case_ids))
    categories = {
        "TP": indices[(case_targets == 1) & (preds == 1)],
        "TN": indices[(case_targets == 0) & (preds == 0)],
        "FP": indices[(case_targets == 0) & (preds == 1)],
        "FN": indices[(case_targets == 1) & (preds == 0)],
    }
    pick = {
        "TP": lambda ix: ix[np.argmax(case_probabilities[ix])],
        "TN": lambda ix: ix[np.argmin(case_probabilities[ix])],
        "FP": lambda ix: ix[np.argmax(case_probabilities[ix])],
        "FN": lambda ix: ix[np.argmin(case_probabilities[ix])],
    }

    panels: dict[str, dict] = {}
    subtitles: dict[str, str] = {}

    model.eval()
    for outcome, idx_array in categories.items():
        if len(idx_array) == 0:
            continue
        chosen = pick[outcome](idx_array)
        pid = case_ids[chosen]
        prob = float(case_probabilities[chosen])
        true_label = INDEX_TO_LABEL[int(case_targets[chosen])]
        pred_label = INDEX_TO_LABEL[int(preds[chosen])]

        patient_rows = manifest[manifest["patient_id"] == pid]
        if patient_rows.empty:
            continue
        img_path = image_root / patient_rows.iloc[0]["image_path"]
        image = Image.open(img_path).convert("RGB")
        w, h = image.size
        tensor = build_transforms(image_size)["eval"](image).unsqueeze(0).to(device)
        target_layer = _gradcam_target_layer(model, architecture)
        gradcam = GradCAM(model, target_layer)
        heatmap = gradcam.generate(tensor)
        gradcam.remove_hooks()
        heatmap = cv2.resize(heatmap, (w, h))
        img_np = np.asarray(image.convert("RGB"))
        overlay = _overlay_heatmap(img_np, heatmap)
        panels[outcome] = {
            "img_np": img_np,
            "heatmap": heatmap,
            "overlay": overlay,
            "prob": prob,
            "pred_label": pred_label,
            "true_label": true_label,
        }
        subtitles[outcome] = (
            f"Predito: {pred_label}\nReal: {true_label}\n"
            f"P(alto grau) = {prob:.3f}"
        )

    titles_map = {
        "TP": "Verdadeiro Positivo (TP)",
        "TN": "Verdadeiro Negativo (TN)",
        "FP": "Falso Positivo (FP)",
        "FN": "Falso Negativo (FN)",
    }
    colors_map = {"TP": "green", "TN": "steelblue", "FP": "crimson", "FN": "darkorange"}

    # --- Painel 5-view individual por categoria ---
    for outcome, panel_data in panels.items():
        hm_path = output_dir / f"gradcam_{outcome.lower()}_5panel.png"
        _make_gradcam_5panel(
            panel_data["img_np"],
            panel_data["heatmap"],
            panel_data["pred_label"],
            panel_data["prob"],
            suptitle=(
                f"[{titles_map[outcome]}]  Predito: {panel_data['pred_label']}  |  "
                f"Real: {panel_data['true_label']}  |  P(alto grau) = {panel_data['prob']:.3f}"
            ),
            save_path=hm_path,
        )
        print(f"  GradCAM 5-panel [{outcome}]: {hm_path}")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    axes = axes.flatten()

    for ax, outcome in zip(axes, ["TP", "TN", "FP", "FN"]):
        if outcome in panels:
            ax.imshow(panels[outcome]["overlay"])
            ax.set_title(
                f"{titles_map[outcome]}\n{subtitles[outcome]}",
                color=colors_map[outcome], fontsize=11, pad=6,
            )
        else:
            ax.set_title(f"{titles_map[outcome]}\n(sem exemplar no conjunto de teste)",
                         color="gray", fontsize=10)
        ax.axis("off")

    fig.suptitle("GradCAM — Um Exemplar por Tipo de Classificação", fontsize=15)
    plt.tight_layout()
    out_path = output_dir / "gradcam_exemplars_panel.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Painel GradCAM resumo salvo: {out_path}")


def generate_gradcam_dataset(
    model: nn.Module,
    manifest: pd.DataFrame,
    image_root: str | Path,
    image_size: int,
    threshold: float,
    output_dir: Path,
    device: torch.device,
    architecture: str,
) -> None:
    img_dir = ensure_dir(output_dir / "gradcam_images")
    dataset = CervixImageDataset(
        manifest, image_root=image_root,
        transform=build_transforms(image_size)["eval"],
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    model.eval()
    for idx, (_, _, patient_id) in enumerate(tqdm(loader, desc="Gerando Grad-CAM")):
        pid_str = str(patient_id[0])
        img_name = Path(dataset.manifest.iloc[idx]["image_path"]).stem
        out_file = img_dir / f"{pid_str}_{img_name}_gradcam.png"
        generate_gradcam_for_image(
            model,
            dataset.image_root / dataset.manifest.iloc[idx]["image_path"],
            image_size, threshold, out_file, device, architecture,
        )
