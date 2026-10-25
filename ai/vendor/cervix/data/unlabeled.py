"""Dataset sem rótulo, para pré-treino auto-supervisionado."""

from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from ..config import IMAGE_EXTENSIONS


def scan_images(root: str | Path) -> list[Path]:
    """Todas as imagens sob `root`, recursivo e em ordem estável."""
    root = Path(root)
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


class RotationDataset(Dataset):
    """Pretexto RotNet (Gidaris et al. 2018): prever a rotação aplicada.

    Não precisa de rótulo nenhum — só de imagens de colposcopia, que o acervo
    tem de sobra (913, contra 293 rotuladas). Força o backbone a aprender
    forma e textura de tecido cervical antes de ver qualquer diagnóstico, em
    vez de partir só dos pesos do ImageNet (fotos naturais, domínio bem
    diferente).

    Cada imagem gera UMA rotação por época, sorteada de novo a cada acesso —
    não são 4 cópias fixas, então o mesmo arquivo varia entre épocas.
    """

    def __init__(self, paths: list[Path], image_size: int):
        self.paths = paths
        self.image_size = image_size
        pad = int(image_size * 0.15)
        # Sem augmentation de cor aqui: o pretexto e' geometrico (rotacao), e
        # jitter de cor so acrescentaria ruido a uma tarefa que ja nao usa
        # cor nenhuma como sinal.
        from torchvision import transforms
        self._resize = transforms.Compose([
            transforms.Resize((image_size + pad, image_size + pad)),
            transforms.RandomCrop(image_size),
        ])
        self._to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as img:
            img = self._resize(img.convert("RGB"))
        # `random` global do modulo, nao um gerador guardado em `self`: um
        # gerador com estado fixo seria copiado IGUAL para cada worker do
        # DataLoader no Windows (spawn), sorteando a MESMA rotacao para a
        # mesma imagem em toda epoca. O modulo `random` e re-semeado pelo SO
        # a cada processo novo, entao cada worker varia de verdade.
        rotacao = random.randrange(4)
        if rotacao:
            img = img.rotate(90 * rotacao)
        return self._to_tensor(img), rotacao
