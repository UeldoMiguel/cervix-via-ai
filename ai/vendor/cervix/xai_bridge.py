"""Ponte opcional para o pacote de explicabilidade `cervix_xai`.

Centraliza o import guardado num lugar só: sem isto, cada módulo que usa
explicabilidade repetiria o try/except e o aviso sairia várias vezes.

O aviso é DELIBERADAMENTE barulhento. Sem o pacote, o treino roda inteiro e só
no fim se descobre que Score-CAM, Integrated Gradients, ROAD, restrição à ROI e
detecção de regiões não foram calculados.
"""

from __future__ import annotations

try:
    import cervix_xai
except ImportError:  # pragma: no cover
    cervix_xai = None
    print(
        "\n" + "!" * 78
        + "\n  ATENCAO: pacote cervix_xai NAO ENCONTRADO."
          "\n  A explicabilidade cai para Grad-CAM vanilla:"
          "\n    - sem Grad-CAM++, Score-CAM, Eigen-CAM (controle) e LayerCAM"
          "\n    - sem Integrated Gradients (evidencia assinada)"
          "\n    - sem ROAD, sem restricao a ROI e sem caixas por metodo"
          "\n    - subcomando 'xai' indisponivel"
          "\n  Coloque a pasta cervix_xai/ ao lado de cervix/ e rode de novo.\n"
        + "!" * 78 + "\n"
    )

__all__ = ["cervix_xai"]
