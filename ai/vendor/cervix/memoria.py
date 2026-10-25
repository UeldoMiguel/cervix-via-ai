"""Quanto lote cabe nesta GPU — medido, não estimado.

Existe porque o padrão do projeto (EfficientNet-B4 a 384px) não cabe numa GPU
de 6 GB com lote 8, e a falha só aparecia como um traceback de `conv2d` depois
de vários minutos de treino. Medido nesta máquina (GTX 1660 SUPER, 6 GB):

    B4 @384 lote 16 .... estoura
    B4 @384 lote 8 ..... estoura
    B4 @384 lote 4 ..... 2,76 GB     cabe com folga
    B3 @384 lote 16 .... estoura
    B3 @300 lote 8 ..... 3,35 GB

A resposta do projeto NÃO é reduzir o lote e seguir: é usar o que cabe como
MICRO-lote e reconstruir o lote pedido por acumulação de gradiente. O passo do
otimizador continua sendo dado sobre o número de amostras pedido, então a
trajetória de treino é a mesma; só o BatchNorm passa a ver menos amostras por
vez, o que deixa as estatísticas mais ruidosas mas NÃO as corrompe.

Alternativa descartada: gradient checkpointing manteria o lote inteiro em
memória parecida e sem custo de tempo (medido 0,92x). Mas ele recomputa o
forward, e nesta rede isso faz 65 das 96 camadas de BatchNorm atualizarem as
estatísticas de corrida DUAS vezes por passo — verificado contando
`num_batches_tracked`. Compensar por momentum global não resolve, porque as 31
camadas do último segmento continuam atualizando uma vez só. Neste projeto
BatchNorm corrompido já custou um treino inteiro (AMP, 7% de acurácia), então
a escolha aqui é a que não mexe na semântica dele.
"""

from __future__ import annotations

import gc
from typing import Callable

import torch
import torch.nn as nn

#: Fração da GPU que o passo de teste pode ocupar. A folga existe porque
#: `cudnn.benchmark` escolhe algoritmos com workspaces maiores durante o treino
#: de verdade, e a placa também serve o vídeo. Caber justo no teste não é caber.
FOLGA = 0.85

#: Passos do teste. UM passo não reproduz o pico real: na segunda iteração
#: convivem os blocos ainda em cache da anterior, o estado do Adam (que só
#: nasce no primeiro `step`) e os novos ativados. Medido: o lote 8 passava no
#: primeiro passo e estourava no segundo.
PASSOS_DE_TESTE = 3


def micro_lote_que_cabe(
    construir: Callable[[], nn.Module],
    image_size: int,
    batch_size: int,
    device: torch.device,
    n_saidas: int = 1,
) -> int:
    """Maior micro-lote (potência de 2 abaixo de `batch_size`) que sobrevive.

    `construir` devolve o modelo já com a cabeça final — a forma da saída muda
    o consumo, e testar com outra cabeça daria um número que não vale.

    O teste é um passo REAL: forward, backward e `step` do otimizador. Só o
    forward caberia e daria falso positivo, porque o pico acontece no backward,
    com os ativados de todas as camadas ainda vivos.
    """
    if device.type != "cuda":
        return batch_size

    total = torch.cuda.get_device_properties(device).total_memory
    micro = batch_size
    while micro >= 1:
        modelo = otimizador = entrada = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            modelo = construir().to(device)
            otimizador = torch.optim.AdamW(modelo.parameters(), lr=1e-4)
            criterio = (nn.BCEWithLogitsLoss() if n_saidas == 1
                        else nn.CrossEntropyLoss())
            torch.cuda.reset_peak_memory_stats(device)
            for _ in range(PASSOS_DE_TESTE):
                entrada = torch.randn(micro, 3, image_size, image_size,
                                      device=device)
                saida = modelo(entrada)
                if n_saidas == 1:
                    alvo = torch.randint(0, 2, saida.shape,
                                         device=device).float()
                else:
                    alvo = torch.randint(0, n_saidas, (micro,), device=device)
                otimizador.zero_grad(set_to_none=True)
                criterio(saida, alvo).backward()
                otimizador.step()
            if torch.cuda.max_memory_allocated(device) <= FOLGA * total:
                return micro
        except torch.OutOfMemoryError:
            pass
        finally:
            del modelo, otimizador, entrada
            gc.collect()
            torch.cuda.empty_cache()
        micro //= 2

    raise torch.OutOfMemoryError(
        f"Nem lote 1 a {image_size}px cabe nesta GPU "
        f"({total / 2**30:.1f} GB). Reduza --image-size ou troque de "
        f"--architecture.")


def plano_de_lote(construir, image_size, batch_size, device,
                  n_saidas: int = 1) -> tuple[int, int]:
    """(micro-lote, passos de acumulação) para honrar `batch_size` efetivo."""
    micro = micro_lote_que_cabe(construir, image_size, batch_size, device,
                                n_saidas)
    acumulacao = max(1, batch_size // max(micro, 1))
    if micro < batch_size:
        print(f"  Lote {batch_size} nao cabe nesta GPU. Usando micro-lote "
              f"{micro} x {acumulacao} passos de acumulacao = lote efetivo "
              f"{micro * acumulacao}.")
    return micro, acumulacao
