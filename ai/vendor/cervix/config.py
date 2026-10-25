"""Constantes, caminhos padrao e mapas de rotulo."""

from __future__ import annotations

from pathlib import Path

#: Raiz do PROJETO, nao a pasta do pacote: os dados e as saidas ficam ao
#: lado de cervix_train.py. Apontar para dentro de cervix/ fazia todo
#: comando sem --manifest procurar em cervix/data/iarc/, que nao existe.
SCRIPT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_IARC_ZIP = Path(r"C:\Users\ueldo\Desktop\IARC EXAME VISUAL.zip")
DEFAULT_DATA_DIR = SCRIPT_DIR / "data" / "iarc"
#: Acervo COMPLETO (913 imagens, todas as modalidades — não só "after acetic
#: acid"). Sem rótulo utilizável para classificação, mas serve de base para
#: pré-treino auto-supervisionado: aprende textura/forma de colposcopia antes
#: do ajuste fino nas 293 imagens rotuladas.
DEFAULT_ACERVO_DIR = SCRIPT_DIR / "IARC EXAME VISUAL - VIA"
#: Tabela de TIPO de cada imagem do acervo (Type, Sort, por Case Number). É o
#: que falta no manifesto — ele só guarda "After acetic acid" — e é o que
#: permite parear cada imagem rotulada com a vista "antes" do mesmo caso.
DEFAULT_TYPES_XLSX = SCRIPT_DIR / "Cases - Images.xlsx"
#: Subcritérios do escore de Swede (Aceto uptake, Margins, Vessels, Lesion
#: size, Iodine uptake) por caso — o alvo multi-rótulo em cervix/data/swede.py.
DEFAULT_META_XLSX = SCRIPT_DIR / "Cases Meta data.xlsx"
#: Tipo tratado como "antes do ácido": é o passo do protocolo que antecede a
#: aplicação (soro fisiológico, para limpar/umedecer o colo).
BEFORE_ACID_TYPE = "After normal saline"
DEFAULT_MANIFEST = DEFAULT_DATA_DIR / "manifest.csv"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs" / "arquivo_unico"
DEFAULT_CHECKPOINT = DEFAULT_OUTPUT_DIR / "best_model.pt"

#: Onde vivem as máscaras de ROI. São DUAS pastas, e a separação é o ponto:
#:
#:   roi_auto   -> saída do `roi-sam`, regenerável a qualquer momento.
#:   roi_manual -> correção humana na tela de anotação, insubstituível.
#:
#: Antes havia uma só, chamada `roi_manual`, e o gerador automático escrevia
#: dentro dela. O efeito prático foi que 293 máscaras automáticas passaram a
#: ser relatadas como "ROI: manual" em todo painel de XAI, sem que ninguém
#: tivesse anotado nada. Com as pastas separadas, a origem da máscara é um
#: fato de onde ela está, e não uma suposição.
ROI_AUTO_DIR = SCRIPT_DIR / "outputs" / "roi_auto"
ROI_MANUAL_DIR = SCRIPT_DIR / "outputs" / "roi_manual"


def pasta_roi(image_path=None) -> Path:
    """Pasta de ROI a usar: a manual tem prioridade, por imagem.

    A prioridade é POR IMAGEM, não por pasta: quem revisar 20 das 293 na tela
    de anotação fica com essas 20 revisadas e as outras 273 automáticas, em
    vez de ter de escolher entre revisar todas ou nenhuma.
    """
    if image_path is not None:
        manual = ROI_MANUAL_DIR / f"{Path(image_path).stem}.png"
        if manual.exists():
            return ROI_MANUAL_DIR
    return ROI_AUTO_DIR
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGE_TYPE = "After acetic acid"
LABEL_TO_INDEX = {
    "negative_or_low_grade": 0,
    "high_grade_or_cancer": 1,
}
INDEX_TO_LABEL = {v: k for k, v in LABEL_TO_INDEX.items()}
HIGH_GRADE_TERMS = (
    "hsil", "cin2", "cin3", "high-grade", "high grade",
    "carcinoma", "cancer", "invasion", "invasive", "adenocarcinoma",
)
