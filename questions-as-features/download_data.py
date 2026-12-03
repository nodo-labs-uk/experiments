"""Download the nine classification datasets and SciFact into data/ (about 460 MB). Run once before the experiment scripts."""

import urllib.request
from pathlib import Path

HF = "https://huggingface.co/datasets"
API = "https://huggingface.co/api/datasets"
FILES = {
    "civil_comments_validation.parquet": f"{API}/google/civil_comments/parquet/default/validation/0.parquet",
    "eurosat/train.parquet": f"{HF}/timm/eurosat-rgb/resolve/main/data/train-00000-of-00001.parquet",
    "eurosat/test.parquet": f"{HF}/timm/eurosat-rgb/resolve/main/data/test-00000-of-00001.parquet",
    "more/amazon_test.parquet": f"{HF}/fancyzhx/amazon_polarity/resolve/main/amazon_polarity/test-00000-of-00001.parquet",
    "more/banking77_train.parquet": f"{API}/PolyAI/banking77/parquet/default/train/0.parquet",
    "more/banking77_test.parquet": f"{API}/PolyAI/banking77/parquet/default/test/0.parquet",
    "more/fashion_train.parquet": f"{HF}/zalando-datasets/fashion_mnist/resolve/main/fashion_mnist/train-00000-of-00001.parquet",
    "more/fashion_test.parquet": f"{HF}/zalando-datasets/fashion_mnist/resolve/main/fashion_mnist/test-00000-of-00001.parquet",
    "more/beans_train.parquet": f"{API}/AI-Lab-Makerere/beans/parquet/default/train/0.parquet",
    "more/beans_validation.parquet": f"{API}/AI-Lab-Makerere/beans/parquet/default/validation/0.parquet",
    "more/beans_test.parquet": f"{API}/AI-Lab-Makerere/beans/parquet/default/test/0.parquet",
    "more/goemotions_train.parquet": f"{HF}/google-research-datasets/go_emotions/resolve/main/simplified/train-00000-of-00001.parquet",
    "more/goemotions_validation.parquet": f"{HF}/google-research-datasets/go_emotions/resolve/main/simplified/validation-00000-of-00001.parquet",
    "more/goemotions_test.parquet": f"{HF}/google-research-datasets/go_emotions/resolve/main/simplified/test-00000-of-00001.parquet",
    "more/hatespeech.parquet": f"{HF}/ucberkeley-dlab/measuring-hate-speech/resolve/main/measuring-hate-speech.parquet",
    "more/argq_train.csv": f"{HF}/ibm-research/argument_quality_ranking_30k/resolve/main/train.csv",
    "more/argq_test.csv": f"{HF}/ibm-research/argument_quality_ranking_30k/resolve/main/test.csv",
    "scifact_corpus.parquet": f"{HF}/BeIR/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet",
    "scifact_queries.parquet": f"{HF}/BeIR/scifact/resolve/main/queries/queries-00000-of-00001.parquet",
    "scifact_qrels_test.tsv": f"{HF}/BeIR/scifact-qrels/resolve/main/test.tsv",
}


def main():
    for rel, url in FILES.items():
        path = Path("data") / rel
        if path.exists():
            print(f"have {rel}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {rel}")
        urllib.request.urlretrieve(url, path)


if __name__ == "__main__":
    main()
