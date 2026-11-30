"""Publish the trained model and the training data to the Hugging Face Hub.

    python publish.py --model_dir outputs/base_v5/best --data_dir data/built_v5

Needs HF_TOKEN with WRITE access. Uploads:
  - model  -> https://huggingface.co/<model_repo>          (README = cards/MODEL_CARD.md)
  - data   -> https://huggingface.co/datasets/<data_repo>  (README = cards/DATASET_CARD.md)

The assignment's own toy examples (source == "toy") are NOT re-published: they belong to the
assignment and are re-added from its starter repo by build_data.py --toy.
"""

import argparse
import json
import tempfile
from pathlib import Path

from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--model_repo", default="Abubakar17/swedish-grammar-scorer")
    ap.add_argument("--data_repo", default="Abubakar17/swedish-grammar-scorer-data")
    ap.add_argument("--skip_model", action="store_true")
    ap.add_argument("--skip_data", action="store_true")
    args = ap.parse_args()

    api = HfApi()
    print("logged in as", api.whoami()["name"])
    here = Path(__file__).parent

    if not args.skip_model:
        api.create_repo(args.model_repo, exist_ok=True)
        api.upload_folder(folder_path=args.model_dir, repo_id=args.model_repo,
                          commit_message="Upload fine-tuned model")
        api.upload_file(path_or_fileobj=str(here / "cards/MODEL_CARD.md"), path_in_repo="README.md",
                        repo_id=args.model_repo, commit_message="Model card")
        print(f"model: https://huggingface.co/{args.model_repo}")

    if not args.skip_data:
        api.create_repo(args.data_repo, repo_type="dataset", exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            for split in ("train", "dev"):
                kept = 0
                with open(Path(args.data_dir) / f"{split}.jsonl", encoding="utf-8") as src, \
                        open(Path(tmp) / f"{split}.jsonl", "w", encoding="utf-8") as dst:
                    for line in src:
                        if json.loads(line)["source"] != "toy":
                            dst.write(line)
                            kept += 1
                print(f"{split}: {kept} rows")
            Path(tmp, "README.md").write_text((here / "cards/DATASET_CARD.md").read_text(),
                                              encoding="utf-8")
            api.upload_folder(folder_path=tmp, repo_id=args.data_repo, repo_type="dataset",
                              commit_message="Upload training data")
        print(f"data:  https://huggingface.co/datasets/{args.data_repo}")


if __name__ == "__main__":
    main()
