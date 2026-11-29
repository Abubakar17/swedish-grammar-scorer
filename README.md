# Swedish Grammaticality Scorer

A model that reads Swedish text and returns a score from 0 (poor) to 1 (well-written).

Work in progress.

- `corrupt.py`: Swedish error generators used to build synthetic training data.
- `build_data.py`: clean Swedish web text (FineWeb-2) -> good/corrupted pairs -> `data/built/{train,dev}.jsonl`.

## Build the data

```bash
pip install datasets
python build_data.py --n_texts 30000 --toy path/to/their/data/train.jsonl --out data/built
```
