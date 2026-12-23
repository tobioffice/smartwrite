# Models folder

- `typing_lm.pt` (tracked in git, ~4 MB): from-scratch ~965k-parameter GPT used for fast context-ranked word completion and next-word prediction. Also included: `typing_vocab.json`.
- `rewriter/` (NOT tracked in git): fine-tuned `T5-base` (~223M params) for grammar and rewriting modes.

Get `rewriter/` either by downloading the pretrained weights from the GitHub Release:

```bash
python download_model.py
```

or by training it yourself:

```bash
python training/download_data.py
python training/prepare_rewriter_data.py
python training/train_rewriter.py --epochs 3 --batch-size 32 --grad-accum 2 --lr 1e-4
```
