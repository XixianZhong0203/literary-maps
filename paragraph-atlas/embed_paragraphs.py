#!/usr/bin/env python3
"""Encode English paragraphs into 384-dimensional MiniLM vectors offline.

Read a JSON list or an object containing a paragraphs list. Tokenize each
paragraph with WordPiece and process overlapping windows on the CPU. Mean-pool
each window with its attention mask, weight it by the number of new tokens,
and normalize the combined paragraph vector. Save a float32 .npy file in input
order.

Example:
    python embed_paragraphs.py paragraphs.json --tokenizer tokenizer.json \
      --model model.onnx --output embeddings.npy
"""

import argparse
import json
import sys

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MAX_SEQ_LEN = 256          # Maximum tokens per window, including [CLS] and [SEP].
TEXT_BUDGET = MAX_SEQ_LEN - 2  # Token budget for paragraph text.
DEFAULT_OVERLAP = 64       # Tokens shared by adjacent windows
DEFAULT_BATCH_SIZE = 64    # Maximum windows per batch
CLS_ID = 101
SEP_ID = 102
PAD_ID = 0


def log(msg: str) -> None:
    print(f"[embed_paragraphs] {msg}", file=sys.stderr, flush=True)


def load_paragraphs(path: str) -> list[str]:
    """Return paragraph text in the original JSON order."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        items = data.get("paragraphs")
        if items is None:
            raise SystemExit("JSON objects must contain a 'paragraphs' property.")
    elif isinstance(data, list):
        items = data
    else:
        raise SystemExit("Expected a JSON list or object.")

    paras: list[str] = []
    for i, it in enumerate(items):
        if isinstance(it, str):
            paras.append(it)
        elif isinstance(it, dict):
            text = it.get("text")
            if not isinstance(text, str):
                raise SystemExit(f"Item {i} requires a string 'text' property.")
            paras.append(text)
        else:
            raise SystemExit(f"Unsupported type at item {i}: {type(it).__name__}")
    return paras


def make_windows(n_tokens: int, overlap: int) -> list[tuple[int, int]]:
    """Return overlapping token windows as half-open ranges."""
    if n_tokens <= 0:
        return []
    if n_tokens <= TEXT_BUDGET:
        return [(0, n_tokens)]
    stride = TEXT_BUDGET - overlap
    windows: list[tuple[int, int]] = []
    start = 0
    while start < n_tokens:
        end = min(start + TEXT_BUDGET, n_tokens)
        windows.append((start, end))
        if end == n_tokens:
            break
        start += stride
    return windows


def window_weight(n_tokens: int, windows: list[tuple[int, int]]) -> list[int]:
    """Count the tokens each window contributes after overlap."""
    weights: list[int] = []
    prev_end = 0
    for start, end in windows:
        new = end - max(start, prev_end)
        weights.append(max(new, 1))
        prev_end = max(prev_end, end)
    return weights


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Encode paragraphs offline as N × 384 float32 vectors with MiniLM ONNX"
    )
    ap.add_argument("input", help="Normalized paragraph JSON (a list or an object with a paragraphs property)")
    ap.add_argument("--tokenizer", required=True, help="Path to tokenizer.json")
    ap.add_argument("--model", required=True, help="Path to the ONNX model")
    ap.add_argument("--output", required=True, help="Output .npy file")
    ap.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP,
                    help=f"Tokens shared by adjacent windows (default: {DEFAULT_OVERLAP})")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                    help=f"Maximum windows per batch (default: {DEFAULT_BATCH_SIZE})")
    args = ap.parse_args()

    if not 0 <= args.overlap < TEXT_BUDGET:
        raise SystemExit(f"--overlap must be in [0, {TEXT_BUDGET}).")

    paras = load_paragraphs(args.input)
    log(f"Loaded {len(paras)} paragraphs.")

    tokenizer = Tokenizer.from_file(args.tokenizer)
    # The tokenizer file may specify fixed padding and truncation.
    # Disable both so batching and windowing control sequence lengths.
    tokenizer.no_padding()
    tokenizer.no_truncation()

    # 1) Tokenize and create windows.
    #    Store paragraph index, nonoverlapping token count, and input IDs.
    records: list[tuple[int, int, list[int]]] = []
    has_text: list[bool] = [False] * len(paras)
    for p_idx, text in enumerate(paras):
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        windows = make_windows(len(ids), args.overlap)
        if not windows:
            # Encode an empty paragraph with only [CLS] and [SEP].
            records.append((p_idx, 1, [CLS_ID, SEP_ID]))
            continue
        has_text[p_idx] = True
        weights = window_weight(len(ids), windows)
        for (start, end), w in zip(windows, weights):
            records.append((p_idx, w, [CLS_ID] + ids[start:end] + [SEP_ID]))

    log(f"Processing {len(records)} windows in order of length.")

    # 2) Sort windows by length to minimize padding during inference.
    order = sorted(range(len(records)), key=lambda i: len(records[i][2]))
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_names = {i.name for i in session.get_inputs()}

    vec_map: dict[int, np.ndarray] = {}
    dim: int | None = None
    n_batches = (len(order) + args.batch_size - 1) // args.batch_size
    for b in range(n_batches):
        idxs = order[b * args.batch_size:(b + 1) * args.batch_size]
        batch_lens = [len(records[i][2]) for i in idxs]
        max_len = max(batch_lens)
        b_ids = np.full((len(idxs), max_len), PAD_ID, dtype=np.int64)
        b_mask = np.zeros((len(idxs), max_len), dtype=np.int64)
        for r, i in enumerate(idxs):
            seq = records[i][2]
            b_ids[r, :len(seq)] = seq
            b_mask[r, :len(seq)] = 1
        feeds: dict[str, np.ndarray] = {"input_ids": b_ids, "attention_mask": b_mask}
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(b_ids)
        hidden = session.run(None, feeds)[0]  # (B, L, D)
        dim = hidden.shape[-1]

        # attention-mask mean pooling
        mask = b_mask[:, :, None].astype(np.float32)
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
        for r, i in enumerate(idxs):
            vec_map[i] = pooled[r]
        if (b + 1) % 20 == 0 or b + 1 == n_batches:
            log(f"Processed batch {b + 1} of {n_batches}.")

    # 3) Combine windows in input order with nonoverlapping token counts as weights.
    out = np.zeros((len(paras), dim), dtype=np.float32)
    w_sum = np.zeros(len(paras), dtype=np.float64)
    for i, (p_idx, w, _) in enumerate(records):
        out[p_idx] += w * vec_map[i]
        w_sum[p_idx] += w
    out /= w_sum[:, None]

    # 4) L2-normalize each paragraph vector.
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    out /= np.maximum(norms, 1e-12)

    np.save(args.output, out)
    log(f"Wrote {out.shape[0]} × {out.shape[1]} float32 values to {args.output}")
    if not any(has_text):
        log("Warning: all input paragraphs were empty. Vectors use only [CLS] and [SEP].")


if __name__ == "__main__":
    main()