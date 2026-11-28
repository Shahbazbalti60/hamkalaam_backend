r"""export_dataset_samples.py  -  gathers the recorded samples into a separate .npz
in the same layout as E:\Projects\psl_sequences.npz, for retraining later.

Run from E:\Projects\hamkalaam_backend with the venv:
    venv\Scripts\python.exe export_dataset_samples.py --out E:\Projects\app_samples.npz
Options:
    --min-hand-frames N     keep only signs with at least N real hand frames
    --exclude-flag NAME     leave out samples with this flag (can be given many times)
    --words you,thankyou    keep only these labels
    --root FOLDER           where the sample JSON files are (default uploads\dataset_samples)
    --overwrite             replace an existing output file

* Reads only the landmark JSON files (one per sample, written by the upload route).
  The database, the videos and psl_sequences.npz are never changed.
* ALL samples are included by default (flags are warnings, not filters).
* Labels: the 71 model words in E:\...\app\ai\model\forest_labels.json, in the same order
  as psl_sequences.npz. A sample's label is its word's English gloss (for example "you");
  a gloss that is not one of the model words is reported and skipped.
* Output keys like psl_sequences.npz: X (N,60,126) float32, y int16, device int8,
  words, devices, seq_ids - plus extra info: flags, hand_frames, sign_frames, fps,
  dropped_frames, analysis_rate, signer_id, sample_id. A text report is written next to it.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.join(HERE, "uploads", "dataset_samples")
LABELS_FILE = os.path.join(HERE, "app", "ai", "model", "forest_labels.json")
DEVICE_NAME = "app_recorder"
PROTECTED = [os.path.abspath(os.path.join(HERE, "..", "psl_sequences.npz"))]
PROTECTED_DIRS = [os.path.abspath(os.path.join(HERE, "app", "ai"))]


def refuse_reason(out):
    out = os.path.abspath(out)
    if os.path.basename(out).lower() == "psl_sequences.npz" or out in PROTECTED:
        return "will not write to psl_sequences.npz (the original training data)"
    for d in PROTECTED_DIRS:
        if out.startswith(d + os.sep):
            return "will not write into the model folders (app\\ai)"
    if not out.lower().endswith(".npz"):
        return "the output file must end with .npz"
    return None


def load_samples(root):
    for word_dir in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        d = os.path.join(root, word_dir)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if name.endswith(".json"):
                path = os.path.join(d, name)
                try:
                    with open(path, encoding="utf-8") as f:
                        yield f"{word_dir}/{name[:-5]}", json.load(f), None
                except (OSError, ValueError) as exc:
                    yield f"{word_dir}/{name[:-5]}", None, f"unreadable ({exc.__class__.__name__})"


def export(args):
    reason = refuse_reason(args.out)
    if reason:
        sys.exit("refused: " + reason)
    if os.path.exists(args.out) and not args.overwrite:
        sys.exit(f"refused: {args.out} exists (use --overwrite)")
    with open(args.labels, encoding="utf-8") as f:
        words = json.load(f)["words"]
    index = {w: i for i, w in enumerate(words)}
    only = {w.strip() for w in args.words.split(",")} if args.words else None
    excl = set(args.exclude_flag or [])

    X, y, seq, flags, hand, sframes, fps, dropped, rate, signer, sid = ([] for _ in range(11))
    skipped = Counter()
    kept_per_word = Counter()
    for seq_id, data, err in load_samples(args.root):
        if err:
            skipped[err] += 1
            continue
        server = data.get("server") or {}
        label = (server.get("label") or "").strip()
        best = (data.get("analysis") or {}).get("best")
        sample_flags = list(server.get("flags") or [])
        if label not in index:
            skipped[f"label '{label}' is not a model word"] += 1
            continue
        if only is not None and label not in only:
            skipped["not in --words"] += 1
            continue
        if best is None:
            skipped["no sign found in the take"] += 1
            continue
        raw_hand = int(best.get("rawHandFrames") or 0)
        if args.min_hand_frames is not None and raw_hand < args.min_hand_frames:
            skipped[f"fewer than {args.min_hand_frames} hand frames"] += 1
            continue
        hit = sorted(excl.intersection(sample_flags))
        if hit:
            skipped["flag " + ",".join(hit)] += 1
            continue
        arr = np.asarray(best["frames"], dtype=np.float32)
        if arr.shape != (60, 126) or not np.isfinite(arr).all():
            skipped["sign is not 60 x 126 numbers"] += 1
            continue
        X.append(arr)
        y.append(index[label])
        seq.append(seq_id)
        flags.append(",".join(sample_flags))
        hand.append(raw_hand)
        sframes.append(int(best.get("rawCount") or 0))
        fps.append(float(server.get("fps") or np.nan))
        an = data.get("analysis") or {}
        dropped.append(int(an.get("dropped") or 0))
        rate.append(float(an.get("rate") or np.nan))
        signer.append(int(server.get("signer_id") or -1))
        sid.append(int(server.get("sample_id") or -1))
        kept_per_word[label] += 1

    n = len(X)
    np.savez_compressed(
        args.out,
        X=np.stack(X) if n else np.zeros((0, 60, 126), np.float32),
        y=np.asarray(y, dtype=np.int16),
        device=np.zeros(n, dtype=np.int8),
        words=np.asarray(words),
        devices=np.asarray([DEVICE_NAME]),
        seq_ids=np.asarray(seq, dtype="<U64"),
        flags=np.asarray(flags, dtype="<U200"),
        hand_frames=np.asarray(hand, dtype=np.int32),
        sign_frames=np.asarray(sframes, dtype=np.int32),
        fps=np.asarray(fps, dtype=np.float32),
        dropped_frames=np.asarray(dropped, dtype=np.int32),
        analysis_rate=np.asarray(rate, dtype=np.float32),
        signer_id=np.asarray(signer, dtype=np.int32),
        sample_id=np.asarray(sid, dtype=np.int32),
    )
    lines = [f"export of {args.root}", f"kept {n} samples into {args.out}",
             f"filters: min hand frames {args.min_hand_frames}, exclude flags {sorted(excl) or 'none'}, "
             f"words {sorted(only) if only else 'all'}", "", "kept per word:"]
    lines += [f"  {w}: {c}" for w, c in sorted(kept_per_word.items())] or ["  (none)"]
    lines += ["", "skipped:"] + ([f"  {r}: {c}" for r, c in skipped.most_common()] or ["  (none)"])
    report = "\n".join(lines) + "\n"
    with open(os.path.splitext(args.out)[0] + "_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description="Export recorded samples to a .npz like psl_sequences.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--labels", default=LABELS_FILE)
    ap.add_argument("--min-hand-frames", type=int, default=None)
    ap.add_argument("--exclude-flag", action="append")
    ap.add_argument("--words", default=None)
    ap.add_argument("--overwrite", action="store_true")
    return export(ap.parse_args(argv))


if __name__ == "__main__":
    main()
