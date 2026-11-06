#!/usr/bin/env python3
"""
Render an attn_analytics.py CSV as a text heat map over first-level pre-tokens.

render_heatmap.py reduces attention to one cell per prompt line. This keeps the
unit the tokenizer itself starts from: the pre-tokens its first level cuts the
text into before BPE splits them further -- words, numbers, runs of punctuation,
runs of whitespace. Chat markers such as <|im_start|> are pre-tokens of their
own. Every BPE token lies inside one pre-token, and a pre-token's score is the
max of its tokens' scores.

Why the max and not the sum: the CSV scores are already a max over every
(layer, head), and different heads usually win different pieces of a word, so
adding pieces adds maxima taken from different heads. With full capture
(attn_analytics.py --top-pct 100) the strongest single head's attention to a
pre-token is bracketed by the two:

    max of its tokens' scores  <=  that value  <=  sum of its tokens' scores

--agg sum draws the upper bound instead. Under the default top-10% capture,
tokens that selection dropped count as 0 in both.

Under each prompt line, one row per reply segment draws every pre-token at its
level on the ramp ' .:-=+*#%@' (0..9), scaled to that column's maximum as in
render_heatmap.py. The glyph just past a line's end is the pre-token holding its
newline. Blank rows are left out.

By default the first level is the GPT-2 regex -- Granite's own pre-tokenizer --
applied to every model's text, so the pre-tokens are the same units whatever
tokenizer produced the scores. A token that straddles two of them, like Qwen's
"_lookup", goes to the one holding its letters or digits. --first-level own uses
the tokenizer's own pre-tokenizer instead; Qwen's keeps every digit apart.

The CSV is self-contained, so this needs only the tokenizer.

Usage
-----
    render_pretoken_heatmap.py attn_qwen.csv --round 5
    render_pretoken_heatmap.py attn_qwen.csv --round 5 --top 15 --width 110 > round5.txt
    render_pretoken_heatmap.py attn_qwen.csv --all --first-level own
"""

from __future__ import annotations

import argparse
import bisect
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import regex

RAMP = " .:-=+*#%@"
GPT2 = regex.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
CONTENT = regex.compile(r"[\p{L}\p{N}]")


def token_spans(ids: list[int], tok) -> tuple[str, list[tuple[int, int]]]:
    """The prompt text, and each token's [start, end) in it."""
    pieces = [tok.decode([t], clean_up_tokenization_spaces=False) for t in ids]
    if any("\ufffd" in p for p in pieces):
        sys.exit("error: a token decodes to part of a character; spans would need byte offsets")
    lens = np.array([len(p) for p in pieces])
    ends = np.cumsum(lens)
    return "".join(pieces), list(zip((ends - lens).tolist(), ends.tolist()))


def pretoken_spans(text: str, tok, first_level: str) -> list[tuple[int, int]]:
    """First-level pre-tokens as [start, end), tiling the text.

    Added tokens (chat markers) are cut out first, as the tokenizer does, and the
    first level runs on the text between them.
    """
    specials = sorted({t.content for t in tok.added_tokens_decoder.values()}, key=len,
                      reverse=True)
    cut = regex.compile("|".join(map(regex.escape, specials))) if specials else None
    pre = tok.backend_tokenizer.pre_tokenizer if first_level == "own" else None
    if first_level == "own" and pre is None:
        sys.exit("error: this tokenizer has no pre-tokenizer; use --first-level gpt2")
    out, pos = [], 0
    for m in list(cut.finditer(text) if cut else []) + [None]:
        end = m.start() if m else len(text)
        if end > pos:
            if pre is not None:
                out += [(pos + a, pos + b) for _, (a, b) in pre.pre_tokenize_str(text[pos:end])]
            else:
                out += [(a.start(), a.end()) for a in GPT2.finditer(text, pos, end)]
        if m:
            out.append((m.start(), m.end()))
            pos = m.end()
    if not (out and out[0][0] == 0 and out[-1][1] == len(text)
            and all(x[1] == y[0] for x, y in zip(out, out[1:]))):
        sys.exit("error: the pre-tokens do not tile the prompt; try --first-level gpt2")
    return out


def assign(tspans, pspans, text: str) -> tuple[np.ndarray, int]:
    """Pre-token index per BPE token, and how many tokens straddled two pre-tokens."""
    starts = [a for a, _ in pspans]

    def weight(p, a, b):
        # its letters/digits first, then other non-space characters, then length
        s, e = max(a, pspans[p][0]), min(b, pspans[p][1])
        piece = text[s:e]
        return (2 if CONTENT.search(piece) else 1 if piece.strip() else 0), e - s, -p

    of, straddled = np.empty(len(tspans), dtype=int), 0
    for i, (a, b) in enumerate(tspans):
        lo = bisect.bisect_right(starts, a) - 1
        hi = max(lo, bisect.bisect_left(starts, b) - 1)
        if hi > lo:
            straddled += 1
            lo = max(range(lo, hi + 1), key=lambda p: weight(p, a, b))
        of[i] = lo
    return of, straddled


def render(rows: list[dict], tok, width: int, agg: str, first_level: str, top: int,
           content_only: bool) -> str:
    ids = [int(x) for x in rows[0]["prompt_token_ids"].split()]
    text, tspans = token_spans(ids, tok)
    pspans = pretoken_spans(text, tok, first_level)
    of, straddled = assign(tspans, pspans, text)
    n_tok = np.bincount(of, minlength=len(pspans))

    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    line_start = np.cumsum([0] + [len(x) + 1 for x in lines])[:-1]
    line_of = np.searchsorted(line_start, [a for a, _ in pspans], side="right") - 1
    pre_at = np.repeat(np.arange(len(pspans)), [b - a for a, b in pspans])
    visible = np.array([c == "\n" or not c.isspace() for c in text])
    content = np.array([bool(CONTENT.search(text[a:b])) for a, b in pspans])
    ramp = np.array(list(RAMP))

    def show(p):
        s = text[slice(*pspans[p])]
        return s.strip() or s.replace("\n", "⏎").replace(" ", "␣")

    cols = []
    for r in rows:
        sc = np.array(r["scores"].split(), dtype=float)
        if len(sc) != len(ids):
            sys.exit(f"error: round {r['round_no']} segment {r['segment_index']}: "
                     f"{len(sc)} scores for {len(ids)} tokens")
        mx, sm = np.zeros(len(pspans)), np.zeros(len(pspans))
        np.maximum.at(mx, of, sc)
        np.add.at(sm, of, sc)
        val = mx if agg == "max" else sm
        level = np.minimum(9, np.rint(9 * val / (val.max() or 1.0))).astype(int)
        cols.append((mx, sm, val, np.where(visible, ramp[level[pre_at]], " ")))

    first = ("the tokenizer's own pre-tokenizer" if first_level == "own"
             else "the GPT-2 regex (Granite's pre-tokenizer)")
    head = [f"{rows[0]['chain_id']} round {rows[0]['round_no']} | "
            f"{rows[0]['task_type']} | {rows[0]['model']}"]
    for i, r in enumerate(rows):
        head.append(f"  col{i + 1} = segment {r['segment_index']} "
                    f"{r['segment_text']!r}  (decode steps {r['decode_steps']})")
    head += [f"  first level = {first}; a pre-token's score = {agg} of its tokens' scores",
             f"  ramp {RAMP!r}, level 0..9, each column scaled to its own max",
             f"  {len(ids)} tokens -> {len(pspans)} pre-tokens ({int((n_tok > 1).sum())} of "
             f"more than one token"
             + (f"; {straddled} tokens straddled two" if straddled else "")
             + f"), {len(lines)} lines"]
    if top:
        for i, (r, (mx, sm, val, _)) in enumerate(zip(rows, cols)):
            head.append(f"  top {top}{' content' if content_only else ''} pre-tokens, "
                        f"col{i + 1} {r['segment_text']!r}   [max .. sum] of their tokens' scores")
            order = [p for p in np.argsort(-val, kind="stable") if content[p] or not content_only]
            for k, p in enumerate(order[:top]):
                head.append(f"    {k + 1:2d}. {show(p):12} [{mx[p]:5.2f} .. {sm[p]:5.2f}]  "
                            f"{n_tok[p]} tok  line {line_of[p] + 1:3d}: "
                            f"{lines[line_of[p]].strip()[:max(20, width - 40)]}")
    pad = max(len(str(len(lines))), len(f"c{len(cols)}")) + 1
    head.append("=" * (width + pad + 2))

    body = []
    for ln, line in enumerate(lines):
        s, n = line_start[ln], min(len(line), width)
        body.append(f"{ln + 1:>{pad}}  {line[:width]}")
        for i, (*_, glyph) in enumerate(cols):
            row = "".join(glyph[s:s + n])
            if len(line) <= width and s + len(line) < len(text):
                row += glyph[s + len(line)]            # the newline ending this line
            if row.strip():
                body.append(f"{f'c{i + 1}':>{pad}}  {row.rstrip()}")
    return "\n".join(head + body)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--round", type=int, help="round_no to render")
    ap.add_argument("--all", action="store_true", help="render every round")
    ap.add_argument("--width", type=int, default=88, help="prompt columns to show")
    ap.add_argument("--agg", choices=["max", "sum"], default="max",
                    help="combine a pre-token's tokens by max (lower bound) or sum (upper)")
    ap.add_argument("--first-level", choices=["gpt2", "own"], default="gpt2",
                    help="the GPT-2 regex for every model (Granite's pre-tokenizer), or the "
                         "tokenizer's own pre-tokenizer")
    ap.add_argument("--top", type=int, default=10, help="pre-tokens listed per column; 0 = none")
    ap.add_argument("--content-only", action="store_true",
                    help="list only pre-tokens with letters or digits (the map is unchanged)")
    args = ap.parse_args(argv)
    if not args.round and not args.all:
        ap.error("give --round N or --all")

    csv.field_size_limit(1 << 30)
    by_round: dict[int, list[dict]] = defaultdict(list)
    for r in csv.DictReader(args.csv.open()):
        by_round[int(r["round_no"])].append(r)
    if not by_round:
        sys.exit(f"error: no rows in {args.csv}")

    missing = {"model", "prompt_token_ids"} - set(next(iter(by_round.values()))[0])
    if missing:
        sys.exit(f"error: {args.csv} predates the self-contained format, missing "
                 f"{sorted(missing)}; regenerate it with attn_analytics.py")

    from transformers import AutoTokenizer

    wanted = sorted(by_round) if args.all else [args.round]
    toks: dict[str, object] = {}
    for n in wanted:
        if n not in by_round:
            sys.exit(f"error: round {n} not in {args.csv}; have {sorted(by_round)}")
        rows = sorted(by_round[n], key=lambda r: int(r["segment_index"]))
        name = rows[0]["model"]
        if name not in toks:
            toks[name] = AutoTokenizer.from_pretrained(name)
        print(render(rows, toks[name], args.width, args.agg, args.first_level, args.top,
                     args.content_only))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
