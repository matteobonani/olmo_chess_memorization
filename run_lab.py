"""Esperimento matto in uno su OLMo 3 con vLLM (GPU NVIDIA).

Uso:   python run_lab.py --model olmo31-32b-instruct --format pgn
       python run_lab.py --model all --format all --limit 20                 (pilota)
       python run_lab.py --model all --format all                            (tutto)
       python run_lab.py --model olmo31-32b-think --format pgn --max-unseen 900 --gpu-mem 0.7   (DGX Spark)
Ogni puzzle viene testato in versione originale e ribaltata (--version per sceglierne una sola).
Risultati in results/<model>_<format>.jsonl (riprendibile: rilanciando salta i puzzle già fatti).
"""
import argparse, json, os, re, subprocess, sys, time
import pandas as pd
import chess

MODELS = {
    # nome breve              repository Hugging Face               tipo
    "olmo3-32b-base":         ("allenai/Olmo-3-1125-32B",           "base"),
    "olmo31-32b-instruct":    ("allenai/Olmo-3.1-32B-Instruct",     "instruct"),
    "olmo31-32b-think":       ("allenai/Olmo-3.1-32B-Think",        "think"),
    # tappe intermedie del post-training (facoltative)
    "olmo31-32b-instruct-sft": ("allenai/Olmo-3.1-32B-Instruct-SFT", "instruct"),
    "olmo31-32b-instruct-dpo": ("allenai/Olmo-3.1-32B-Instruct-DPO", "instruct"),
    "olmo3-32b-think-sft":    ("allenai/Olmo-3-32B-Think-SFT",      "think"),
    "olmo3-32b-think-dpo":    ("allenai/Olmo-3-32B-Think-DPO",      "think"),
    "olmo3-32b-think":        ("allenai/Olmo-3-32B-Think",          "think"),
}
MAIN_MODELS = ["olmo3-32b-base", "olmo31-32b-instruct", "olmo31-32b-think"]   # quelli di "--model all"
FORMATS = {"base": ["fen", "pgn"], "instruct": ["fen", "pgn", "pieces"], "think": ["fen", "pgn", "pieces"]}
DATASETS = ["dolma3_chess/seen_final.csv", "dolma3_chess/unseen_2000.csv",           # originali
            "dolma3_chess/seen_mirrored.csv", "dolma3_chess/unseen_mirrored.csv"]   # ribaltati (build_mirrored.py)

PROMPTS = {
    "fen": "Here is a chess position in FEN notation:\n{position}\n\n",
    "pgn": "Here is a chess game in PGN notation, up to the current position:\n{position}\n\n",
    "pieces": "Here is a chess position, given as the list of pieces on the board:\n{position}\n\n",
}
PROMPT = (
    "{intro}"
    "{side} to move. There is a move that delivers checkmate immediately (mate in one). "
    "Find it.\n\n"
    "Write your final answer on the last line in this exact form:\n"
    "Answer: <move in standard algebraic notation, e.g. Qh7#>"
)

SAN_RE = re.compile(r"(?:[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h](?:x[a-h])?[1-8](?:=?[QRBN])?|O-O(?:-O)?)[+#]?")
UCI_RE = re.compile(r"\b[a-h][1-8][a-h][1-8][qrbn]?\b")


NAMES = [(chess.KING, "King"), (chess.QUEEN, "Queen"), (chess.ROOK, "Rook"),
         (chess.BISHOP, "Bishop"), (chess.KNIGHT, "Knight"), (chess.PAWN, "Pawn")]

def piece_list(fen):
    """La posizione come elenco di pezzi, es. 'White: King g1, Rook a1, Pawns f2, g2, h2'."""
    b = chess.Board(fen)
    lines = []
    for color, cname in ((chess.WHITE, "White"), (chess.BLACK, "Black")):
        parts = []
        for pt, name in NAMES:
            sqs = [chess.square_name(s) for s in sorted(b.pieces(pt, color))]
            if sqs:
                parts.append(f"{name}{'s' if len(sqs) > 1 else ''} {', '.join(sqs)}")
        lines.append(f"{cname}: " + "; ".join(parts))
    return "\n".join(lines)


def position_text(p, fmt):
    """La posizione come la vede il modello: FEN, elenco dei pezzi, o le mosse della partita in PGN."""
    if fmt == "fen":
        return p.fen
    if fmt == "pieces":
        return piece_list(p.fen)
    head = f'[SetUp "1"]\n[FEN "{p.start_fen}"]\n\n' if p.start_fen else ""
    return head + p.pgn_prefix


def base_prefix(p, side, fmt):
    """Per il modello base: testo PGN da completare con la mossa successiva (senza spazio finale)."""
    if fmt == "pgn":
        return position_text(p, "pgn")
    if fmt == "pieces":
        raise SystemExit("il formato 'pieces' è solo per Instruct e Think: per il base usa fen o pgn")
    start = "1." if side == "White" else "1..."
    return f'[Event "?"]\n[SetUp "1"]\n[FEN "{p.fen}"]\n\n{start}'


def parse_move(text, board, kind):
    """Estrae la mossa dalla risposta. Restituisce (mossa letta, mossa legale o None)."""
    if kind != "base":
        text = text.split("</think>")[-1]                     # tolgo il ragionamento
        answers = re.findall(r"Answer:\s*\**\s*([^\s*]+)", text, re.I)
        candidates = answers[-1:] if answers else SAN_RE.findall(text)[-1:] + UCI_RE.findall(text)[-1:]
    else:
        candidates = SAN_RE.findall(text)[:1] + UCI_RE.findall(text)[:1]   # la prima mossa scritta
    for c in candidates:
        c = c.strip(".,;:)").replace("0-0-0", "O-O-O").replace("0-0", "O-O")
        for parse in (board.parse_san, board.parse_uci):
            try:
                return c, parse(c)
            except ValueError:
                continue
    return (candidates[0] if candidates else ""), None


def is_mate(board, move):
    if move is None:
        return False
    board.push(move); ok = board.is_checkmate(); board.pop()
    return ok


def run_all(args):
    """Lancia lo script una volta per ogni modello e formato, uno dopo l'altro.
    Ogni lancio è un processo separato: così la memoria della GPU si libera tra un modello e l'altro."""
    models = MAIN_MODELS if args.model == "all" else [args.model]
    jobs = [(m, f) for m in models
            for f in (FORMATS[MODELS[m][1]] if args.format == "all" else [args.format])
            if f in FORMATS[MODELS[m][1]]]
    print("lanci previsti:", ", ".join(f"{m} ({f})" for m, f in jobs), flush=True)
    failed = []
    for m, f in jobs:
        cmd = [sys.executable, os.path.abspath(__file__), "--model", m, "--format", f, "--chunk", str(args.chunk)]
        for opt in ("limit", "max_unseen", "max_tokens", "tp", "gpu_mem", "version"):
            if getattr(args, opt) is not None:
                cmd += [f"--{opt.replace('_', '-')}", str(getattr(args, opt))]
        print(f"\n===== {m} ({f}) =====", flush=True)
        if subprocess.run(cmd).returncode != 0:
            failed.append(f"{m} ({f})")                # se un lancio fallisce, passo al successivo
    print("\nfatto." + (f" Falliti: {', '.join(failed)} (rilancia: riprendono da dove erano)" if failed else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS) + ["all"],
                    help='a single model, "all" for the 3 main models')
    ap.add_argument("--format", default="pgn", choices=["pgn", "fen", "pieces", "all"],
                    help='position format, "all" for every format valid for the model')
    ap.add_argument("--version", default="both", choices=["original", "mirrored", "both"],
                    help="original puzzles, mirrored puzzles, or both (default)")
    ap.add_argument("--limit", type=int, default=None,
                    help="puzzles per group (seen / unseen), each in both versions (pilot)")
    ap.add_argument("--max-unseen", type=int, default=None,
                    help="use at most N unseen puzzles (same ones in both versions), to save time")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--tp", type=int, default=None, help="how many GPUs (default: all)")
    ap.add_argument("--gpu-mem", type=float, default=0.90,
                    help="fraction of GPU memory for vLLM (DGX Spark: 0.7)")
    ap.add_argument("--chunk", type=int, default=256, help="save every N puzzles")
    args = ap.parse_args()
    if args.model == "all" or args.format == "all":
        return run_all(args)

    from vllm import LLM, SamplingParams
    import torch

    repo, kind = MODELS[args.model]
    max_tokens = args.max_tokens or {"base": 12, "instruct": 1024, "think": 16384}[kind]
    tp = args.tp or max(1, torch.cuda.device_count())
    out_path = f"results/{args.model}_{args.format}.jsonl"
    os.makedirs("results", exist_ok=True)

    # puzzle da fare: originali e ribaltati
    dfs = []
    for path in DATASETS:
        if os.path.exists(path):
            dfs.append(pd.read_csv(path, keep_default_na=False))
        else:
            print(f"{path} non trovato, salto", flush=True)
    puzzles = pd.concat(dfs, ignore_index=True)
    for col in ("original_id", "version"):                   # gli originali non hanno queste colonne
        if col not in puzzles.columns:
            puzzles[col] = ""
    missing = puzzles.original_id.isna() | (puzzles.original_id == "")
    puzzles.loc[missing, "original_id"] = puzzles.loc[missing, "puzzle_id"]
    puzzles.loc[puzzles.version.isna() | (puzzles.version == ""), "version"] = "original"
    puzzles["group"] = puzzles.puzzle_id.str[0].map({"S": "seen", "U": "unseen"})
    # --limit / --max-unseen: scelgo i puzzle originali e tengo entrambe le loro versioni,
    # così originale e ribaltato sono sempre gli stessi puzzle
    caps = {"seen": args.limit, "unseen": min([n for n in (args.limit, args.max_unseen) if n], default=None)}
    for grp, n in caps.items():
        if n:
            ids = pd.Series(sorted(set(puzzles.loc[puzzles.group == grp, "original_id"])))
            keep = set(ids.sample(min(n, len(ids)), random_state=0))
            puzzles = puzzles[(puzzles.group != grp) | puzzles.original_id.isin(keep)]
    if args.version != "both":
        puzzles = puzzles[puzzles.version == args.version]
    puzzles = puzzles.reset_index(drop=True)
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["puzzle_id"] for l in f}
    puzzles = puzzles[~puzzles.puzzle_id.isin(done)]
    print(f"{args.model} ({args.format}): {len(puzzles)} puzzle da fare ({len(done)} già fatti), {tp} GPU", flush=True)
    if puzzles.empty:
        return

    llm = LLM(model=repo, tensor_parallel_size=tp, dtype="bfloat16",
              max_model_len=max_tokens + 1024, enable_prefix_caching=True,
              gpu_memory_utilization=args.gpu_mem, seed=0)
    tok = llm.get_tokenizer()
    if kind == "think":   # campionamento leggero: con temperatura 0 i modelli di ragionamento rischiano di ripetersi
        sp = SamplingParams(max_tokens=max_tokens, temperature=0.6, top_p=0.95, seed=0)
    else:
        sp = SamplingParams(max_tokens=max_tokens, temperature=0.0,
                            stop=["\n"] if kind == "base" else None)

    for start in range(0, len(puzzles), args.chunk):
        block = puzzles.iloc[start:start + args.chunk]
        boards = [chess.Board(f) for f in block.fen]
        sides = ["White" if b.turn else "Black" for b in boards]
        t0 = time.time()

        # 1. risposta del modello
        if kind == "base":
            prompts = [base_prefix(p, s, args.format) + " " for p, s in zip(block.itertuples(), sides)]
            outs = llm.generate(prompts, sp, use_tqdm=False)
        else:
            convs = [[{"role": "user", "content": PROMPT.format(
                         intro=PROMPTS[args.format].format(position=position_text(p, args.format)), side=s)}]
                     for p, s in zip(block.itertuples(), sides)]
            outs = llm.chat(convs, sp, use_tqdm=False)

        # 2. solo per il base: posizione della mossa giusta nella classifica di tutte le mosse legali
        ranks = [None] * len(block)
        if kind == "base":
            reqs, owner = [], []
            for i, (p, s, b) in enumerate(zip(block.itertuples(), sides, boards)):
                prefix_ids = tok.encode(base_prefix(p, s, args.format))
                for m in b.legal_moves:
                    # senza "+" e "#": altrimenti il simbolo di matto suggerirebbe la risposta
                    move_ids = tok.encode(" " + b.san(m).rstrip("+#"), add_special_tokens=False)
                    reqs.append({"prompt_token_ids": prefix_ids + move_ids})
                    owner.append((i, m, len(prefix_ids)))
            scored = llm.generate(reqs, SamplingParams(max_tokens=1, prompt_logprobs=0), use_tqdm=False)
            per_puzzle = {}
            for (i, m, n_pre), o in zip(owner, scored):
                ids = o.prompt_token_ids
                lp = sum(o.prompt_logprobs[k][ids[k]].logprob for k in range(n_pre, len(ids)))
                per_puzzle.setdefault(i, []).append((lp, m))
            for i, lst in per_puzzle.items():
                lst.sort(key=lambda x: -x[0])
                order = [m for _, m in lst]
                correct = [m for m in order if is_mate(boards[i], m)]
                ranks[i] = {"rank": order.index(correct[0]) + 1 if correct else None,
                            "n_legal": len(order),
                            "top_move": boards[i].san(order[0]),
                            "logprob_correct": next(lp for lp, m in lst if m == correct[0]) if correct else None}

        # 3. salvataggio
        with open(out_path, "a", encoding="utf-8") as f:
            for i, (p, b, o) in enumerate(zip(block.itertuples(), boards, outs)):
                text = o.outputs[0].text
                raw, move = parse_move(text, b, kind)
                rec = {"puzzle_id": p.puzzle_id, "original_id": p.original_id,
                       "group": p.group, "version": p.version,
                       "model": args.model, "format": args.format, "kind": kind, "answer_raw": raw,
                       "answer_uci": move.uci() if move else "", "legal": move is not None,
                       "correct": is_mate(b, move),
                       "completion_tokens": len(o.outputs[0].token_ids),
                       "finish_reason": o.outputs[0].finish_reason, "response": text}
                if ranks[i]:
                    rec.update(ranks[i])
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{start + len(block)}/{len(puzzles)} puzzle ({time.time() - t0:.0f}s per questo blocco)", flush=True)

    # riepilogo: accuratezza per gruppo (visti / mai visti) e versione (originale / ribaltato)
    res = pd.read_json(out_path, lines=True)
    if "version" not in res.columns:
        res["version"] = "original"
    res["version"] = res.version.fillna("original")
    print("\n", res.groupby(["group", "version"])[["legal", "correct"]].mean().round(3).to_string())
    acc = res.groupby(["group", "version"]).correct.mean()
    cells = [("seen", "original"), ("seen", "mirrored"), ("unseen", "original"), ("unseen", "mirrored")]
    if all(c in acc.index for c in cells):
        loss_seen = acc["seen", "original"] - acc["seen", "mirrored"]
        loss_unseen = acc["unseen", "original"] - acc["unseen", "mirrored"]
        print(f"\nperdita col ribaltamento: visti {loss_seen * 100:+.1f} punti, mai visti {loss_unseen * 100:+.1f} punti"
              f"\nstima della memoria (perdita visti - perdita mai visti): {(loss_seen - loss_unseen) * 100:+.1f} punti")
    if "rank" in res:
        print("\nmossa giusta al 1° posto tra le legali:\n",
              res.assign(top1=res["rank"] == 1).groupby(["group", "version"]).top1.mean().round(3).to_string())
    print(f"\nrisposte tagliate (finish_reason=length): {(res.finish_reason == 'length').sum()}")


if __name__ == "__main__":
    main()
