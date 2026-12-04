"""Esperimento matto in uno su OLMo 3 con vLLM (GPU NVIDIA).

Uso:   python run_lab.py --model olmo31-32b-instruct --format pgn
       python run_lab.py --model all --format all --limit 20                 (pilota)
       python run_lab.py --model olmo31-32b-think --format pgn --think-budget 4096 --max-unseen 300 --gpu-mem 0.85 --fp8
Ogni puzzle viene testato in versione originale e ribaltata (--version per sceglierne una sola).
Ogni risultato viene salvato appena il suo puzzle è finito: se il lancio si ferma, rilanciandolo
riparte dai puzzle mancanti. Risultati in results/<model>_<format>.jsonl.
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
# risposta forzata: se il modello arriva al limite di token senza rispondere, chiudo il ragionamento
# e gli faccio scrivere subito la risposta (lo stesso modo per tutti i puzzle)
FORCE_AFTER_THINKING = "\n</think>\n\nAnswer:"     # Think interrotto mentre ragionava
FORCE_ANSWER = "\nAnswer:"                          # ragionamento finito (o Instruct), ma risposta mancante
FORCE_TOKENS = 24

SAN_RE = re.compile(r"(?:[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h](?:x[a-h])?[1-8](?:=?[QRBN])?|O-O(?:-O)?)[+#]?")
UCI_RE = re.compile(r"\b[a-h][1-8][a-h][1-8][qrbn]?\b")
RID_RE = re.compile(r"^([^|]+)\|(gen|force|rank)(?:\|(\d+))?")   # id delle richieste: puzzle|tipo|mossa

NAMES = [(chess.KING, "King"), (chess.QUEEN, "Queen"), (chess.ROOK, "Rook"),
         (chess.BISHOP, "Bishop"), (chess.KNIGHT, "Knight"), (chess.PAWN, "Pawn")]


def piece_list(fen):
    """La posizione come elenco di pezzi, es. 'White: King g1; Rook a1; Pawns f2, g2, h2'."""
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


def chat_ids(tok, text):
    """Token del messaggio con il formato di chat del modello (come fa llm.chat)."""
    rendered = tok.apply_chat_template([{"role": "user", "content": text}],
                                       tokenize=False, add_generation_prompt=True)
    return tok.encode(rendered, add_special_tokens=False)


class BlockEngine:
    """Ripiego se questa versione di vLLM non permette di seguire le richieste una per una:
    esegue le richieste a gruppi con llm.generate (si salva a fine gruppo, non a ogni puzzle)."""

    def __init__(self, llm):
        self.llm, self.pending = llm, []

    def add_request(self, request_id, prompt, params):
        self.pending.append((request_id, prompt, params))

    def has_unfinished_requests(self):
        return bool(self.pending)

    def step(self):
        batch, self.pending = self.pending, []
        groups = {}
        for rid, prompt, params in batch:
            groups.setdefault(id(params), (params, []))[1].append((rid, prompt))
        outs = []
        for params, items in groups.values():
            res = self.llm.generate([pr for _, pr in items], params, use_tqdm=False)
            for (rid, _), o in zip(items, res):
                o.request_id, o.finished = rid, True
                outs.append(o)
        return outs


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
        cmd = [sys.executable, os.path.abspath(__file__), "--model", m, "--format", f]
        for opt in ("limit", "max_unseen", "max_tokens", "think_budget", "tp", "gpu_mem", "version",
                    "inflight", "engine"):
            if getattr(args, opt) is not None:
                cmd += [f"--{opt.replace('_', '-')}", str(getattr(args, opt))]
        for flag in ("fp8", "kv_fp8", "no_force"):
            if getattr(args, flag):
                cmd.append(f"--{flag.replace('_', '-')}")
        print(f"\n===== {m} ({f}) =====", flush=True)
        if subprocess.run(cmd).returncode != 0:
            failed.append(f"{m} ({f})")                # se un lancio fallisce, passo al successivo
    print("\nfatto." + (f" Falliti: {', '.join(failed)} (rilancia: riprendono da dove erano)" if failed else ""))


def load_puzzles(args):
    """Tutti i puzzle (originali e ribaltati), con --limit / --max-unseen / --version applicati."""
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
    # --limit / --max-unseen: prendo i primi N puzzle originali di un ordine casuale fisso, con entrambe
    # le versioni. L'ordine è sempre lo stesso: i 300 mai visti sono tra i 900, i 5 del pilota tra i 300.
    caps = {"seen": args.limit, "unseen": min([n for n in (args.limit, args.max_unseen) if n], default=None)}
    for grp, n in caps.items():
        if n:
            ids = pd.Series(sorted(set(puzzles.loc[puzzles.group == grp, "original_id"])))
            keep = set(ids.sample(frac=1, random_state=0).iloc[:n])
            puzzles = puzzles[(puzzles.group != grp) | puzzles.original_id.isin(keep)]
    if args.version != "both":
        puzzles = puzzles[puzzles.version == args.version]
    return puzzles.reset_index(drop=True)


def summarize(out_path):
    """Riepilogo: accuratezza per gruppo (visti / mai visti) e versione (originale / ribaltato)."""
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
    if "forced_answer" in res:
        print(f"\nrisposte forzate (limite di token raggiunto): {int(res.forced_answer.fillna(False).sum())} su {len(res)}")
    if "think_tokens" in res:
        print(f"token di ragionamento: media {res.think_tokens.mean():.0f}, mediana {res.think_tokens.median():.0f}")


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
    ap.add_argument("--max-tokens", type=int, default=None, help="answer length limit (default: by model type)")
    ap.add_argument("--think-budget", type=int, default=None,
                    help="Think only: reasoning token limit; at the limit the model is asked to answer (default 16384)")
    ap.add_argument("--no-force", action="store_true",
                    help="do not force an answer when the token limit is reached")
    ap.add_argument("--tp", type=int, default=None, help="how many GPUs (default: all)")
    ap.add_argument("--gpu-mem", type=float, default=0.90,
                    help="fraction of GPU memory for vLLM (DGX Spark: 0.85)")
    ap.add_argument("--fp8", action="store_true", help="load the model weights in FP8 (half the memory, faster)")
    ap.add_argument("--kv-fp8", action="store_true", help="keep the KV cache in FP8 (more answers in parallel)")
    ap.add_argument("--inflight", type=int, default=None,
                    help="puzzles sent to vLLM at the same time (default 256)")
    ap.add_argument("--engine", default=None, choices=["stream", "blocks"],
                    help="stream: save each puzzle when done (default); blocks: older vLLM API")
    args = ap.parse_args()
    if args.model == "all" or args.format == "all":
        return run_all(args)

    from vllm import LLM, SamplingParams
    import torch

    repo, kind = MODELS[args.model]
    max_tokens = args.max_tokens or {"base": 12, "instruct": 1024, "think": 16384}[kind]
    if kind == "think" and args.think_budget:
        max_tokens = args.think_budget
    tp = args.tp or max(1, torch.cuda.device_count())
    inflight = args.inflight or 256
    out_path = f"results/{args.model}_{args.format}.jsonl"
    os.makedirs("results", exist_ok=True)

    puzzles = load_puzzles(args)
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["puzzle_id"] for l in f if l.strip()}
    puzzles = puzzles[~puzzles.puzzle_id.isin(done)]
    print(f"{args.model} ({args.format}): {len(puzzles)} puzzle da fare ({len(done)} già fatti), {tp} GPU, "
          f"limite {max_tokens} token{', FP8' if args.fp8 else ''}", flush=True)
    if puzzles.empty:
        summarize(out_path)
        return

    extra = {}
    if args.fp8:
        extra["quantization"] = "fp8"
    if args.kv_fp8:
        extra["kv_cache_dtype"] = "fp8"
    llm = LLM(model=repo, tensor_parallel_size=tp, dtype="bfloat16",
              max_model_len=max_tokens + 1024 + 64, enable_prefix_caching=True,
              gpu_memory_utilization=args.gpu_mem, seed=0, **extra)
    tok = llm.get_tokenizer()
    if kind == "think":   # campionamento leggero: con temperatura 0 i modelli di ragionamento rischiano di ripetersi
        sp = SamplingParams(max_tokens=max_tokens, temperature=0.6, top_p=0.95, seed=0)
    else:
        sp = SamplingParams(max_tokens=max_tokens, temperature=0.0,
                            stop=["\n"] if kind == "base" else None)
    rank_sp = SamplingParams(max_tokens=1, prompt_logprobs=0)
    force_sp = SamplingParams(max_tokens=FORCE_TOKENS, temperature=0.0)

    # motore: richieste seguite una per una (salvo ogni puzzle appena finito), oppure a gruppi
    eng = getattr(llm, "llm_engine", None)
    streaming = args.engine != "blocks" and all(
        hasattr(eng, a) for a in ("add_request", "step", "has_unfinished_requests"))
    if not streaming:
        eng = BlockEngine(llm)
    print("modalità:", "un puzzle alla volta (stream)" if streaming else "a gruppi", flush=True)

    todo = list(puzzles.itertuples())
    state = {}                    # puzzle in corso: richieste ancora aperte e risposte arrivate
    n_done, n_tokens, nxt = 0, 0, 0
    t0 = last = time.time()

    def add(p):
        b = chess.Board(p.fen)
        side = "White" if b.turn else "Black"
        st = {"p": p, "board": b, "need": 1, "scores": [], "moves": {}}
        if kind == "base":
            prefix = base_prefix(p, side, args.format)
            eng.add_request(f"{p.puzzle_id}|gen", {"prompt_token_ids": tok.encode(prefix + " ")}, sp)
            # posizione della mossa giusta nella classifica di tutte le mosse legali
            pre = tok.encode(prefix)
            for k, m in enumerate(b.legal_moves):
                # senza "+" e "#": altrimenti il simbolo di matto suggerirebbe la risposta
                mids = tok.encode(" " + b.san(m).rstrip("+#"), add_special_tokens=False)
                st["moves"][k] = (m, len(pre))
                eng.add_request(f"{p.puzzle_id}|rank|{k}", {"prompt_token_ids": pre + mids}, rank_sp)
                st["need"] += 1
        else:
            text = PROMPT.format(intro=PROMPTS[args.format].format(position=position_text(p, args.format)), side=side)
            st["prompt_ids"] = chat_ids(tok, text)
            eng.add_request(f"{p.puzzle_id}|gen", {"prompt_token_ids": st["prompt_ids"]}, sp)
        state[p.puzzle_id] = st

    def write(st, f):
        p, b = st["p"], st["board"]
        gen = st["gen"]
        forced = "force" in st
        text = gen["text"] + (st["suffix"] + st["force"] if forced else "")
        raw, move = parse_move(text, b, kind)
        rec = {"puzzle_id": p.puzzle_id, "original_id": p.original_id,
               "group": p.group, "version": p.version,
               "model": args.model, "format": args.format, "kind": kind, "answer_raw": raw,
               "answer_uci": move.uci() if move else "", "legal": move is not None,
               "correct": is_mate(b, move),
               "think_tokens": gen["ntok"], "completion_tokens": gen["ntok"] + st.get("force_ntok", 0),
               "max_tokens": max_tokens, "forced_answer": forced,
               "finish_reason": gen["finish"], "response": text}
        if kind == "base" and st["scores"]:
            lst = sorted(st["scores"], key=lambda x: -x[0])
            order = [m for _, m in lst]
            correct = [m for m in order if is_mate(b, m)]
            rec.update({"rank": order.index(correct[0]) + 1 if correct else None,
                        "n_legal": len(order),
                        "top_move": b.san(order[0]),
                        "logprob_correct": next(lp for lp, m in lst if m == correct[0]) if correct else None})
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()

    with open(out_path, "a", encoding="utf-8") as f:
        while nxt < len(todo) or eng.has_unfinished_requests():
            while nxt < len(todo) and len(state) < inflight:
                add(todo[nxt])
                nxt += 1
            for o in eng.step():
                if not o.finished:
                    continue
                pid, what, k = RID_RE.match(o.request_id).groups()
                st = state[pid]
                if what == "gen":
                    out = o.outputs[0]
                    st["gen"] = {"text": out.text, "ntok": len(out.token_ids), "finish": out.finish_reason}
                    n_tokens += len(out.token_ids)
                    if kind != "base" and out.finish_reason == "length" and not args.no_force:
                        thinking = kind == "think" and "</think>" not in out.text
                        st["suffix"] = FORCE_AFTER_THINKING if thinking else FORCE_ANSWER
                        fids = st["prompt_ids"] + list(out.token_ids) + tok.encode(st["suffix"], add_special_tokens=False)
                        eng.add_request(f"{pid}|force", {"prompt_token_ids": fids}, force_sp)
                        st["need"] += 1
                elif what == "force":
                    out = o.outputs[0]
                    st["force"], st["force_ntok"] = out.text, len(out.token_ids)
                    n_tokens += len(out.token_ids)
                elif what == "rank":
                    m, n_pre = st["moves"][int(k)]
                    ids = o.prompt_token_ids
                    st["scores"].append((sum(o.prompt_logprobs[j][ids[j]].logprob for j in range(n_pre, len(ids))), m))
                st["need"] -= 1
                if st["need"] == 0:
                    write(st, f)
                    del state[pid]
                    n_done += 1
            if time.time() - last > 60 or (nxt >= len(todo) and not state):
                el = time.time() - t0
                print(f"[{el / 60:.0f} min] {n_done}/{len(todo)} puzzle salvati | {n_tokens} token generati "
                      f"({n_tokens / max(el, 1):.0f} token/s) | in corso {len(state)}", flush=True)
                last = time.time()

    summarize(out_path)


if __name__ == "__main__":
    main()
