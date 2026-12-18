"""Esperimento matto in uno su OLMo 3 con vLLM (GPU NVIDIA).

Uso:   python run_lab.py --model olmo31-32b-instruct --format pgn
       python run_lab.py --model all --format all --limit 20                 (pilota)
       python run_lab.py --model olmo31-32b-think --format pgn --max-seen 300 --max-unseen 300 \
                         --think-budget 4096 --gpu-mem 0.85 --fp8 --kv-fp8
Ogni puzzle viene testato in versione originale e ribaltata (--version per sceglierne una sola).
Ordine: un visto, un mai visto, un visto, ... (ognuno seguito dal suo ribaltato), sempre lo stesso:
se il lancio si ferma prima della fine, i puzzle fatti sono comunque un campione equilibrato.
Ogni risultato viene salvato appena il suo puzzle è finito: rilanciando, riparte dai puzzle mancanti.
Risultati in results/<model>_<format>.jsonl.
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
# --dataset perturbed: gli stessi puzzle con una mossa del PGN cambiata a caso (build_perturbed.py)
DATASETS_PERTURBED = [f.replace(".csv", "_perturbed.csv") for f in DATASETS]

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
# spazio per il testo del puzzle oltre alla risposta: il PGN più lungo è circa 1.300 token
PROMPT_ROOM = 2048 + 64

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
        for opt in ("limit", "max_seen", "max_unseen", "max_tokens", "think_budget", "rank", "tp", "gpu_mem",
                    "version", "inflight", "engine", "dataset"):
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
    """I puzzle da fare (originali e ribaltati), con --limit / --max-seen / --max-unseen / --version,
    in quest'ordine: un visto, un mai visto, un visto, ... ognuno subito seguito dal suo ribaltato."""
    dfs = []
    for path in (DATASETS_PERTURBED if args.dataset == "perturbed" else DATASETS):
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
    # ordine casuale fisso dei puzzle originali di ogni gruppo (sempre lo stesso): --limit / --max-seen /
    # --max-unseen prendono i primi N, quindi i 300 sono tra i 900 e i 5 del pilota tra i 300
    caps = {"seen": min([n for n in (args.limit, args.max_seen) if n], default=None),
            "unseen": min([n for n in (args.limit, args.max_unseen) if n], default=None)}
    pos = {}
    for grp, n in caps.items():
        ids = pd.Series(sorted(set(puzzles.loc[puzzles.group == grp, "original_id"])))
        order = list(ids.sample(frac=1, random_state=0))
        for i, oid in enumerate(order[:n] if n else order):
            pos[oid] = 2 * i + (grp == "unseen")             # visti nei posti pari, mai visti nei dispari
    puzzles = puzzles[puzzles.original_id.isin(pos)].copy()
    puzzles["order"] = puzzles.original_id.map(pos) * 2 + (puzzles.version != "original")
    puzzles = puzzles.sort_values("order", kind="stable")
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
    if "logprob_correct" in res and res.logprob_correct.notna().any():
        print("\nlog-probabilità media della mossa giusta (più alta = più sicuro):\n",
              res.groupby(["group", "version"]).logprob_correct.mean().round(2).to_string())
    if "rank" in res and res["rank"].notna().any():
        print("\nmossa giusta al 1° posto tra le legali:\n",
              res.assign(top1=res["rank"] == 1).groupby(["group", "version"]).top1.mean().round(3).to_string())
    if "kind" in res and (res.kind != "base").any():
        print(f"\nrisposte forzate (limite di token raggiunto): {int(res.forced_answer.fillna(False).sum())} su {len(res)}")
        print(f"token di ragionamento: media {res.think_tokens.mean():.0f}, mediana {res.think_tokens.median():.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS) + ["all"],
                    help='a single model, "all" for the 3 main models')
    ap.add_argument("--format", default="pgn", choices=["pgn", "fen", "pieces", "all"],
                    help='position format, "all" for every format valid for the model')
    ap.add_argument("--version", default="both", choices=["original", "mirrored", "both"],
                    help="original puzzles, mirrored puzzles, or both (default)")
    ap.add_argument("--dataset", default="main", choices=["main", "perturbed"],
                    help="main: i puzzle normali; perturbed: gli stessi con una mossa del PGN cambiata")
    ap.add_argument("--limit", type=int, default=None,
                    help="puzzles per group (seen / unseen), each in both versions (pilot)")
    ap.add_argument("--max-seen", type=int, default=None,
                    help="use at most N seen puzzles (same ones in both versions), to save time")
    ap.add_argument("--max-unseen", type=int, default=None,
                    help="use at most N unseen puzzles (same ones in both versions), to save time")
    ap.add_argument("--max-tokens", type=int, default=None, help="answer length limit (default: by model type)")
    ap.add_argument("--think-budget", type=int, default=None,
                    help="Think only: reasoning token limit; at the limit the model is asked to answer (default 16384)")
    ap.add_argument("--no-force", action="store_true",
                    help="do not force an answer when the token limit is reached")
    ap.add_argument("--rank", default="correct", choices=["correct", "all", "none"],
                    help="base only: log-probability of the correct move (default), ranking of all legal "
                         "moves (all: about 35 times slower), or nothing")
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
    precision = ("fp8" if args.fp8 else "bf16") + (" + kv fp8" if args.kv_fp8 else "")
    # con --version original/mirrored ogni versione ha il suo file: due job su due nodi non scrivono mai nello stesso
    tag = f"{args.model}_{args.format}" + ("" if args.version == "both" else f"_{args.version}") \
        + ("_perturbed" if args.dataset == "perturbed" else "")
    out_path = f"results/{tag}.jsonl"
    err_path = f"results/{tag}_errors.jsonl"
    os.makedirs("results", exist_ok=True)

    puzzles = load_puzzles(args)
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["puzzle_id"] for l in f if l.strip()}
    puzzles = puzzles[~puzzles.puzzle_id.isin(done)]
    print(f"{args.model} ({args.format}): {len(puzzles)} puzzle da fare ({len(done)} già fatti), {tp} GPU, "
          f"limite {max_tokens} token, pesi {precision}", flush=True)
    if puzzles.empty:
        summarize(out_path)
        return

    extra = {}
    if args.fp8:
        extra["quantization"] = "fp8"
    if args.kv_fp8:
        extra["kv_cache_dtype"] = "fp8"
    try:
        llm = LLM(model=repo, tensor_parallel_size=tp, dtype="bfloat16",
                  max_model_len=max_tokens + PROMPT_ROOM, enable_prefix_caching=True,
                  gpu_memory_utilization=args.gpu_mem, seed=0, **extra)
    except Exception as e:
        # l'FP8 non parte su questa GPU / versione di vLLM: riparto da capo senza
        # (prima tolgo --kv-fp8, poi --fp8); il processo viene sostituito, la memoria si libera
        drop = "--kv-fp8" if args.kv_fp8 else "--fp8" if args.fp8 else None
        if drop is None:
            raise
        print(f"\n!!! avvio fallito con {drop} ({type(e).__name__}: {str(e)[:300]})"
              f"\n!!! riprovo senza {drop}\n", flush=True)
        os.execv(sys.executable, [sys.executable] + [a for a in sys.argv if a != drop])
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
    n_done, n_forced, n_skipped, n_tokens, nxt = 0, 0, 0, 0, 0
    t0 = last = time.time()
    live = {}                     # token già scritti dalle risposte non ancora finite

    def submit(rid, ids, params):
        """Manda una richiesta a vLLM. Se vLLM la rifiuta (es. testo troppo lungo), lo scrivo in
        results/..._errors.jsonl e vado avanti, invece di fermare tutto il lancio."""
        try:
            eng.add_request(rid, {"prompt_token_ids": ids}, params)
            return True
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"[:500]
            print(f"richiesta {rid} rifiutata da vLLM: {msg}", flush=True)
            with open(err_path, "a", encoding="utf-8") as ef:
                ef.write(json.dumps({"request": rid, "error": msg}, ensure_ascii=False) + "\n")
            return False

    def add(p):
        b = chess.Board(p.fen)
        side = "White" if b.turn else "Black"
        st = {"p": p, "board": b, "need": 1, "scores": [], "moves": {}}
        if kind == "base":
            prefix = tok.encode(base_prefix(p, side, args.format))    # il modello scrive da sé " Qh7#"
            if not submit(f"{p.puzzle_id}|gen", prefix, sp):
                return False
            # log-probabilità della mossa giusta (--rank correct) o di tutte le mosse legali (--rank all),
            # senza "+" e "#": altrimenti il simbolo di matto suggerirebbe la risposta
            moves = [] if args.rank == "none" else [m for m in b.legal_moves if args.rank == "all" or is_mate(b, m)]
            for k, m in enumerate(moves):
                mids = tok.encode(" " + b.san(m).rstrip("+#"), add_special_tokens=False)
                if submit(f"{p.puzzle_id}|rank|{k}", prefix + mids, rank_sp):
                    st["moves"][k] = (m, len(prefix))
                    st["need"] += 1
        else:
            text = PROMPT.format(intro=PROMPTS[args.format].format(position=position_text(p, args.format)), side=side)
            st["prompt_ids"] = chat_ids(tok, text)
            if not submit(f"{p.puzzle_id}|gen", st["prompt_ids"], sp):
                return False
        state[p.puzzle_id] = st
        return True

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
               "finish_reason": gen["finish"], "precision": precision, "response": text}
        if "error" in st:
            rec["error"] = st["error"]
        if kind == "base" and st["scores"]:
            lst = sorted(st["scores"], key=lambda x: -x[0])          # dalla mossa più probabile
            mates = [x for x in lst if is_mate(b, x[1])]
            rec["n_legal"] = b.legal_moves.count()
            rec["logprob_correct"] = mates[0][0] if mates else None
            if args.rank == "all":
                rec["rank"] = lst.index(mates[0]) + 1 if mates else None
                rec["top_move"] = b.san(lst[0][1])
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        return forced

    with open(out_path, "a", encoding="utf-8") as f:
        while nxt < len(todo) or eng.has_unfinished_requests():
            while nxt < len(todo) and len(state) < inflight:
                if not add(todo[nxt]):
                    n_skipped += 1
                nxt += 1
            for o in eng.step():
                if not o.finished:
                    if o.outputs:      # risposta ancora in corso: conto i token scritti finora
                        live[RID_RE.match(o.request_id).group(0)] = len(o.outputs[0].token_ids)
                    continue
                live.pop(RID_RE.match(o.request_id).group(0), None)
                pid, what, k = RID_RE.match(o.request_id).groups()
                st = state[pid]
                if what == "gen":
                    out = o.outputs[0]
                    st["gen"] = {"text": out.text, "ntok": len(out.token_ids), "finish": out.finish_reason}
                    n_tokens += len(out.token_ids)
                    if kind != "base" and out.finish_reason == "length" and not args.no_force:
                        thinking = kind == "think" and "</think>" not in out.text
                        suffix = FORCE_AFTER_THINKING if thinking else FORCE_ANSWER
                        fids = st["prompt_ids"] + list(out.token_ids) + tok.encode(suffix, add_special_tokens=False)
                        if submit(f"{pid}|force", fids, force_sp):
                            st["suffix"] = suffix
                            st["need"] += 1
                        else:
                            st["error"] = "risposta forzata rifiutata da vLLM"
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
                    n_forced += write(st, f)
                    del state[pid]
                    n_done += 1
            if time.time() - last > 60 or (nxt >= len(todo) and not state):
                el = time.time() - t0
                left = len(todo) - n_skipped - n_done
                eta = f" | fine stimata tra {left * el / n_done / 3600:.1f} h" if n_done and left else ""
                tot = n_tokens + sum(live.values())
                print(f"[{el / 60:.0f} min] {n_done}/{len(todo)} puzzle salvati | {tot} token generati "
                      f"({tot / max(el, 1):.0f} token/s) | in corso {len(state)}"
                      + (f" | risposte forzate {n_forced}" if kind != "base" else "")
                      + (f" | saltati {n_skipped}" if n_skipped else "") + eta, flush=True)
                last = time.time()

    if n_skipped:
        print(f"\n{n_skipped} puzzle saltati perché vLLM li ha rifiutati: vedi {err_path}", flush=True)
    summarize(out_path)


if __name__ == "__main__":
    main()
