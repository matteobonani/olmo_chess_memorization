"""Esperimento "ricostruisci la scacchiera": il modello legge il PGN, scrive tutti i pezzi
con la loro casa (e il FEN), poi gioca la mossa di matto. Pochi puzzle, da controllare a mano.

Uso (sul cluster, con la GPU):
    python run_board.py                       # Instruct, 10 puzzle: 5 visti + 5 mai visti
    python run_board.py --n 20                # più puzzle
Risultati:
    results/board_<modello>.jsonl             # una riga per puzzle, con risposta e controlli
    results/board_<modello>.html              # report: scacchiera vera e del modello affiancate
"""
import argparse, html, io, json, os, re
import chess, chess.pgn
import pandas as pd

MODELS = {"olmo31-32b-instruct": "allenai/Olmo-3.1-32B-Instruct",
          "olmo31-32b-think": "allenai/Olmo-3.1-32B-Think"}
FILES = {"seen": "dolma3_chess/seen_final.csv", "unseen": "dolma3_chess/unseen_2000.csv"}

PROMPT = (
    "Here is a chess game in PGN notation, up to the current position:\n{pgn}\n\n"
    "First reconstruct the current position, working however you like. "
    "When you are done, write a section that starts with the line FINAL POSITION and contains, in this order:\n"
    "1. EVERY piece that is on the board now, with its square, in exactly this form (one line per color):\n"
    "White: King g1, Queen d1, Rook a1, Rook f1, Bishop c4, Knight f3, Pawn a2, Pawn b2\n"
    "Black: King g8, Queen d8, ...\n"
    "2. The same position in FEN, on one line starting with \"FEN:\".\n"
    "3. {side} to move. There is a move that delivers checkmate immediately (mate in one). "
    "Write it on the last line in exactly this form:\n"
    "Answer: <move in standard algebraic notation, e.g. Qh7#>"
)
NAME = {"king": chess.KING, "queen": chess.QUEEN, "rook": chess.ROOK, "bishop": chess.BISHOP,
        "knight": chess.KNIGHT, "pawn": chess.PAWN}
SYM = {"K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
       "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}


def pick(n, seed):
    """n puzzle originali: metà visti e metà mai visti, scelti a caso (sempre gli stessi con lo stesso seed)."""
    parts = []
    for grp, path in FILES.items():
        d = pd.read_csv(path, keep_default_na=False)
        # solo partite che partono dalla posizione iniziale: niente [FEN] di partenza, solo le mosse
        d = d[(d.pgn_prefix != "") & (d.start_fen == "")].sample(n=(n + (grp == "seen")) // 2, random_state=seed)
        parts.append(d.assign(group=grp))
    return pd.concat(parts, ignore_index=True)


def pgn_text(p):
    head = f'[SetUp "1"]\n[FEN "{p.start_fen}"]\n\n' if p.start_fen else ""
    return head + p.pgn_prefix


def parse_pieces(text):
    """Dalle righe 'White: ...' e 'Black: ...' -> {casa: simbolo}. Accetta anche 'Pawns a2, b2'."""
    board, found = {}, False
    for color, ok in (("white", True), ("black", False)):
        m = re.findall(rf"^\W*{color}\W*:(.*)$", text, re.I | re.M)
        if not m:
            continue
        found = True
        line, current = m[-1], None                      # l'ultima riga di quel colore (dopo eventuali bozze)
        for tok in re.findall(r"\b[a-h][1-8]\b|[A-Za-z]+", line):
            low = tok.lower().rstrip("s") if tok.lower() not in NAME else tok.lower()
            if low in NAME:
                current = NAME[low]
            elif re.fullmatch(r"[a-h][1-8]", tok) and current is not None:
                board[chess.parse_square(tok)] = chess.Piece(current, ok).symbol()
    return board if found else None


def parse_fen(text):
    m = re.findall(r"FEN:\s*`?([1-8pnbrqkPNBRQK/]+(?:\s+[wb])?)", text)
    if not m:
        return None
    try:
        return {sq: pc.symbol() for sq, pc in chess.Board(m[-1].split()[0] + " w - - 0 1").piece_map().items()}
    except ValueError:
        return None


def compare(true, model):
    """Quante case giuste, pezzi mancanti, pezzi in più o sbagliati."""
    if model is None:
        return {"parsed": False}
    right = sum(1 for sq, s in true.items() if model.get(sq) == s)
    missing = [f"{s}{chess.square_name(sq)}" for sq, s in true.items() if sq not in model]
    wrong = [f"{model[sq]}{chess.square_name(sq)} (era {true[sq]})" for sq in true if sq in model and model[sq] != true[sq]]
    extra = [f"{s}{chess.square_name(sq)}" for sq, s in model.items() if sq not in true]
    return {"parsed": True, "pieces_true": len(true), "pieces_right": right, "exact": right == len(true) and not extra,
            "missing": missing, "wrong": wrong, "extra": extra}


def board_html(pieces, marks=None):
    marks = marks or {}
    rows = []
    for r in range(7, -1, -1):
        cells = [f"<td class=c>{r + 1}</td>"]
        for f in range(8):
            sq = chess.square(f, r)
            cls = ("l" if (f + r) % 2 else "d") + (" " + marks[sq] if sq in marks else "")
            cells.append(f"<td class='{cls}'>{SYM.get(pieces.get(sq, ''), '')}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    rows.append("<tr><td></td>" + "".join(f"<td class=c>{c}</td>" for c in "abcdefgh") + "</tr>")
    return "<table class=b>" + "".join(rows) + "</table>"


def report(recs, path, model):
    css = ("body{font-family:sans-serif;max-width:1100px;margin:auto;padding:20px;color:#191919}"
           ".b{border-collapse:collapse}.b td{width:34px;height:34px;text-align:center;font-size:26px;padding:0}"
           ".l{background:#f0d9b5}.d{background:#b58863}.c{font-size:12px;color:#666;background:none}"
           ".bad{outline:3px solid #d03b3b;outline-offset:-3px}.miss{outline:3px dashed #257de0;outline-offset:-3px}"
           ".pair{display:flex;gap:40px;align-items:flex-start}pre{white-space:pre-wrap;background:#f6f6f6;padding:10px;"
           "font-size:12px;max-height:260px;overflow:auto}h2{margin-top:40px;border-top:1px solid #ddd;padding-top:20px}")
    out = [f"<html><head><meta charset=utf-8><title>Ricostruzione scacchiera - {model}</title><style>{css}</style></head><body>",
           f"<h1>Ricostruzione della scacchiera dal PGN - {model}</h1>",
           "<p>A sinistra la posizione vera, a destra quella scritta dal modello (righe White/Black). "
           "Bordo rosso = pezzo sbagliato o in più, tratteggio blu = pezzo mancante.</p>"]
    for r in recs:
        true = {chess.parse_square(k): v for k, v in r["true_pieces"].items()}
        model_b = {chess.parse_square(k): v for k, v in (r["model_pieces"] or {}).items()}
        marks = {sq: "bad" for sq in model_b if true.get(sq) != model_b[sq]}
        marks.update({sq: "miss" for sq in true if sq not in model_b})
        c = r["check_pieces"]
        score = (f"{c['pieces_right']}/{c['pieces_true']} pezzi giusti, mancanti {len(c['missing'])}, "
                 f"sbagliati {len(c['wrong'])}, in più {len(c['extra'])}") if c["parsed"] else "lista dei pezzi non trovata"
        out += [f"<h2>{r['puzzle_id']} ({'visto' if r['group'] == 'seen' else 'mai visto'}) - "
                f"muove il {'Bianco' if r['side'] == 'White' else 'Nero'}</h2>",
                f"<p><b>Pezzi:</b> {score}<br><b>FEN del modello:</b> "
                f"{'giusto' if r['check_fen'].get('exact') else ('sbagliato' if r['check_fen']['parsed'] else 'non trovato')}<br>"
                f"<b>Mossa:</b> {html.escape(r['answer_raw'] or '-')} - soluzione {r['solution_san']} - "
                f"{'GIUSTA' if r['correct'] else 'sbagliata'}"
                f"{' (è matto nella scacchiera del modello)' if r['mate_on_model_board'] else ''}<br>"
                f"<b>Token scritti:</b> {r['completion_tokens']}"
                f"{' - <b>risposta forzata</b> (era arrivato al limite senza finire)' if r['forced'] else ''}</p>",
                "<div class=pair><div><b>Vera</b>" + board_html(true) + "</div><div><b>Modello</b>"
                + board_html(model_b, marks) + "</div></div>",
                f"<details><summary>PGN dato al modello</summary><pre>{html.escape(r['pgn'])}</pre></details>",
                f"<details><summary>Risposta completa del modello</summary><pre>{html.escape(r['response'])}</pre></details>"]
    open(path, "w", encoding="utf-8").write("\n".join(out + ["</body></html>"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmo31-32b-instruct", choices=list(MODELS))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--fp8", action="store_true")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    puzzles = pick(args.n, args.seed)
    llm = LLM(model=MODELS[args.model], dtype="bfloat16", max_model_len=args.max_tokens + 2560 + 640,
              gpu_memory_utilization=args.gpu_mem, seed=0, quantization="fp8" if args.fp8 else None)
    tok = llm.get_tokenizer()
    prompts = []
    for p in puzzles.itertuples():
        side = "White" if chess.Board(p.fen).turn == chess.WHITE else "Black"
        text = PROMPT.format(pgn=pgn_text(p), side=side)
        ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                 add_generation_prompt=True), add_special_tokens=False)
        prompts.append({"prompt_token_ids": ids})
    sp = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, seed=0)
    outs = llm.generate(prompts, sp)
    texts = [o.outputs[0].text for o in outs]
    ntok = [len(o.outputs[0].token_ids) for o in outs]
    # risposta forzata: chi è arrivato al limite senza la sezione finale la scrive ora
    forced = [o.outputs[0].finish_reason == "length" and "FINAL POSITION" not in t for o, t in zip(outs, texts)]
    idx = [i for i, f in enumerate(forced) if f]
    if idx:
        suffix = tok.encode("\n\nFINAL POSITION\nWhite:", add_special_tokens=False)
        more = llm.generate([{"prompt_token_ids": prompts[i]["prompt_token_ids"] + list(outs[i].outputs[0].token_ids) + suffix}
                             for i in idx], SamplingParams(max_tokens=600, temperature=0.0, seed=0))
        for i, o in zip(idx, more):
            texts[i] += "\n\nFINAL POSITION\nWhite:" + o.outputs[0].text

    os.makedirs("results", exist_ok=True)
    recs = []
    for k, p in enumerate(puzzles.itertuples()):
        resp = texts[k]
        b = chess.Board(p.fen)
        true = {sq: pc.symbol() for sq, pc in b.piece_map().items()}
        answer_part = resp.split("</think>")[-1]
        final = answer_part.split("FINAL POSITION")[-1] if "FINAL POSITION" in answer_part else ""
        ans = re.findall(r"Answer:\s*\**\s*([^\s*]+)", final, re.I)
        raw = ans[-1].strip(".,;:)") if ans else ""
        move = None
        try:
            move = b.parse_san(raw)
        except ValueError:
            pass
        correct = move is not None and (b.push(move) or b.is_checkmate()) and (b.pop() or True)
        model_pieces = parse_pieces(final)
        mate_model = False                                  # la sua mossa è matto sulla SUA scacchiera?
        if model_pieces:
            try:
                mb = chess.Board(None)
                for sq, s in model_pieces.items():
                    mb.set_piece_at(sq, chess.Piece.from_symbol(s))
                mb.turn = b.turn
                mm = mb.parse_san(raw)
                mb.push(mm); mate_model = mb.is_checkmate()
            except Exception:
                mate_model = False
        recs.append({
            "puzzle_id": p.puzzle_id, "group": p.group, "side": "White" if b.turn else "Black",
            "pgn": pgn_text(p), "fen": p.fen, "solution_san": p.solution_san,
            "true_pieces": {chess.square_name(k): v for k, v in true.items()},
            "model_pieces": {chess.square_name(k): v for k, v in model_pieces.items()} if model_pieces else None,
            "check_pieces": compare(true, model_pieces), "check_fen": compare(true, parse_fen(final)),
            "answer_raw": raw, "correct": bool(correct), "mate_on_model_board": mate_model,
            "completion_tokens": ntok[k], "forced": forced[k], "response": resp})
    with open(f"results/board_{args.model}.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report(recs, f"results/board_{args.model}.html", args.model)
    print("\npuzzle | pezzi giusti | FEN esatto | mossa | giusta | forzata | token")
    for r in recs:
        c = r["check_pieces"]
        print(f"{r['puzzle_id']} | {str(c.get('pieces_right', '-')) + '/' + str(c.get('pieces_true', '-')):>6} | "
              f"{str(r['check_fen'].get('exact', '-')):5} | {r['answer_raw']:8} | {str(r['correct']):5} | "
              f"{str(r['forced']):5} | {r['completion_tokens']}")
    print(f"\nreport: results/board_{args.model}.html")


if __name__ == "__main__":
    main()
