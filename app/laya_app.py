"""Laya web interface (Gradio). Run: bash app/run_app.sh  (http://127.0.0.1:7860; add --lan to share on your wifi).
Each tab works only if the weights of its model are present (see README, "Train a specialist")."""
import argparse, pathlib, sys
print("Laya: loading models (10-20 seconds)...", flush=True)
import gradio as gr
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import reply_eval, sec_eval
from laya_predict import specialist
from sec_data import prepare
from tasks import QUESTIONS
MOVE, SEC, REPLY = specialist("mt"), specialist("sec"), specialist("reply")
TEXT = specialist("text") or MOVE  # laya-mt also covers sentiment and event
TIMING = {"Before the open (pre-market)": "pre-market", "After the close": "after the close", "At the weekend": "weekend", "During market hours": "during market hours"}
def missing(name): return f"This model is not installed (missing `laya-{name}.safetensors`)."
def pct(p): return f"{100 * p:.0f}%"
def conf_tag(p): return "high confidence" if p >= 0.9 else "medium confidence" if p >= 0.57 else "not sure"
def analyse(text, ticker, when):
    text = (text or "").strip()
    if TEXT is None: return missing("text")
    if len(text) < 10: return "Type or paste a news item (at least a few words)."
    p = TEXT.probs("sentiment", [text])[0]; lab = list(QUESTIONS["sentiment"]["crit"]); k = int(p.argmax())
    out = [f"### Sentiment: **{lab[k]}** ({pct(p[k])}, {conf_tag(p[k])})\n" + " · ".join(f"{l} {pct(x)}" for l, x in zip(lab, p))]
    if "topic" in TEXT.T:
        p = TEXT.probs("topic", [text])[0]; lab = list(QUESTIONS["topic"]["crit"]); top = p.argsort()[::-1][:3]
        out.append(f"### Topic: **{lab[top[0]]}** ({pct(p[top[0]])})\nalternatives: " + ", ".join(f"{lab[i]} {pct(p[i])}" for i in top[1:]))
    p = TEXT.probs("event", [text])[0]; lab = list(QUESTIONS["event"]["crit"]); k = int(p.argmax())
    out.append(f"### Event type: **{lab[k].replace('_', ' ')}** ({pct(p[k])})")
    tk = (ticker or "").strip().upper(); tm = TIMING.get(when, "")
    if MOVE and tk and tm and tm != "during market hours" and not tk.endswith("USD"):
        p = MOVE.probs("move", [f"Stock: {tk}. Published: {tm}. News: {text}"])[0]; lab = list(QUESTIONS["move"]["crit"]); k = int(p.argmax())
        out.append(f"### Expected move of {tk} until 30 minutes after the open: **{lab[k]}** ({pct(p[k])})\n" + " · ".join(f"{l} {pct(x)}" for l, x in zip(lab, p))
                   + "\n\n_Large = more than twice the stock's normal move. On the historical test, when it says large with p ≥ 50% it is right about 2 times out of 3._")
    else:
        out.append("_Expected move: needs laya-mt, a stock (e.g. AAPL) and a time outside market hours. For crypto and for news during market hours the text does not predict the move._")
    out.append("---\n_Laya reads the text: it does not predict whether the price will rise or fall. This is not investment advice._")
    return "\n\n".join(out)
def analyse_message(text):
    if SEC is None: return missing("sec")
    if not (text or "").strip(): return "Paste a message."
    p, th = float(SEC.probs("message", [prepare(text)])[0][1]), SEC.threshold["message"]
    return f"**{sec_eval.verdict(p, th).capitalize()}**: probability of spam or phishing {pct(p)} (flagged from {pct(th)})."
def analyse_reply(text):
    if REPLY is None: return missing("reply")
    if not (text or "").strip(): return "Paste a message."
    p, th = float(REPLY.probs("reply", [prepare(text)])[0][1]), REPLY.threshold["reply"]
    return f"**{reply_eval.verdict(p, th).capitalize()}**: probability that it asks for a reply or an action {pct(p)} (flagged from {pct(th)})."
with gr.Blocks(title="Laya") as demo:
    gr.Markdown("# Laya: typed decisions on short texts\nEverything runs locally.")
    with gr.Tab("Financial news"):
        t = gr.Textbox(label="News item (headline or text)", lines=4, placeholder="e.g. Apple beats Q3 estimates, raises guidance")
        with gr.Row():
            tk = gr.Textbox(label="Stock (optional, e.g. AAPL)", max_lines=1)
            wh = gr.Dropdown(list(TIMING), label="When it came out (for the expected move)", value="After the close")
        b = gr.Button("Analyse", variant="primary"); o = gr.Markdown()
        b.click(analyse, [t, tk, wh], o); t.submit(analyse, [t, tk, wh], o)
        gr.Examples([["Apple beats Q3 estimates, raises full-year guidance", "AAPL", "After the close"],
                     ["Exchange hacked, $200M in ETH stolen from hot wallet", "", "At the weekend"]], [t, tk, wh])
    with gr.Tab("Suspicious messages"):
        m = gr.Textbox(label="Email or SMS to check (English or Italian)", lines=6)
        mb = gr.Button("Check", variant="primary"); mo = gr.Markdown()
        mb.click(analyse_message, m, mo)
        gr.Examples([["Dear customer, your account has been suspended. Log in within 24 hours: http://bank-verify.example"],
                     ["Hi, tomorrow's meeting has moved to 10. See you soon, Mark"]], [m])
    with gr.Tab("Needs a reply?"):
        rm = gr.Textbox(label="Email or message (English or Italian)", lines=6)
        rb = gr.Button("Does it need a reply?", variant="primary"); ro = gr.Markdown()
        rb.click(analyse_reply, rm, ro)
        gr.Examples([["Hi, could you send me the updated quote by Friday? Thanks"], ["Your weekly newsletter: the 5 most read stories"]], [rm])
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--lan", action="store_true"); a = a.parse_args()
    demo.launch(server_name="0.0.0.0" if a.lan else "127.0.0.1", server_port=7860, inbrowser=True)
