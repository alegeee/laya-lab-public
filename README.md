# laya-lab

Fine-tuning experiments on [Laya](https://huggingface.co/convaiinnovations/laya), a small typed-decision model by Convai Innovations (Apache-2.0). You give it a text, a question and a fixed list of answers; it returns a probability for each answer.

This is an independent project. It is not affiliated with or endorsed by Convai Innovations.

The repo holds the code, the evaluation gates and the results, **including the experiments that failed**. It does not hold datasets or trained weights: scripts rebuild the first, and training on a free Kaggle GPU produces the second.

## The four specialists

| Model | Question | Status |
|---|---|---|
| **laya-text** | sentiment, topic and event type of a financial news item | passed its gate |
| **laya-mt** | how large the stock's move will be after off-hours news | useful, few cases |
| **laya-sec** | is this email or SMS legitimate or suspicious? (EN, IT) | missed one gate item by 0.1 points |
| **laya-reply** | does this email need a reply or an action? (EN, IT) | **weak**: did not pass its gate |

All of them start from the original multilingual Laya and are trained on a Kaggle T4 in about 15 to 40 minutes.

## Results

### Financial sentiment (accuracy)

| | Tweets | News EN | News DE | Italian (150) | SST-2 (forgetting check) |
|---|---|---|---|---|---|
| Laya multilingual, original | 63.5% | 79.4% | 82.5% | 70.0% | 84.1% |
| Round 2, sentiment only | 88.4% | 89.4% | 95.3% | 82.0% | **78.1%** |
| laya-mt, multi-task with replay | 88.1% | 89.4% | 94.4% | 80.0% | 88.3% |
| laya-text | 88.1% | 89.2% | 93.1% | 79.3% | 89.2% |

- Round 2 improved sentiment but made the model worse at general sentiment (SST-2). Mixing SST-2 and AG News examples into training fixed it.
- laya-text also takes crypto news from 37.1% (laya-mt) to 61.6% and adds 20 topics (87.4%).
- German is in-distribution, because training includes the German PhraseBank. The Italian test is small and hand-translated.

### Size of the move after off-hours news
When laya-mt says "large" with p ≥ 0.5 it is right 67% of the time, on 554 news items from 2025-26. The base rate is 31%; TF-IDF gets 50% on 1,240 items.

### Suspicious messages (laya-sec)

| | Macro-F1, EN test | False alarms | Recall | ECE | Accuracy, Italian (150) |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.952 | 2.6% | 93.4% | 0.055 | 76.0% |
| Original Laya | 0.528 | 2.0% | 22.7% | 0.347 | 55.3% |
| **laya-sec** | **0.984** | 2.1% | **99.0%** | **0.005** | **94.0%** |

The target was at most 2% false alarms. SMS are worse (4.5%) than email (1.0%), and Italian is at 5.3%. Most of the data is from the early 2000s, so do not rely on this as your only protection against phishing.

### Messages that need a reply (laya-reply)

| | Macro-F1, EN test | Macro-F1, Italian (150) | ECE, EN test |
|---|---|---|---|
| TF-IDF + logistic regression | 0.585 | 0.515 | 0.051 |
| Original Laya | 0.362 | 0.417 | 0.242 |
| **laya-reply** | **0.592** | **0.604** | **0.025** |

It barely beats TF-IDF on the English test. It also missed the recall target on a small private set of real mail, which is not published. The likely cause is the training label: in the Enron corpus we only know whether someone *replied within 7 days*, and that agrees with "the email asked for something" only 62% of the time (2,000 emails relabelled by an LLM). Relabelling 1,000 training emails plus the calibration set did not help.

### What did not work
- **Price direction:** neither TF-IDF nor Laya's sentiment reliably beats chance (49-51% on off-hours stocks, 53-54% on crypto, not significant).
- **Crypto move size:** the text adds nothing to the previous hour's volatility (50.7k news items).
- **One model for everything:** adding crypto and topics to laya-mt made the move task significantly worse, twice. Averaging the weights did not save it either. That is why there are separate specialists.

Raw outputs are in [`results/`](results/). None of this is evidence of economic value, and nothing here is investment advice.

## How models are judged
A new model must pass every item before it counts as better:
1. clean test sets, with near duplicates between train and test removed;
2. better than trivial baselines (majority class, TF-IDF);
3. no forgetting: SST-2 not below the original Laya;
4. calibrated probabilities (per-task temperature, ECE), with the threshold chosen on a calibration split and never on the test;
5. McNemar tests when comparing with the model in use;
6. a blind review: another AI model compares anonymous predictions "A" and "B", with the key kept outside the repo.

When an exception was made, the tables and the result files say so.

## Setup
Needs [uv](https://docs.astral.sh/uv/). Developed on Apple Silicon; `laya-mlx` is only needed for the MLX benchmarks, but the setup script installs it.
```bash
./setup.sh                              # Laya sources and weights, laya-mlx, .venv
.venv/bin/python -m pytest tests -q     # tests that need a downloaded dataset are skipped
```

## Train a specialist
Example with laya-sec. For laya-reply, replace `sec` with `reply`.
```bash
.venv/bin/python scripts/data/build_sec.py                # downloads the sources, checks their hash, writes the splits
.venv/bin/python scripts/eval/eval_sec.py --baseline-only
```
Replace `YOUR_KAGGLE_USERNAME` in `kaggle/pkg_sec/` and `kaggle/kernel_sec/`, then:
```bash
.venv/bin/kaggle datasets create -p kaggle/pkg_sec
.venv/bin/kaggle kernels push -p kaggle/kernel_sec
.venv/bin/kaggle kernels output YOUR_KAGGLE_USERNAME/laya-sec-v1 -p kaggle_out_sec
.venv/bin/python scripts/eval/eval_sec.py kaggle_out_sec/laya-sec-v1-fp16.safetensors kaggle_out_sec/mt_meta.json
```
To use the model, copy the weights to `laya-sec.safetensors` in the repo root. The `*-meta.json` files in this repo belong to the original runs: if you retrain, use your own temperatures and threshold.

### Use it
```python
from laya_predict import specialist
from sec_data import prepare
sec = specialist("sec")
p = sec.probs("message", [prepare("Your account is suspended, log in here")])[0][1]
print(p, p >= sec.threshold["message"])
```
Or start the web interface with `bash app/run_app.sh`.

## What you cannot reproduce from this repo alone
- **laya-text:** the script that merged its final training set (sentiment, crypto, topic, event) was not kept. `kaggle/pkg_text` has the training code but you must build `mt_data.json` yourself.
- **laya-mt:** news and prices come from Alpaca/Benzinga, so you need your own API keys (`APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`).
- **Italian tests:** they are translations of third-party messages and are not published. `make_it_sec.py` and `make_it_reply.py` prepare new ones. Without them, `eval_sec.py` and `eval_reply.py` skip those items and say the gate is incomplete.
- **Private mail test:** `scripts/data/make_reply_real.py` builds one from your own Google Takeout export. Files stay in `LAYA_PRIVATE_DIR` (default `~/laya-private`), outside the repo.

## Layout
| Path | Content |
|---|---|
| `tasks.py` | the questions and answers of every task |
| `lab.py`, `laya_predict.py` | evaluation helpers; predictor used by the app |
| `sec_*.py`, `reply_*.py`, `review_csv.py` | data and metric helpers of the two message models |
| `scripts/data`, `scripts/train`, `scripts/eval` | dataset building, local training, gates and benchmarks |
| `kaggle/` | training packages and jobs |
| `results/` | raw results of every round |

## Data and licences
The code is Apache-2.0 (see [`LICENSE`](LICENSE)). The datasets are not included and keep their own terms:

| Dataset | Used for | Terms |
|---|---|---|
| `zeroshot/twitter-financial-news-sentiment` and the matching topic dataset | sentiment, topic | MIT |
| Financial PhraseBank (Malo et al.) and its German translation | sentiment | CC BY-NC-SA 3.0, **non-commercial** |
| StockTwits-crypto, `Myashka/CryptoNews` | crypto sentiment | MIT |
| SST-2, AG News | replay and forgetting check | see their dataset pages |
| SMS Spam Collection (Almeida & Hidalgo, doi:10.24432/C5CC84) | laya-sec | CC BY 4.0 |
| `zefang-liu/phishing-email-dataset` | laya-sec | LGPL-3.0, as declared |
| Enron Email Dataset (CMU, May 7, 2015 version) | laya-reply | no licence stated; made public by FERC. Real people's mail: handle with care |
| Alpaca/Benzinga news and prices | move size, event type | the provider's terms |

Check these terms before using a model trained on them, especially commercially.

## Credits
[Laya](https://huggingface.co/convaiinnovations/laya) by Convai Innovations and [laya-mlx](https://github.com/mizorewww/laya-mlx), both Apache-2.0. The setup script downloads them; they are not redistributed here. Much of the code was written with Claude Code.
