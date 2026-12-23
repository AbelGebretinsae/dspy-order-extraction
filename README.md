# DSPy order extraction on a laptop CPU

Can DSPy choose three worked examples that help a small local language model extract purchase-order details more accurately than three examples picked by hand? This is a scoped reproduction of the demonstration bootstrapping idea from the [DSPy ICLR 2024 paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f1cf02ce09757f57c3b93c0db83181e0-Abstract-Conference.html).

The program turns a message such as “For PO-418, we need a dozen replacement pumps by Friday” into a record a data pipeline can validate.

```json
{"order_id":"PO-418","item":"replacement pumps","quantity":12,"delivery_day":"Friday"}
```

## Measured results

| Measure | Hand-picked | DSPy BootstrapFewShot |
| --- | ---: | ---: |
| All four fields correct | **35 / 48 (72.9%)** | 34 / 48 (70.8%) |
| Records that passed JSON and schema validation | 41 / 48 | 42 / 48 |
| Individual fields correct | 158 / 192 | 159 / 192 |
| Guesses for missing fields in valid records | 2 / 7 | 4 / 9 |
| Median time per request | 1.70 s | 1.69 s |

The hand-picked prompt got one more entire order right. DSPy produced one more valid record and got one more individual field right. The two variants agreed on exact-match success in 41 cases. Of the seven cases where they differed, the hand-picked variant got four right and DSPy got three.

- On [test-03](data/test.csv), DSPy correctly put `null` for a delivery day the sender would schedule later. The hand-picked variant returned `"later"`, which failed the day-of-week validation rule.
- On [test-14](data/test.csv), the hand-picked variant interpreted “half a dozen” correctly as six. DSPy returned twelve. The hand-picked prompt contained a worked “half a dozen” example, and the DSPy prompt contained a “dozen” example. This pair illustrates where demonstration coverage mattered in this run.

BootstrapFewShot accepted three examples after three model calls, which took 4.82 seconds on this run. The hand-picked set used `dev-01`, `dev-10`, and `dev-14`. DSPy used `dev-01`, `dev-02`, and `dev-03`. The small difference in exact matches describes these particular example sets and messages.

## Experiment design

- **Hand-picked.** Use three fixed examples covering an ordinary order, a quantity expressed in words, and a missing delivery day.
- **DSPy.** Run `BootstrapFewShot` over a separate set of 20 labeled development messages. A candidate model response qualifies as a demonstration only when all four fields match the expected record. Use a three-example budget.
- **Paired test.** Both arms use the same Qwen2.5-0.5B-Instruct weights, short JSON prompt, decoding settings, and 48 previously unseen synthetic messages. Test categories are ordinary orders, quantities written in words, missing fields, and revisions or unrelated numbers. Alternate which arm runs first for each message.
- **Scoring.** Exact match means all four fields are correct. The script separately checks whether the JSON has the expected fields and types, whether the model fills in details that the message leaves unspecified, and how long each call takes. An invalid record scores zero correct fields. Missing-detail guesses are counted among valid records, with the denominator reported.

All messages and reference answers are synthetic. The results describe this model, these examples, and this test set. The experiment tests prompt-time examples using a fixed pretrained model.

## Run locally

The recorded run used Python 3.12 on an x86-64 Linux CPU. A local build of `llama-cpp-python` needs a C/C++ compiler and CMake or an available wheel for your platform. On macOS, the C/C++ compiler comes with the Command Line Tools. No GPU is used and no API key is needed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
CC=cc CXX=c++ CMAKE_BUILD_PARALLEL_LEVEL=3 \
  CMAKE_ARGS="-DGGML_METAL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF" \
  python -m pip install -r requirements.txt

mkdir -p models
model_url=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67
curl -fL "$model_url/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  -o models/qwen2.5-0.5b-instruct-q4_k_m.gguf
python experiment.py --threads 4
```

After the one-time model and dependency downloads, the experiment runs locally. The script verifies the model's SHA-256 fingerprint before loading it. Results go into `runs/cpu/` by default. The model download is about 469 MiB.

## Repository contents

- [experiment.py](experiment.py) implements the two prompts, local model integration, exact-match scoring, and paired evaluation.
- [development.csv](data/development.csv) and [test.csv](data/test.csv) contain the separate development and test cases.
- [summary.json](results/summary.json) records the selected examples, scores by category, and runtime configuration.
- [predictions.jsonl](results/predictions.jsonl) contains all 96 model replies and per-case scores.
