# Self-Play Self-Evo Gap

Official code for the paper **"Position: Self-Play Only Evolves When Self-Synthetic Pipeline Ensures Learnable Information Gain"** ([arXiv:2603.02218](https://arxiv.org/abs/2603.02218)).

Epiplexity (epistemic complexity) is an MDL-based measure of the *learnable information* in a dataset under a bounded observer:

```
MDL = S (epiplexity / learnable information) + H (bounded entropy / unlearnable noise)
```

**S** is the prequential code length at the MDL-optimal checkpoint — how much reusable structure an observer must internalise to compress the data. This repository provides the pipeline that **computes epiplexity** for the three coding task types from Absolute Zero Reasoner (AZR):

- `code_i` — **Abduction**: predict the input given code + output
- `code_o` — **Deduction**: predict the output given code + input
- `code_f` — **Induction**: predict the program given input/output pairs

## Codes

```
epiplexity_mdl.py          Core: compute epiplexity for one (model, data) pair
run_all_epiplexity.py      Batch runner: all solver × proposer × task-type combinations
position/
├── self_play.sh           Run Absolute Zero Reasoner self-play to produce per-iteration data
└── calc.py                Compute epiplexity on the self-play data
```

## Installation

```bash
conda create -n epiplexity python=3.10 -y
conda activate epiplexity
pip install -r requirements.txt
```

Models (Qwen2.5 / Qwen3 Instruct) download from the Hugging Face Hub on first use; set `HF_HOME`
to control the cache location (optional).

## Data

Input is the AZR self-synthetic data, laid out as
`epiplexity_data/abs_zero/<proposer>/code_{i,o,f}/<proposer>_code_{i,o,f}_train.jsonl`,
where each JSONL line is `{"question": ..., "answer": ...}` (formatted as `Question: {q}\nAnswer: {a}`
for causal-LM training). It is produced by running Absolute Zero Reasoner self-play — see the
self-play pipeline below.

## Compute epiplexity

Single (model, data) pair:

```bash
python epiplexity_mdl.py \
    --model_name "Qwen/Qwen2.5-3B-Instruct" \
    --data_type code_i \
    --data_base_dir epiplexity_data/abs_zero/7b \
    --output_dir result/example \
    --batch_size 4 --grad_accum 4
```

All solver × proposer × task-type combinations:

```bash
python run_all_epiplexity.py --conda-env epiplexity --jobs-per-gpu 1
```

Each run writes `result/<solver>_<proposer>_<task>/metrics_history.json` (per-epoch MDL, S and H).
The reported epiplexity is the `S` value at the epoch with minimum MDL.

## Self-play pipeline

```bash
git clone https://github.com/LeapLabTHU/Absolute-Zero-Reasoner.git
cd Absolute-Zero-Reasoner && bash ../position/self_play.sh   # run self-play, produce per-iteration data
python ../position/calc.py                                    # compute epiplexity on the self-play data
```

## Method notes

- Epiplexity `S = Σ(online_loss_i − final_loss_i) / ln 2` (in bits): the prequential code length.
- The online NLL is accumulated during epoch 1 and then locked; later epochs only update the model
  and recompute the final-model NLL.
- A 10% validation split estimates the bounded entropy `H`; MDL combines per-token `S` on the
  training data with per-token `H` on validation.
- Early stopping (patience 5) on MDL; epiplexity is reported at the MDL-optimal epoch.

## Citation

```bibtex
@misc{selfplay_selfevo_2026,
  title         = {Self-Play Only Evolves When Self-Synthetic Pipeline Ensures Learnable Information Gain},
  year          = {2026},
  eprint        = {2603.02218},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2603.02218}
}
```
