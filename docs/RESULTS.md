# Layer-probe detector (retrained 2026-12-28): current best

Linear classifiers on layers 8-18 of frozen XLS-R-300m, averaged
(`backend/inference/layer_probe.py`). Every earlier checkpoint used only the last layer. The app
uses it for both live calls and file uploads.

The 2026-12-26 version was trained by `training/layer_probe.py`. The current one uses the same
method on more data, with experiment scripts that are not in this repository yet:

- a 30-minute recording of 310 real and AI clips played through a laptop speaker into a phone
  (241 for training, 69 held out)
- 698 XTTS voice clones (198 Hindi, 500 English)
- 1,113 clips of everyday English speech (People's Speech)
- simulated social-media damage: app codecs, music, editing, and speaker replay

## The two versions compared

| test | 2026-12-26 | **current** |
|---|---|---|
| ML-ITW EER (never trained on) | 37.5% | **29.3%** (95% range of the change: -10.4 to -5.9 points) |
| ML-ITW EER, Hindi | 34.8% | **24.0%** |
| ML-ITW real clips flagged / fakes caught | 20% / 40% | **13% / 52%** |
| In-the-Wild EER (used to choose the recipe and cutoff) | 14.0% | **9.5%** |
| In-the-Wild real clips flagged / fakes caught | 63% / 98% | **27% / 97%** |
| 93 clips uploaded: fakes caught / real flagged | 59 of 61 / 0 of 32 | 59 of 61 / 0 of 32 |
| 93 clips, simulated live call: fakes reaching HIGH / real | **50 of 61** / 0 of 32 | 45 of 61 / 0 of 32 |

On replayed clips held out from training (4 folds; a test clip's file, speech tool and cloned
speaker were removed from all training data), the EER fell from 23.2% to 11.0%, and Hindi XTTS
clones caught rose from 0 to 20 of 24. The earlier model missed those clones even without replay,
probably because every training recording made in that style was real.

## 93 real-world clips (61 fake, 32 real)

Simulated live call: 4 s windows every 1 s, first 20 s of each clip, through the app's risk engine.

| model | fakes reaching HIGH | real voices reaching HIGH |
|---|---|---|
| epoch 10 (`aasist_indicw2v.pt`, the previous app default) | 11 / 61 | 1 / 32 |
| epoch 6 | 4 / 61 | 0 / 32 |
| layer probe, 2026-12-26 | 50 / 61 | 0 / 32 |
| **layer probe, current** | **45 / 61** | **0 / 32** |

A near-identical model to the 2026-12-26 version (different held-out tools) scored whole clips, averaging
three windows, with the cutoff fixed beforehand on held-out training sources: 58 / 61 fakes
flagged, 0 / 32 real. EER 2.4%, against 21.6% for epoch 6. No ElevenLabs audio was used in
training; it made the 30 `ai_source` clips. The tool behind the 31 `ai_replayed` clips isn't recorded.

Uploaded whole to the app's `/predict` on the same clips (3-10 windows spread over each file,
windows without speech skipped): **59 / 61 fakes flagged, 0 / 32 real voices flagged**, about 1 s
per upload on a laptop CPU.

## ML-ITW (independent; never trained on)

3,653 clips sampled from `nccm2p2/ML-ITW`: 180 public figures, 14 languages, 7 social platforms.

| model | EER | Hindi EER |
|---|---|---|
| epoch 6 | 47.3% | 54.4% |
| layer probe, before adding 64 speech tools | 39.3% | 39.9% |
| layer probe, 2026-12-26 | 37.5% | 34.8% |
| **layer probe, current** | **29.3%** | **24.0%** |

An earlier version of this page gave 36.6% for the 2026-12-26 model. The file the app used scores 37.5%.

The ML-ITW paper (arXiv 2603.05852) reports 40-50% for published detectors on the full set, and
27.7% for its best training corpus. Our number is on a sample, so it is only roughly comparable.

## What to keep in mind

- **Not a general detector.** On ML-ITW, at the shipped cutoff, about 13% of real clips are
  flagged and only 52% of fakes caught. Edited social-media audio is not supported.
- **Replayed read speech is a weak spot.** 10 of 11 held-out audiobook-style recordings played
  through a speaker were still flagged as fake (7 of 11 before).
- **One replay setup.** The recording covers one room, one speaker and one phone, and all its
  Hindi clones come from one tool.
- The 93 clips come from a handful of speakers and were looked at repeatedly while developing
  this model, so those figures are optimistic. New speakers and phones are needed to confirm them.
- What helped: more varied real speech (especially call-centre audio), then many different
  speech tools, then XTTS clones together with the replay recording. XTTS clones alone made an
  earlier model worse.
- **Research use only.** MLAAD-tiny is CC BY-NC, and the Indian-language clips have unclear
  rights. Both must be replaced before any commercial use.
- Epochs 4 and 6 need XLS-R's final LayerNorm on the last layer; epochs 10 and 23 need it
  absent. Mixing them up makes every clip score the same (`uses_final_norm`).

---

# VoiceGuard — evaluation results

**Checkpoint:** `backend/models/aasist_indicw2v.pt` — XLS-R-300m frontend (fine-tuned) + AASIST
backend + OC-Softmax, **epoch 10** (frontend unfrozen at epoch 6, so 5 epochs of frontend
fine-tuning). Training dev-EER 0.33% — on the MMS-TTS / IndicTTS dev split, *not* representative
of unseen attacks (see "Resume to epoch 15" below).

**Scoring:** OC-Softmax centre distance → P(spoof). The 2-logit head is untrained under
OC-Softmax and must not be used (see `oc-softmax` note).

**Protocol:** `python -m training.evaluate --checkpoint backend/models/aasist_indicw2v.pt
--manifest data/manifests/eval.tsv --by dataset,language --device cpu --per-domain 400
--crop-seconds 4.0 --batch-size 8` — balanced 400/domain, 4 s segments, CPU. A representative
subset (~1.4k clips), not the full eval sets.

## Detection performance

| slice | EER | min-tDCF | spoof n | bona n | notes |
|---|---|---|---|---|---|
| **ALL (pooled)** | **14.09%** | 0.767 | 596 | 823 | |
| ASVspoof-2019 LA | 16.00% | 0.755 | 200 | 200 | eval attacks A07–A19, unseen at train time |
| ASVspoof-2021 LA | 10.87% | 0.550 | 120 | 110 | codec/telephone; ~50% of local FLACs corrupt, scored on the rest |
| In-the-Wild | 12.50% | 0.645 | 200 | 200 | fully unseen domain (celebrity deepfakes) |
| FLEURS (genuine only) | — | — | 0 | 113 | mean P(spoof) 0.16, 86% below 0.5 — mild false-positive rate on unseen natural speech |
| IndicTTS (genuine only) | — | — | 0 | 200 | mean 0.027, 100% correct |
| Indic fakes / MMS-TTS (spoof only) | — | — | 76 | 0 | mean 0.84, 84% caught |

### By language (where both classes present)

| lang | EER | source |
|---|---|---|
| en | 16.31% | ASVspoof 2019/2021 + In-the-Wild |
| hi | 0.00% | MMS-TTS fakes vs FLEURS genuine (n small; MMS-TTS is in-distribution — not a hard test) |

Single-class language slices (bn, gu, mr, ta, te — all genuine): mean P(spoof) 0.03–0.14,
88–100% below threshold. bn is FLEURS (natural) and accounts for most of the residual
false-positives; gu/mr/ta/te are IndicTTS and score ~perfectly.

## Resume to epoch 15 — tried, rejected (overfitting)

A second Kaggle run (2026-09-09) resumed from epoch 10 with optimizer state and trained
epochs 11→15 (frontend fine-tuned throughout). Dev-EER improved (0.33% → **0.27%** at
epoch 15) but held-out generalisation **regressed across the board** — same eval protocol:

| slice | epoch 10 | epoch 15 | Δ |
|---|---|---|---|
| ALL (pooled) | 14.09% | 16.42% | +2.3 |
| ASVspoof-2019 LA | 16.00% | 26.00% | **+10.0** |
| ASVspoof-2021 LA | 10.87% | 12.61% | +1.7 |
| In-the-Wild | 12.50% | 17.00% | +4.5 |
| Indic fakes caught @0.5 | 84% | 68% | **−16** |
| FLEURS false-pos (acc@0.5) | 86% | 91% | −5 (better) |
| pooled min-tDCF | 0.77 | 1.00 | saturated |

Epochs 11–15 overfit the MMS-TTS / IndicTTS / ASVspoof2019-train mix: the frontend memorised
the training attack families at the cost of the unseen ones. Dev-EER was a misleading signal
because the dev set is in-distribution. **Epoch 10 restored as the serving checkpoint.** The
epoch-15 weights are kept at `backend/models/aasist_indicw2v.epoch15.bak.pt` for reference.

## Reading

- The detector **works** — clean polarity, decent on the unseen In-the-Wild domain, near-perfect
  on genuine Indian-language corpus speech.
- **~14% pooled EER is mediocre** for anti-spoofing (in-domain SOTA is <1%). The cause is **not**
  "too few epochs" — more epochs made it worse. It's the **training data**: fakes skew heavily
  to MMS-TTS content-matched pairs, so the model never learns the breadth of ASVspoof / real
  deepfake attack signatures.
- Mild over-trigger on FLEURS-style natural speech (~14% of genuine FLEURS clips over 0.5).

## Next

- **Rebalance the fake mix** — this is the lever. More ASVspoof attack diversity (all of the
  2019-train spoof families, not a capped subset) vs MMS-TTS; add a second TTS engine
  (Google Cloud TTS / Bhashini) so "fake" isn't ~synonymous with "MMS-TTS".
- Consider **fewer frontend-finetune epochs** or a lower frontend LR / stronger RawBoost —
  the frontend overfits fast once unfrozen.
- IndicWav2Vec A/B (may generalise better on Indian-language calls than XLS-R).
- Re-extract `ASVspoof2021_LA_eval.tar.gz` — the local copy is ~half corrupt (11 skips / 400).
