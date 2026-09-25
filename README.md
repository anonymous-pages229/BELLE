# BELLE

[![License](https://img.shields.io/badge/License-See%20LICENSE-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg)](https://www.python.org/)

This is an anonymous code release accompanying the paper **"Bayesian Speech Synthesizers Can Learn from Multiple Teachers"** (under review).  
This codebase provides training, data preparation, and evaluation pipelines for **BELLE**, and also **reproduces MELLE**.

> **Note on third-party code.** This repository vendors several upstream open-source components (e.g., `evaluate-zero-shot-tts/s3prl/`, `belle/ParallelWaveGAN/`, and `evaluate-zero-shot-tts/src/evaluate_zero_shot_tts/models/yourtts/`). Author/email/path strings inside those subtrees belong to their original authors and are kept intact for proper upstream attribution; they do **not** identify the authors of this submission.

---

## ✨ Highlights
- End‑to‑end training and evaluation pipelines aligned with the paper.
- Modular data pipeline with optional TTS‑based augmentation.
- Multi‑model training scripts for BELLE / MELLE / BELLE‑stream.
- Zero‑shot TTS evaluation suite under [evaluate-zero-shot-tts](evaluate-zero-shot-tts).

---

## 🧠 Model Overview
Text-to-speech is a *one-to-many* problem: one text can be spoken in many valid ways, so its realizations form a distribution whose spread depends on the input. BELLE is a continuous-valued autoregressive TTS model that places a Bayesian prior, a **Normal-Inverse-Gamma** distribution, over the mean and variance of each mel-spectrogram frame and predicts this prior from the input, while keeping the architecture and single-pass sampling of MELLE.

Estimating this variance requires several recordings of each text, whereas standard TTS corpora provide one. BELLE is therefore trained with a **one-to-many training strategy** on two parallel-speech corpora: **ParallelVox**, assembled from real human recordings, and **LS+6TTS**, which adds speech from six pre-trained TTS teachers to LibriSpeech (LS). **BELLE-stream** uses the same Sampling Module for chunk-wise streaming generation.

**Architecture at a glance:**

![BELLE architecture](Figures/belle.png)

**Streaming (BELLE-stream):** text and mel-spectrogram chunks are interleaved as the input of the AR model, and each frame is sampled with the same Sampling Module as BELLE.

![BELLE-stream](Figures/belle_stream.png)

**Key findings (summary):**
- Trained on these corpora, BELLE outperforms MELLE under the same training conditions and is competitive with larger TTS systems on the objective metrics of LibriSpeech test-clean.
- The variance predicted by BELLE changes with the input and follows the variation across repeated human readings of a sentence.
- At the same data volume, synthetic parallel speech performs comparably to real parallel speech and is far easier to scale.
- BELLE-stream supports streaming generation with the same evidential sampling as BELLE.

---

## 📦 Repository Layout

```
BELLE/
├─ belle/                       # Core library (models, modules, utils)
├─ egs/librispeech/             # Data prep + training entrypoints
├─ evaluate-zero-shot-tts/      # Zero‑shot evaluation suite
├─ tts-launch/                  # TTS augmentation launch scripts
├─ scripts/                     # High‑level run scripts (train/eval/env)
├─ pretrained/                  # Pretrained checkpoints (if any)
└─ Figures/                     # Paper figures (optional)
```

---

## 🧰 Environment Setup
The environment setup script is provided at:

- [scripts/setup.sh](scripts/setup.sh)

It creates a `conda` environment, installs dependencies, pulls `k2`, installs `icefall`, and sets up evaluation dependencies.

> ⚠️ **Note:** The `k2` wheel must match your CUDA and PyTorch versions.  
> See the comment inside [scripts/setup.sh](scripts/setup.sh) for guidance.

---

## 📥 Pretrained Weights (Vocoder + Evaluation Models)
Please download the following pretrained weights and place them under the [pretrained](pretrained) directory as indicated:

- **Vocoder (HiFi-GAN, LibriTTS):**
  - Source: https://huggingface.co/mechanicalsea/speecht5-tts/tree/main/pretrained_vocoder/train_nodev_clean_libritts_hifigan.v1
  - Target: [pretrained/tts-hifigan-train](pretrained/tts-hifigan-train)
- **ASR (Conformer WER):**
  - Source: https://huggingface.co/nvidia/stt_en_conformer_transducer_xlarge/tree/main
  - Target: [pretrained/evaluation/stt_en_conformer_transducer_xlarge.nemo](pretrained/evaluation/stt_en_conformer_transducer_xlarge.nemo)
- **ASR (HuBERT WER):**
  - Source: https://huggingface.co/facebook/hubert-large-ls960-ft/tree/main
  - Target: [pretrained/evaluation/hubert-large-ls960-ft](pretrained/evaluation/hubert-large-ls960-ft)
- **Speaker Similarity (WavLM‑Uni):**
  - Source: https://drive.google.com/file/d/1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP/view
  - Target: [pretrained/evaluation/wavlm_large_finetune.pth](pretrained/evaluation/wavlm_large_finetune.pth)
- **MOS (UTMOS):**
  - Source: https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt
  - Target: [pretrained/evaluation/utmos22_strong_step7459_v1.pt](pretrained/evaluation/utmos22_strong_step7459_v1.pt)

**Path configuration note:**
If you place these files in a different location, update the paths in:
- [belle/data/tokenizer.py](belle/data/tokenizer.py) (vocoder path)
- [evaluate-zero-shot-tts/evaluate_new.py](evaluate-zero-shot-tts/evaluate_new.py) (ASR / SIM model paths)
- [evaluate-zero-shot-tts/utmos/predict_speechmos.py](evaluate-zero-shot-tts/utmos/predict_speechmos.py) (MOS model path)

---

## 🧪 Data Pipeline (LibriSpeech)
First download LibriSpeech from the official page: **https://www.openslr.org/12** and extract it to:

- [egs/librispeech/download/LibriSpeech](egs/librispeech/download/LibriSpeech) (see Step 0 in the script below)

The end‑to‑end data pipeline is implemented in:

- [egs/librispeech/utils/data_pipeline.sh](egs/librispeech/utils/data_pipeline.sh)

**Overview of steps:**
1. Prepare LibriSpeech manifests and tokenize text (G2P phonemes).
2. Apply VAD and regenerate manifests.
3. Filter by duration.
4. *(Optional)* TTS‑based augmentation using multiple models.
5. VAD on synthesized audio and filter failed items.
6. Prepare training cuts for BELLE / MELLE.
7. Prepare prompt‑augmented cuts for BELLE‑stream.

---

## 🚀 Training
Training is driven by the scripts below:

- **BELLE:** [scripts/run_belle.sh](scripts/run_belle.sh)
- **MELLE:** [scripts/run_melle.sh](scripts/run_melle.sh)
- **BELLE‑stream:** [scripts/run_stream.sh](scripts/run_stream.sh)

All training scripts invoke [egs/librispeech/bin/trainer.py](egs/librispeech/bin/trainer.py) with distributed `torchrun`.

**Typical workflow:**
1. Run the data pipeline.
2. Start training with the corresponding run script listed above.
3. For BELLE‑stream, initialize from the last BELLE checkpoint and set `start_epoch=2`, `train_stage=2` (already reflected in [scripts/run_stream.sh](scripts/run_stream.sh)).

---

## 📊 Evaluation (Zero‑Shot TTS)
Evaluation is managed under:

- [evaluate-zero-shot-tts/scripts/pipeline_new.sh](evaluate-zero-shot-tts/scripts/pipeline_new.sh)

This pipeline includes **inference + evaluation**, and supports metrics such as:
- **WER** (Hubert / Conformer ASR backends)
- **MOS** (UTMOS)
- **Similarity** (WavLM‑Uni: `sim_o`, `sim_r`)

### 📦 Evaluation Data Download
Download the evaluation dataset from the link provided in the supplementary material (anonymous hosting; URL withheld here to preserve double-blind review).

Place it under the project root with the following structure (excerpt):

```
evaluate-zero-shot-tts/evalset
  ├── librispeech-test-clean
  │   ├── exp_aligned_pl3_r3
  │   │   ├── {FILE_NAME}_wav_c_{TRIAL_ID}.txt
  │   │   ├── {FILE_NAME}_wav_c_{TRIAL_ID}.wav
  │   │   ├── {FILE_NAME}_wav_g.txt
  │   │   ├── {FILE_NAME}_wav_g.wav
  │   │   ├── {FILE_NAME}_wav_p_{TRIAL_ID}.txt
  │   │   ├── {FILE_NAME}_wav_p_{TRIAL_ID}.wav
  │   │   ├── {FILE_NAME}_wav_pg_{TRIAL_ID}.txt
  │   │   ├── {FILE_NAME}_wav_pg_{TRIAL_ID}.wav
  │   │   ...
  │   └── exp_base_pl3_r3
  │       ...
```

We made several modifications to the original repository [keonlee9420/evaluate-zero-shot-tts](https://github.com/keonlee9420/evaluate-zero-shot-tts) (e.g., adding Conformer‑based WER and UTMOS support) to better fit the BELLE evaluation pipeline. For full details, see [evaluate-zero-shot-tts/README.md](evaluate-zero-shot-tts/README.md).

---

## 📝 Citation
Citation information will be added after the review process.

---

## 📄 License
See [LICENSE](LICENSE).

---

## 🙏 Acknowledgements
We heavily referenced the implementation from **[lifeiteng/vall-e](https://github.com/lifeiteng/vall-e)** for the training framework and **[keonlee9420/evaluate-zero-shot-tts](https://github.com/keonlee9420/evaluate-zero-shot-tts)** for the evaluation framework.
This project also builds upon **[icefall](https://github.com/k2-fsa/icefall)** and related open‑source speech toolkits.
