# RMS-AQA: Real-World Multi-Hop Spatial Audio Question Answering Challenge

[![Hugging Face Dataset](https://img.shields.io/badge/HuggingFace-Dataset-1f8dd6?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/PeacefulData/RMS-AQA)
[![Challenge Website](https://img.shields.io/badge/RMS--AQA-Challenge%20Website-444444?logo=github&logoColor=white)](https://rmsaqachallenge.github.io)
[![arXiv Paper](https://img.shields.io/badge/arXiv-Paper-57A63A?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.00935)

RMS-AQA is a real-world multi-hop spatial audio question answering benchmark accepted as an **ICASSP 2027 Signal Processing Grand Challenge**. The benchmark evaluates whether audio-language models can identify what happened, where and when it happened, and how to respond to complex questions grounded in spatial audio.

## Task

RMS-AQA is built from 10-second First-Order Ambisonics (FOA) recordings collected in smart-home environments. The challenge is organized as a two-stage reasoning task:

1. **Stage 1:** identify the sound events present in the scene.
2. **Stage 2:** use the Stage 1 semantic response as context to answer complex spatio-temporal questions.

Stage 2 covers six question dimensions:

- **Sound counting (SC)**
- **Spatial location (SL)**
- **Temporal detection (TD)**
- **Temporal relation (TR)**
- **Spatial relation (SR)**
- **Action prediction (AP)**

## Dataset

The RMS-AQA dataset contains both synthetic and recorded data. The training set is fully synthetic, the validation set combines synthetic and recorded examples, and the hidden evaluation set consists entirely of recorded data. All audio clips are provided in four-channel, 24 kHz, 10-second FOA format.

The downloadable release contains the training and validation splits, including audio clips and their corresponding question-answer pairs. Download the dataset from the [RMS-AQA Dataset](https://huggingface.co/datasets/PeacefulData/RMS-AQA).

### Dataset updates

- **Synthetic data:** Issues were identified in some simulated room impulse responses (RIRs). Affected samples were removed from the training set, and the synthetic validation set was reselected.
- **Recorded validation data:** Incorrect direction annotations in some samples were corrected.

### QA JSONL schema

Each record contains a 10-second audio segment and its two-stage question pair. Stage 1 identifies the sound events present in the scene; Stage 2 asks a complex spatio-temporal question conditioned on the Stage 1 context. For multiple-choice questions, `answer` is the option letter and `options` maps each letter to its text. Stage 2 questions additionally carry `category_id` (`1`–`6`: SC, SL, TD, TR, SR, AP) and `category_name`.

```json
{
  "records": [
    {
      "segment_id": "train-000000.json",
      "qa_pairs": [
        {
          "stage": 1,
          "question": "What types of sound events can be heard in this audio?",
          "answer": "D",
          "options": {
            "A": "The recording includes key drop.",
            "B": "In the audio, you can hear dishwasher.",
            "C": "The clip contains indoor cricket chorus.",
            "D": "The audible sound types are child shouting."
          }
        },
        {
          "stage": 2,
          "question": "If a domestic robot were monitoring this audio, what should its response plan be?",
          "answer": "D",
          "options": {
            "A": "The best next step is to log and continue passive monitoring for dishwasher near the front-left area.",
            "B": "For this clip, the embodied assistant should trigger a home emergency alert, notify, and monitor safely for child shouting near the front-left area.",
            "C": "The appropriate response plan is to trigger a home emergency alert, notify, and monitor safely for dishwasher near the rear area.",
            "D": "Because of the detected sound, the robot should make a non-intrusive check and notify for child shouting near the rear area."
          },
          "category_id": 6,
          "category_name": "Action Prediction"
        }
      ]
    }
  ]
}
```

## Baseline

Our baseline augments a monaural audio encoder with a trainable spatial branch. The spatial encoder receives the four-channel FOA input, while the audio encoder receives only the omnidirectional FOA **W** channel.

To preserve the semantic capabilities of large audio-language models (LALMs), the audio encoder and LLM backbone remain frozen. The spatial encoder, fusion module, and LLM LoRA adapters are trainable. During training, Stage 2 is conditioned on the reference Stage 1 answer to form the conversational context. During inference, the model instead conditions Stage 2 on the generated Stage 1 response.

<figure>
  <img src="./assets/model.png" alt="Overview of the RMS-AQA spatial audio baseline" width="100%">
  <figcaption>Overview of the RMS-AQA spatial audio baseline. The spatial branch processes four-channel FOA features and is fused with the frozen monaural audio-language pathway.</figcaption>
</figure>


## Results

The results below use the updated validation set described in [Dataset updates](#dataset-updates). Best results in each column are shown in **bold**.

**Table 1.** Overall and category-wise accuracy (%) on the RMS-AQA validation set. `A_S1`, `A_S2`, and `A_GS2` denote Stage-1, raw Stage-2, and grounded Stage-2 accuracy, respectively. Rows marked “+ SpatialAug” report the adapted versions of the corresponding backbones.

<table>
  <thead>
    <tr>
      <th rowspan="2" style="white-space: nowrap;">System</th>
      <th colspan="3">Overall</th>
      <th colspan="6">Raw Stage-2 A<sub>S2</sub></th>
      <th colspan="6">Grounded Stage-2 A<sub>GS2</sub></th>
    </tr>
    <tr>
      <th>A<sub>S1</sub></th>
      <th>A<sub>S2</sub></th>
      <th>A<sub>GS2</sub></th>
      <th>SC</th>
      <th>SL</th>
      <th>TD</th>
      <th>SR</th>
      <th>TR</th>
      <th>AP</th>
      <th>SC</th>
      <th>SL</th>
      <th>TD</th>
      <th>SR</th>
      <th>TR</th>
      <th>AP</th>
    </tr>
  </thead>
  <tbody>
    <tr><td style="white-space: nowrap;">Audio&nbsp;Flamingo&nbsp;3</td><td>40.87</td><td>31.87</td><td>14.70</td><td>27.20</td><td>30.60</td><td>29.00</td><td>33.80</td><td>37.70</td><td>32.90</td><td>8.00</td><td>13.80</td><td>15.10</td><td>15.30</td><td>19.80</td><td>16.20</td></tr>
    <tr><td style="white-space: nowrap;">+&nbsp;SpatialAug</td><td>65.53</td><td>60.43</td><td>45.10</td><td>68.60</td><td>43.60</td><td>59.00</td><td>52.40</td><td>62.60</td><td>76.40</td><td>53.70</td><td>33.00</td><td>43.80</td><td>32.80</td><td>47.30</td><td>60.00</td></tr>
    <tr><td style="white-space: nowrap;">Audio&nbsp;Flamingo&nbsp;Next</td><td>42.50</td><td>33.17</td><td>15.85</td><td>31.70</td><td>31.00</td><td>28.20</td><td>31.00</td><td>39.20</td><td>37.90</td><td>10.60</td><td>15.90</td><td>15.80</td><td>13.00</td><td>20.90</td><td>18.90</td></tr>
    <tr><td style="white-space: nowrap;">+&nbsp;SpatialAug</td><td>66.02</td><td>60.97</td><td>46.48</td><td>69.70</td><td>44.00</td><td>59.80</td><td>54.20</td><td>61.00</td><td>77.10</td><td><strong>56.60</strong></td><td>33.00</td><td>44.60</td><td>36.20</td><td>46.80</td><td>61.70</td></tr>
    <tr><td style="white-space: nowrap;">MiDashengLM</td><td>24.82</td><td>33.30</td><td>9.65</td><td>45.70</td><td>29.80</td><td>25.20</td><td>29.20</td><td>38.70</td><td>31.20</td><td>14.70</td><td>8.50</td><td>7.20</td><td>7.90</td><td>12.00</td><td>7.60</td></tr>
    <tr><td style="white-space: nowrap;">+&nbsp;SpatialAug</td><td><strong>70.38</strong></td><td>60.52</td><td>47.67</td><td>68.60</td><td>44.10</td><td>56.30</td><td>53.80</td><td>61.00</td><td>79.30</td><td>56.00</td><td><strong>34.40</strong></td><td>44.90</td><td><strong>38.80</strong></td><td>48.00</td><td><strong>63.90</strong></td></tr>
    <tr><td style="white-space: nowrap;">Qwen3-Omni</td><td>34.40</td><td>38.38</td><td>15.53</td><td>49.80</td><td>29.80</td><td>35.70</td><td>26.60</td><td>41.30</td><td>47.10</td><td>17.10</td><td>11.20</td><td>15.60</td><td>11.00</td><td>18.90</td><td>19.40</td></tr>
    <tr><td style="white-space: nowrap;">+&nbsp;SpatialAug</td><td>67.00</td><td><strong>65.08</strong></td><td><strong>49.63</strong></td><td><strong>71.10</strong></td><td>45.20</td><td><strong>70.60</strong></td><td><strong>55.80</strong></td><td><strong>67.60</strong></td><td><strong>80.20</strong></td><td>56.10</td><td>33.50</td><td><strong>54.70</strong></td><td>38.50</td><td><strong>52.30</strong></td><td>62.70</td></tr>
    <tr><td style="white-space: nowrap;">GPT&nbsp;Audio&nbsp;1.5</td><td>39.65</td><td>35.20</td><td>18.83</td><td>45.50</td><td>28.40</td><td>26.00</td><td>20.40</td><td>37.20</td><td>53.70</td><td>25.30</td><td>14.30</td><td>13.50</td><td>11.10</td><td>20.30</td><td>28.50</td></tr>
    <tr><td style="white-space: nowrap;">Gemini&nbsp;3.1&nbsp;Pro</td><td>59.67</td><td>53.57</td><td>36.98</td><td>61.30</td><td>36.70</td><td>60.40</td><td>31.20</td><td>61.00</td><td>70.80</td><td>43.70</td><td>23.80</td><td>40.70</td><td>22.60</td><td>43.60</td><td>47.50</td></tr>
    <tr><td style="white-space: nowrap;">Qwen3.8-Omni-Flash</td><td>62.77</td><td>56.70</td><td>39.88</td><td>64.00</td><td><strong>47.10</strong></td><td>67.40</td><td>32.70</td><td>63.20</td><td>65.80</td><td>41.80</td><td>33.30</td><td>46.90</td><td>25.00</td><td>45.50</td><td>46.80</td></tr>
  </tbody>
</table>

## Repository layout

```text
.
├── assets/
│   ├── model.pdf                         
│   └── model.png                         
├── spatial_af3/
│   ├── dataset.py                        # AF3 dataset loading and QA formatting
│   ├── evaluation.py                     # AF3 evaluation routines
│   ├── metrics.py                        # Canonical AF3 metric definitions
│   ├── layered_dataset.py                # Adapted-backbone dataset schema
│   ├── layered_evaluation.py             # Adapted-backbone evaluation using AF3 metrics
│   ├── midashenglm_*.py                  # MiDashengLM data, cache, and evaluation helpers
│   └── models/                           # AF3, AF3-Next, Qwen3-Omni, MiDashengLM models
├── spatial_models/
│   ├── conformer.py                      # Conformer sequence blocks
│   └── resnet.py                         # Time-preserving ResNet blocks
├── eval_spatial_plugin.py                # Evaluate the spatial plug-in
├── preprocess_audio_features.py          # Pre-extract audio and spatial features
├── score.py                              # Score a results file against the data directory
├── train_spatial_plugin.py               # Train the spatial plug-in
├── requirements.txt                      # AF3 / Transformers 4 dependencies
├── requirements-transformers5.txt        # Qwen3-Omni, AF3-Next, MiDashengLM dependencies
├── qwen3_omni/                           # Qwen3-Omni training and evaluation entry points
├── af3_next/                             # AF3-Next training and evaluation entry points
└── midashenglm/                          # MiDashengLM training, evaluation, preprocessing
```

## Installation

```bash
git clone https://github.com/rmsaqachallenge/rmsaqa-code.git
cd rmsaqa-code
conda create -n rms-aqa python=3.10 -y
conda activate rms-aqa
pip install -r requirements.txt
```

## Additional audio backbones

The Qwen3-Omni, AF3-Next, and MiDashengLM release code is grouped by model under `qwen3_omni/`, `af3_next/`, and `midashenglm/`.

The original AF3 baseline uses `requirements.txt` (Transformers 4.46.3). The three additional backbones use the recorded Transformers 5 runtime in `requirements-transformers5.txt`. Install each set in a separate Python environment.

```bash
# In a separate environment for Qwen3-Omni, AF3-Next, or MiDashengLM:
pip install -r requirements-transformers5.txt
```

### Training and adapted-model evaluation

Each backbone folder contains its training and adapted-evaluation entry points. Run them from this repository root; use each script's `--help` to see its options. Training requires the local model checkpoint, training and validation JSON files, feature cache, and output directory. Evaluation additionally requires the test JSON and trained checkpoint.

All adapted-backbone evaluation reports use the AF3 score fields: `stage1_acc`, `stage2_acc_raw`, and `grounded_stage2_acc`. Training selects the best checkpoint with `overall.grounded_stage2_acc`.


## Citation

If you use RMS-AQA in your research, please cite:

```bibtex
@misc{chen2026rmsaqatwostagespatialaudio,
      title={RMS-AQA: A Two-Stage Spatial Audio Question Answering Benchmark for Real-World Domestic Environments},
      author={Peihao Chen and Qing Wang and Lichun Fan and Yufeng Hao and Zhifeng Kong and Mengyao Zhu and Hengyi Hong and Hang Chen and Hang Su and Yujie Jian and Chao-Han Huck Yang and Shichao Hu and Jun Du and Jian Luan and Ke Li},
      year={2026},
      eprint={2610.00935},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2610.00935}
}
```
