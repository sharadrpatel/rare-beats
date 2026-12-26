# Rare beats

Some heart conditions are so rare that a hospital has only a handful of recordings to train a detector on. A popular idea
is to train a generative model and let it invent more patients. This project builds a diffusion model and a GAN that do so
for 12-lead ECGs, then checks whether the invented patients help to find the disease in real ones.

**Short answer:** with 10 recordings, a little. With 30 or more, no. Pretraining the detector on ordinary ECGs worked better
than either generator and is far simpler.

![Real and synthetic beats](results/figures/beats.png)

Data: [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/). Each recording is reduced to one representative heartbeat,
which gives 21,727 beats from 18,823 patients.

## Do synthetic patients help?

Three common conditions (LAFB, IRBBB, LVH) were made artificially rare by hiding all but 10, 30 or 100 positive recordings, so there
are hundreds of real patients left to test on. Four conditions are rare in the data itself (WPW, RVH, ILBBB, LPFB, with 56 to 173
recordings). Scores are AUPRC on patients that no model had seen, averaged over 12 rounds of training (20 for the truly rare group).

| Positive recordings | 10 | 30 | 100 | Truly rare |
|---|---|---|---|---|
| From scratch, no synthetic data | 0.432 | 0.661 | **0.774** | 0.427 |
| + simple distortions | 0.456 | 0.678 | 0.772 | 0.431 |
| + SMOTE | 0.435 | 0.657 | 0.765 | 0.424 |
| + GAN | 0.409 | 0.601 | 0.752 | 0.418 |
| + diffusion | 0.479 | 0.629 | 0.731 | **0.432** |
| Pretrained detector, no synthetic data | 0.557 | 0.698 | 0.763 | 0.412 |
| Pretrained + GAN | 0.523 | 0.675 | 0.738 | 0.372 |
| Pretrained + diffusion | **0.565** | **0.700** | 0.760 | 0.414 |

![Gains](results/figures/gains.png)

- **10 recordings.** Diffusion raised AUPRC by 0.047 (95% CI 0.035 to 0.059) for a detector trained from scratch. Nearly all of that
  came from LVH (+0.125); LAFB did not move (+0.001).
- **30 and 100 recordings.** It made a detector trained from scratch worse, by 0.032 and 0.042.
- **Pretraining.** The generators had studied 8,167 ECGs of patients without these conditions. Giving the detector the same ECGs, with
  their ordinary diagnoses, added 0.125 at 10 recordings. On top of that, diffusion added 0.008 (CI 0.002 to 0.013), then nothing.
- **Truly rare conditions.** No method was measurably better than doing nothing. Intervals are wide here (about ±0.03) because
  each test fold holds 8 to 44 positives.

Leaving out the pretrained detector would have made diffusion look like the winner at 10 recordings. It is the comparison to
look for in papers on this topic.

## Diffusion or GAN?

Diffusion, on both counts.

| 100 recordings | LAFB | IRBBB | LVH |
|---|---|---|---|
| Telling diffusion beats from real ones (AUROC, 0.5 = impossible) | 0.79 | 0.73 | 0.67 |
| Telling GAN beats from real ones | 1.00 | 1.00 | 1.00 |

Detectors also scored higher with diffusion than with the GAN in every group, except from scratch at 100 recordings. The GAN gets averages
right and variety wrong.

Clinical signs mostly carry over. The table gives medians for unseen real patients, diffusion, and healthy hearts:

| | Real | Diffusion | Normal |
|---|---|---|---|
| LAFB: QRS axis | −52° | −55° | 32° |
| LPFB: QRS axis | 111° | 118° | 32° |
| WPW: size of the early "delta" slope, share of R wave | 0.12 | 0.13 | 0.04 |
| RVH: R wave in V1 | 0.92 mV | 0.88 mV | 0.18 mV |
| LVH: Sokolow-Lyon voltage | 3.64 mV | 3.25 mV | 2.05 mV |

It is not right everywhere: the axis of its RVH beats is off by 34°.

**Does it copy patients?** Synthetic beats lie about as far from the training patients as unseen real patients do (distance ratios 0.93 to 1.04).
For six of the seven conditions at most 2.5% were suspiciously close. For ILBBB it was 12% (13% for the GAN), so I would not release
those beats as anonymous data without a closer look.

## How it works

- **Beats.** R peaks are found from signal energy, beats are aligned, ectopic beats are dropped and the rest are averaged by median.
  Eight leads are generated; the other four follow from Einthoven's and Goldberger's equations, so the twelve always agree.
- **Diffusion.** A 1.3M-parameter 1-D U-Net in the EDM formulation, conditioned on 20 diagnoses, age and sex, with classifier-free guidance.
- **GAN.** The relativistic loss with R1 and R2 penalties (R3GAN), with the same conditioning and pretraining data.
- **Few-shot learning.** Both are pretrained on patients with none of the seven conditions. A new input for each condition is then added
  and fine-tuned on the few positives, mixed with old data.
- **Splits.** Generator patients, detector training patients and test patients never overlap.
- **Fair comparison.** Every detector sees half positive and half negative batches and gets the same number of steps. Only the source of the
  positives changes.

## Two things that went wrong first

- With the usual noise levels, the diffusion model ignored the diagnosis: left bundle branch block came out 119 ms wide rather than 138. A
  beat's shape survives heavy noise, so training has to spend more time there. Raising the noise range fixed it.
- My first fine-tuning was too gentle and produced half-sick beats that hurt the detectors. I noticed from detector scores in two early rounds, so
  this choice was not blind to the test patients. The replacement was picked by `tune.py`, which compares generated beats with training patients
  only. Then everything was rerun from the start.

## Limits

- One beat per recording cannot show rhythm problems, so conditions such as heart block or flutter are out of reach.
- Confidence intervals resample test patients. They do not cover the luck of which 10 patients were drawn, which matters: at 10
  recordings diffusion beat no synthetic data in 8 of 12 rounds.
- A much larger generator, or one trained on millions of ECGs, might do better. This one was trained on two CPU cores.
- Not a medical device.

## Run it

```bash
conda create -n rarebeats python=3.12 && conda activate rarebeats
pip install -r requirements.txt
python build.py                  # downloads 1.8 GB
python pretrain.py diffusion
python pretrain.py gan
python tune.py                   # optional: how the fine-tuning was chosen
python run.py                    # resumable
python analyze.py
python figures.py
python -m pytest
```

Wagner P, Strodthoff N, Bousseljot R, Samek W, Schaeffter T. *PTB-XL, a large publicly available electrocardiography dataset* (v1.0.3).
PhysioNet, 2022. doi:10.13026/kfzx-aw45
