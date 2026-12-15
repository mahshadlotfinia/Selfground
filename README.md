# Adaptation with few labeled medical images reduces the advantage of larger vision-language models

This is the official repository of the paper **Adaptation with few labeled medical images reduces the advantage of larger vision-language models**.

## Overview

The code asks open-weight vision-language models yes-or-no questions about images of 32 findings in 8 imaging modalities: chest radiography, mammography, CT, MRI, ultrasound, funduscopy, dermoscopy, and histopathology. Each question set has as many images with a finding as without it. A model answers with the probability of Yes, normalized over the Yes and No tokens at the start of its answer. For each model and finding, the code fits a logistic regression on the image tokens of the model from a small labeled sample of the questions, i.e., the classifier, and combines its score with the answer of the model in a second logistic regression, i.e., the fused answer. The classifier and the fused answer are evaluated on the other questions of each draw of the labeled sample. The code also trains small models with low-rank adaptation (LoRA) on the labeled images and on unlabeled development images whose targets are the fused answers. It evaluates the trained models under image replacement, referral sentences added to the question, recorded clinical indications, findings without labeled images, external sets, public benchmarks, and chest radiograph questions answered by radiologists. Performance is estimated with a bootstrap over the groups of the questions, i.e., patients, lesions, studies, slides, or volumes.

## Installation

```bash
git clone https://github.com/mahshadlotfinia/selfground.git
cd selfground
```

Install NumPy, SciPy, pandas, openpyxl, PyYAML, tqdm, Pillow, h5py, SimpleITK, pyarrow, joblib, threadpoolctl, httpx, huggingface_hub, safetensors, PyTorch, Transformers, and PEFT. The preprocessing of LNDb reads its RAR archives with bsdtar (libarchive).

## Configuration

Every path, dataset, model, and setting is in `config/config.yaml`. Replace every `/PATH` with the locations of the datasets, of the inputs, and of the output folder. Set `hf_token` to a Hugging Face access token for the gated repositories, or set the environment variable named by `hf_token_env`.

The code reads these inputs:

- `sources.question_sets_dir` is the folder with a manifest for each question set, external set, and benchmark (`manifest_<set>.csv`, one row per question with `question_id`, `modality`, `finding`, `dataset`, `case_id`, `group_id`, `partition`, `label`, `image_path`, and `input_size`, and for a question set also the two replacement images of each question in the columns `swap_same_case_id`, `swap_same_group_id`, `swap_same_image_path`, `swap_opp_case_id`, `swap_opp_group_id`, and `swap_opp_image_path`). The same folder holds the pool of replacement images of each question set (`pools_<set>.csv` with `case_id`, `finding`, `label`, and `group_id`).
- `sources.partitions_dir` is the folder of the partition of each dataset into evaluation and development images (`<dataset>.csv` with `case_id`, `dataset`, `key`, `group_id`, `split`, `partition`, and `image_path`).
- `sources.runs_dir` is the folder of the zero-shot answers of every model of the panel (`<set>/<model>/<condition>.jsonl`, one record per question with `question_id`, `finding`, `label`, `p_yes`, `parsed_answer`, `repeat`, `input_key`, and `prompt_tokens`).
- `inputs.indication_case_set` lists the MIMIC-CXR radiographs with a recorded clinical indication (`case_id`, `subject_id`, `image_key`, `report_rel_path`, `indication_text`, and a reference code `code_<finding>` for each finding of `answers.indication_findings`).
- `inputs.reader_cases_csv` lists the chest radiograph questions answered by radiologists (`case_id`, `subject_id`, `image_path`, `finding`, `label`, `label_source`, and `question`). The analysis leaves out the questions whose `label_source` is listed in `answers.reader_left_out`, i.e., whose reference answer comes from an uncertain mention.

`data_loader/source_inputs.py` reads the manifests, the partitions, and the zero-shot answers, `data_loader/indication_cases.py` reads the radiographs with an indication, and `Inference/tasks.py` reads the questions answered by radiologists.

## Analyses and modules

Each entry point takes the path of `config/config.yaml`. `main_image_tokens`, `main_fuse`, and `main_backbone_inputs` also take the name of a model, `main_answers` the name of a model or of a training run, `main_train_run` the name of a training run, and `main_preprocess_download` the name of a dataset.

- **Inputs.** `main_check_inputs` in `data_loader/source_inputs.py` compares the question sets, the partitions, the zero-shot answers, and the case sets with the counts of the configuration. `main_model_facts` in `models/panel.py` counts the parameters of every model. `main_render_questions` in `data_loader/render.py` writes the model inputs of the questions. `main_preprocess_download` and `main_build_new_externals` in `data_loader/downloads.py` prepare the 4 further external sets and draw their questions.
- **Classifier and fused answer.** `main_image_tokens` in `features/extract.py` extracts the image tokens of a model. `main_draws` in `heads/draws.py` draws the labeled samples of each finding, and `main_fuse` in `heads/fuse.py` fits the classifier and the fused answer on each draw and scores the test questions.
- **Training.** `main_dev_labels` and `main_dev_samples` in `data_loader/dev_sets.py` label the development images and draw the labeled and the unlabeled images of each seed and setting, and `main_render_dev` in `data_loader/dev_renders.py` writes their model inputs. `main_backbone_inputs` in `Inference/answers.py` computes the zero-shot answers and the image tokens of a small model on the development images. The targets of its training are built from them. `main_teachers_sweep` in `training/teacher.py` builds the targets of every training run, and `main_train_run` in `training/train.py` trains one run. `main_answers` in `Inference/answers.py` asks a zero-shot or trained model the questions of every task.
- **Analyses.** `main_fused_answers` in `analysis/fused_answers.py` summarizes the AUROC and the sensitivity of the zero-shot answers, the classifier, and the fused answer of every model and finding over the draws of the labeled images. `main_external_hospitals` in `analysis/external_hospitals.py` evaluates the fused answer on the external sets. `main_trained_models` in `analysis/trained_models.py` compares the trained models with their zero-shot answers, their fused answers, and the largest model of their series. `main_image_replacement` in `analysis/image_replacement.py` analyzes the replaced images. `main_referral_text` in `analysis/referral_text.py` analyzes the referral sentences, their comprehension, and the recorded indications. `main_training_settings` in `analysis/training_settings.py` compares the other training settings with the main training. `main_without_labels` in `analysis/without_labels.py` analyzes the findings without labeled images and the benchmarks. `main_settings_and_readers` in `analysis/settings_and_readers.py` analyzes the label budgets, the numbers of unlabeled images, the prevalence, the learning rates, and the questions answered by radiologists. `main_reported_statistics` in `analysis/reported_statistics.py` computes the counts, medians, means, ranges, and ratios reported in the paper. For them, `analysis/original_probabilities.py` computes the zero-shot AUROC on the original probability of Yes over the draws of the labeled images and compares the smallest and the largest model of each size series, `analysis/draw_intervals.py` summarizes each comparison without training over these draws, `analysis/selection_and_adaptation.py` selects a model with the labeled images of each draw and scores the fused answer of the selected small model, `analysis/paired_tests.py` compares the trained models with their zero-shot answers in a paired bootstrap test over groups (`analysis/paired_statistics.py`), and `analysis/manuscript_estimates.py` sets the families of the false discovery rate correction.

The entry points of the inputs, the classifier, the training, and the inference write their results atomically, resume an interrupted run, and skip the units they have finished. The analysis entry points write their tables to the output folder.

## Citation

If you use this repository, please cite our paper:

```bibtex
@article{lotfinia2026adaptation,
  title  = {Adaptation with few labeled medical images reduces the advantage of larger vision-language models},
  author = {Lotfinia, Mahshad and Alhaskir, Mohamed and Bienzeisler, Jonas and Maier, Andreas and Tayebi Arasteh, Soroosh},
  year   = {2026}
}
```

## License

MIT License. See `LICENSE` for details.
