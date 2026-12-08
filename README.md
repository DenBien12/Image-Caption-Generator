# Image Caption Generator

Upload an image to generate a caption and see its inference time. This project compares three models on Flickr8k.

| Model | Architecture |
|---|---|
| CNN–LSTM | Frozen pretrained ResNet-18 with a trained LSTM decoder |
| CNN–Attention–LSTM | Frozen ResNet-18 with spatial attention and a trained LSTM decoder |
| BLIP | Pretrained vision encoder and text decoder, evaluated with frozen weights |

## Setup

Run commands from the project root with your virtual environment activated.

~~~powershell
python -m pip install -r requirements.txt
python -m nltk.downloader wordnet
$env:TORCH_HOME = Join-Path (Get-Location) '.venv/torch-cache'
$env:HF_HOME = Join-Path (Get-Location) '.venv/huggingface-cache'
~~~

Place Flickr8k images in data/raw/Images/ and captions in data/raw/captions.txt. The saved split assigns 6,472 images to training, 809 to validation, and 810 to testing, with five captions per image.

Use [data_exploration.ipynb](notebooks/data_exploration.ipynb) for dataset inspection and split generation. Build the vocabulary from training captions and save it to artifacts/vocabulary.json before training.

Raw datasets and trained checkpoints are excluded from Git. ResNet-18 and BLIP weights download on first use.

## Run the app

The Gradio app loads a trained CNN checkpoint and displays its caption and inference time.

~~~powershell
python -m app.interface --checkpoint artifacts/checkpoints/cnn_attention_lstm_best.pt
~~~

Open the URL printed in the terminal and upload an image. Run python -m app.interface to use the baseline checkpoint.

## Train and evaluate

Train each CNN model for five epochs using the complete training and validation splits.

~~~powershell
python -m training.trainer --train-images 0 --val-images 0 --epochs 5
python -m training.trainer --model cnn_attention_lstm --train-images 0 --val-images 0 --epochs 5
~~~

Each run starts fresh and writes its model's checkpoint and loss history under artifacts/.

Evaluate the three models on the same test images.

~~~powershell
python -m evaluation.evaluate
python -m evaluation.evaluate --checkpoint artifacts/checkpoints/cnn_attention_lstm_best.pt
python -m evaluation.evaluate --model blip
~~~

BLIP uses its pretrained weights directly. It has no local training loss curve in this experiment.

## Results

All scores use the same 810 test images and five reference captions per image. Timing was measured on CPU with four PyTorch threads.

| Metric | CNN–LSTM | Attention–LSTM | Pretrained BLIP |
|---|---:|---:|---:|
| Best validation loss | 2.7584 | 2.7255 | — |
| BLEU-1 | 0.5570 | 0.5680 | 0.5685 |
| BLEU-2 | 0.3403 | 0.3696 | 0.4380 |
| BLEU-3 | 0.2138 | 0.2432 | 0.3175 |
| BLEU-4 | 0.1363 | 0.1625 | 0.2244 |
| METEOR | 0.3626 | 0.4073 | 0.3821 |
| ROUGE-L | 0.3955 | 0.4258 | 0.5232 |
| CIDEr | 0.2874 | 0.4155 | 0.6040 |
| Average inference, seconds | 0.1351 | 0.1223 | 2.5423 |

BLIP scores highest on most caption metrics. Attention–LSTM has the highest METEOR and lowest measured latency. BLIP also benefits from external pretraining.

Evaluation uses corpus BLEU, NLTK METEOR, best-reference ROUGE-L F1 with stemming, and pycocoevalcap CIDEr. Tokenization and model training histories affect comparisons. Reported inference time includes image loading, preprocessing, and generation, with model loading and warm-up excluded.

## Examples and loss curves

Open [model_results.ipynb](notebooks/model_results.ipynb) to view loss curves and compare all three models on the same 15 images. Each example includes predictions, human references, inference times, and review notes.

- [Baseline loss curve](results/loss_curves.png)
- [Attention loss curve](results/cnn_attention_lstm/loss_curves.png)
- [15 comparison figures](results/examples/comparison)
- [Editable review notes](results/examples/comparison_review.csv)

![Example comparison](results/examples/comparison/example_08.png)

Common failures include incorrect actions, invented objects, missed object counts, and omitted details. Attention improves some relationships and activities. BLIP often produces accurate but shorter descriptions that leave out details.

The current baseline loss CSV is from a two-epoch run, while the reported baseline metrics are from epoch 5. Restore the matching history before regenerating its loss curve.

## Fine-tune ResNet layer4

Start from the trained attention checkpoint to adapt its final ResNet stage. Earlier stages and batch-normalization statistics stay fixed. Learning rates default to 1e-5 for layer4 and 1e-4 for the attention decoder. The source checkpoint supplies the vocabulary and model weights.

~~~powershell
python -m training.trainer --model cnn_attention_lstm --finetune-from artifacts/checkpoints/cnn_attention_lstm_best.pt --train-images 0 --val-images 0 --epochs 3
~~~

This runs three additional epochs with a fresh optimizer. It saves both encoder and decoder weights to artifacts/checkpoints/cnn_attention_lstm_finetuned_best.pt and records losses in artifacts/logs/cnn_attention_lstm_finetuned_history.csv. Epoch numbering continues from the source checkpoint.

~~~powershell
python -m evaluation.evaluate --checkpoint artifacts/checkpoints/cnn_attention_lstm_finetuned_best.pt
python -m app.interface --checkpoint artifacts/checkpoints/cnn_attention_lstm_finetuned_best.pt
~~~

Evaluation exports to results/cnn_attention_lstm_finetuned/. Select the checkpoint using validation results before test evaluation.

## Train with Flickr30k

The downloaded files are read from data/raw/flickr30k_images/results.csv and its nested flickr30k_images/ image folder.

~~~powershell
python -m data_processing.flickr30k
python -m training.trainer --dataset flickr30k --model cnn_attention_lstm --train-images 0 --val-images 0 --epochs 20 --patience 3
~~~

Preparation uses only Flickr30k, recovers the malformed annotation in memory, and builds a training-only vocabulary. Unique images are sorted, shuffled with seed 42, and divided into custom 80/10/10 training, validation, and test splits. For 31,783 images this gives 25,426 training, 3,178 validation, and 3,179 test images. All five captions stay with their image. These are custom splits, not official benchmark splits; report their scores separately from Flickr8k results. Rerun preparation after updating from the previous Flickr8k holdout setup; this replaces the generated Flickr30k captions, splits, and vocabulary. Start a new training run with a separate output directory.

Training starts with a fresh decoder and frozen ResNet features. Twenty epochs is a maximum. Training stops after three epochs without a validation-loss improvement of at least 0.001, reduces the learning rate on a plateau, and saves the lowest-loss checkpoint. The vocabulary contains 11,949 tokens, so compare caption metrics across datasets rather than interpreting their validation losses as directly equivalent.

The new files use Flickr30k-specific names, including artifacts/flickr30k_vocabulary.json, artifacts/checkpoints/flickr30k_cnn_attention_lstm_best.pt, and artifacts/logs/flickr30k_cnn_attention_lstm_history.csv.

~~~powershell
python -m evaluation.evaluate --checkpoint artifacts/checkpoints/flickr30k_cnn_attention_lstm_best.pt
python -m app.interface --checkpoint artifacts/checkpoints/flickr30k_cnn_attention_lstm_best.pt
~~~

Evaluation reads the dataset name stored in the checkpoint and exports to results/flickr30k/cnn_attention_lstm/. The existing results notebook continues to show the Flickr8k experiments.

## Compare decoding strategies

The CNN decoders accept beam widths 1, 3, and 5, or another positive integer. Width 1 uses greedy decoding. Wider beams retain several candidate captions and rank them by summed log probability divided by generated length raised to the length penalty. The default penalty is 0.7; generated length includes the end token and excludes the start token. A penalty of 0 uses the summed log probability and 1 uses its per-token average.

Evaluate each strategy on the same validation images using the same trained checkpoint. Run the following with widths 1, 3, and 5, then compare caption metrics and latency.

~~~powershell
python -m evaluation.evaluate --checkpoint artifacts/checkpoints/cnn_attention_lstm_finetuned_best.pt --split validation --beam-width 3 --length-penalty 0.7
~~~

Beam-search outputs use a separate beam_3_lp_0.7 folder under the selected model's results directory, followed by the validation folder. Metrics record the decoding strategy, width, and length penalty. Select settings on validation data before final test evaluation. BLIP evaluation also accepts these flags through its native generation method.

~~~powershell
python -m app.interface --beam-width 3 --length-penalty 0.7
~~~

The upload app loads the selected checkpoint once and includes decoding time in the displayed latency. Compare wider beams for both caption quality and speed.
