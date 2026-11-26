# Image Caption Generator

Upload a photograph to generate a caption and measure inference time. The baseline uses a frozen pretrained ResNet-18 encoder and a single-layer LSTM decoder.

## Run the upload app

From the project root, using the project's virtual environment, run the following in PowerShell.

~~~powershell
python -m pip install -r requirements.txt
python -m app.interface
~~~

Open the local URL printed in the terminal, upload an image, and click Submit. The app loads the model once at startup and runs a warm-up prediction. Captions reflect the limitations of the Flickr8k baseline.

The app requires artifacts/checkpoints/cnn_lstm_best.pt. This checkpoint contains the trained decoder and its vocabulary. On first use, torchvision downloads the matching pretrained ResNet-18 weights. The default cache is .venv/torch-cache. Model checkpoints and raw datasets are excluded from Git.

The interface measures image preprocessing through caption generation after Gradio has decoded the upload. The reported evaluation latency additionally includes opening the image file. Both measurements exclude model loading and warm-up.

## Dataset and model

Place the Flickr8k JPGs under data/raw/Images/ and its image,caption CSV under data/raw/captions.txt. The saved data/processed/image_splits.csv assigns 6,472 images to training, 809 to validation, and 810 to testing. Each image has five reference captions. The split is custom and uses random seed 42.

The 512-dimensional ResNet image vector initializes the LSTM's hidden and cell states. The decoder uses 256-dimensional embeddings and hidden states. It trains with next-token cross-entropy, excluding padding, and generates captions with greedy decoding for up to 30 tokens.

## Baseline results

The selected checkpoint is from epoch 5. Evaluation uses all 810 test images, five references per image, and CPU inference with four PyTorch threads.

| Measurement | Value |
|---|---:|
| best validation loss | 2.7584 |
| BLEU-1 | 0.5570 |
| BLEU-2 | 0.3403 |
| BLEU-3 | 0.2138 |
| BLEU-4 | 0.1363 |
| METEOR | 0.3626 |
| ROUGE-L | 0.3955 |
| CIDEr | 0.2874 |
| average inference seconds | 0.1351 |

Evaluation uses corpus BLEU without smoothing, NLTK METEOR, best-reference ROUGE-L F1 with stemming, and pycocoevalcap CIDEr with the project's tokenizer. The CIDEr implementation includes length and repetition penalties. Scores depend on the split, tokenization, and metric implementation.

![Training and validation cross-entropy](results/loss_curves.png)

## Review predictions

Open notebooks/model_results.ipynb in VS Code, select the project's virtual environment, and run all cells. It reads results/metrics.csv, results/generated_captions.csv, and artifacts/logs/cnn_lstm_history.csv. It exports the loss plot and fifteen caption figures under results/.

The examples were selected with pandas sample(n=15, random_state=42). Each figure contains its image, prediction, five human captions, measured latency, and a review note. Edit results/examples/review.csv to revise notes. These observations describe the sampled images and do not measure failure rates across the full test set. Use validation data when choosing model changes.

<details>
<summary>View the 15 reviewed test examples</summary>

![Reviewed caption example 1](results/examples/example_01.png)

![Reviewed caption example 2](results/examples/example_02.png)

![Reviewed caption example 3](results/examples/example_03.png)

![Reviewed caption example 4](results/examples/example_04.png)

![Reviewed caption example 5](results/examples/example_05.png)

![Reviewed caption example 6](results/examples/example_06.png)

![Reviewed caption example 7](results/examples/example_07.png)

![Reviewed caption example 8](results/examples/example_08.png)

![Reviewed caption example 9](results/examples/example_09.png)

![Reviewed caption example 10](results/examples/example_10.png)

![Reviewed caption example 11](results/examples/example_11.png)

![Reviewed caption example 12](results/examples/example_12.png)

![Reviewed caption example 13](results/examples/example_13.png)

![Reviewed caption example 14](results/examples/example_14.png)

![Reviewed caption example 15](results/examples/example_15.png)

</details>

## Observed failures

The model sometimes preserves the main subject and broad scene, such as a brown dog in water or a skier on snow. The reviewed examples also show several recurring mistakes.

- Actions and related activities are confused, including swimming versus running and skiing versus snowboarding.
- Generic phrases replace scene details, including a beach or snow being described as a field.
- Multiple subjects and their relationships are missed. Two dogs become one, cows are omitted, and a dog's flip is attributed to a person.
- Objects and attributes are invented or omitted, including hurdles, clothing colors, a tennis ball, and a necklace.

## Reproduce training and evaluation

Build the vocabulary from training captions and save it to artifacts/vocabulary.json before training. Keep the same saved image split assignments for model comparisons. The following commands run full baseline training and test evaluation. Training writes to the standard checkpoint and history paths.

~~~powershell
$env:TORCH_HOME = Join-Path (Get-Location) '.venv/torch-cache'
python -m training.trainer --train-images 0 --val-images 0 --epochs 5
python -m nltk.downloader wordnet
python -m evaluation.evaluate
~~~

For the initial dataset inspection and split-generation workflow, see notebooks/data_exploration.ipynb. Evaluation writes predictions and metrics to results/generated_captions.csv and results/metrics.csv. Later experiments can compare CNN–Attention–LSTM and BLIP using the same split and scoring settings.

The CNN–Attention–LSTM model uses a frozen ResNet-18 feature grid of 49 regions, each with 512 values. Additive attention weights the regions using the decoder's previous hidden state. At each word, the 512-value context is concatenated with the 256-value word embedding and passed to an LSTMCell with 256 hidden units. The average image feature initializes its hidden and cell states. Training uses the same saved splits, vocabulary, image transforms, loss, and learning rate as the baseline.

Run a small attention experiment first, then use the full split arguments for a complete run.

~~~powershell
python -m training.trainer --model cnn_attention_lstm --train-images 256 --val-images 64 --epochs 2
python -m training.trainer --model cnn_attention_lstm --train-images 0 --val-images 0 --epochs 5
~~~

Attention checkpoints and loss history use artifacts/checkpoints/cnn_attention_lstm_best.pt and artifacts/logs/cnn_attention_lstm_history.csv. Each training command starts a fresh run and writes to those paths. The model type is stored in new checkpoints. Checkpoints created before this change load as the CNN–LSTM baseline.

After selecting a trained attention checkpoint using validation results, run test evaluation and the upload interface with that checkpoint.

~~~powershell
python -m evaluation.evaluate --checkpoint artifacts/checkpoints/cnn_attention_lstm_best.pt
python -m app.interface --checkpoint artifacts/checkpoints/cnn_attention_lstm_best.pt
~~~

Attention evaluation exports to results/cnn_attention_lstm/. The existing baseline results notebook reads the baseline files. For an attention report, use the attention history and result files when plotting and reviewing examples.
