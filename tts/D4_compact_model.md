# D4 Compact Tacotron2 Model

The compact checkpoint was trained from the teacher Tacotron2 implementation
with CUDA on the `biaobei` training data.

| Parameter | Value |
| --- | --- |
| Decoder LSTM layers | 1 |
| Decoder hidden size | 512 |
| Training epochs | 50 |
| Batch size | 8 |
| Learning rate | 1e-3 fixed |
| Sampling rate | 22050 Hz |
| Checkpoint | `checkpoint_small.pt` |

The checkpoint is intentionally excluded from Git. Upload `checkpoint_small.pt`
to the team shared drive or group files and place it beside the Tacotron2
baseline weights when running the compact adapter.

The adapter must use the same compact architecture settings.

```text
decoder_rnn_dim=512
decoder_n_lstms=1
```

The teacher decoder contains two LSTM cells, `lstm0` and `lstm1`, in this checkpoint.
The `decoder_n_lstms=1` training argument does not mean that one cell is absent
from the saved state. Both cells use the compact hidden dimension of 512.

Use the CPU baseline with the teacher source and the checkpoint extracted from
the original delivery:

```bash
python -m tts.bench_tts --backend tacotron2 --teacher-repo /path/to/tacotron2 \
  --checkpoint /path/to/checkpoint_small.pt --device cpu \
  --decoder-rnn-dim 512 --decoder-n-lstms 1
```

The inference adapter uses the teacher acoustic model with an FFT-based
Griffin–Lim vocoder. Install PyTorch, librosa, SciPy, jieba, pypinyin, inflect and
Unidecode for this baseline.
