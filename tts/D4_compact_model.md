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
