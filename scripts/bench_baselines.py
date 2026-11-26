import csv
import os
import sys
import time
import traceback


def test_qa():
    print("\n================ [1/3] QA BASELINE (TF-IDF) ================")
    qa_dir = os.path.expanduser("~/baselines/qa_base")
    os.chdir(qa_dir)
    sys.path.insert(0, qa_dir)

    t0 = time.perf_counter()
    from jiebaSegment import Seg
    from sentenceSimilarity import SentenceSimilarity

    seg = Seg()
    seg.load_userdict("./userdict/userdict.txt")
    q_list, a_list = [], []
    with open("./data/qa_.csv", "r", encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                q_list.append(row[0])
                a_list.append(row[1])
    ss = SentenceSimilarity(seg)
    ss.set_sentences(q_list)
    ss.TfidfModel()
    t_init = (time.perf_counter() - t0) * 1000

    queries = ["头晕怎么办？", "心慌气短是怎么回事", "胸口痛需要做什么检查"]
    print(f"Loaded {len(q_list)} QA pairs, init={t_init:.1f} ms")
    for q in queries:
        tq = time.perf_counter()
        idxs, scores = ss.similarity_k(q, 3)
        dt = (time.perf_counter() - tq) * 1000
        if not idxs:
            print(f"  Q: {q} -> No match (OOV in 17-item TF-IDF dict, {dt:.2f} ms)")
            continue
        top_idx = idxs[0]
        top_score = scores[0][1] if isinstance(scores[0], (tuple, list)) else float(scores[0])
        print(f"  Q: {q} -> Top1(idx={top_idx}, score={top_score:.3f}, {dt:.2f} ms): {a_list[top_idx][:40]}...")


def test_wenet():
    print("\n================ [2/3] WENET ASR BASELINE ================")
    wenet_dir = os.path.expanduser("~/baselines/wenet")
    os.chdir(wenet_dir)
    sys.path.insert(0, wenet_dir)

    import soundfile as sf
    import torch
    import torchaudio.compliance.kaldi as kaldi
    import yaml
    from my_loadwav import load_wav
    from wenet.transformer.asr_model import init_asr_model
    from wenet.utils.checkpoint import load_checkpoint

    torch.set_num_threads(4)
    wav_path = "data/BAC009S0724W0121.wav"
    info = sf.info(wav_path)
    dur = info.duration
    print(f"Audio: {wav_path}, sr={info.samplerate}, duration={dur:.3f} s")

    t0 = time.perf_counter()
    with open("pkd/train.yaml", "r") as fin:
        configs = yaml.load(fin, Loader=yaml.FullLoader)
    model = init_asr_model(configs)
    load_checkpoint(model, "pkd/avg_20.pt")
    model.eval()
    char_dict = {}
    with open("data/lang_char.txt", "r", encoding="utf-8") as fin:
        for line in fin:
            arr = line.strip().split()
            char_dict[int(arr[1])] = arr[0]
    eos = len(char_dict) - 1
    t_load = time.perf_counter() - t0
    print(f"Model loaded in {t_load:.2f} s")

    def decode_ids(ids):
        out = []
        for w in ids:
            if w == eos:
                break
            out.append(char_dict[w])
        return "".join(out)

    with torch.no_grad():
        t_f0 = time.perf_counter()
        waveform, sr = load_wav(wav_path)
        waveform = waveform * (2 ** 15)
        mat = kaldi.fbank(waveform, num_mel_bins=80, dither=0.0, energy_floor=0.0, sample_frequency=sr)
        feats = mat.unsqueeze(0)
        feats_lengths = torch.tensor([feats.shape[1]])
        t_feat = time.perf_counter() - t_f0

        # Mode 1: attention (beam=10, course default)
        t1 = time.perf_counter()
        hyps = model.recognize(feats, feats_lengths, beam_size=10, decoding_chunk_size=-1)
        t_att = time.perf_counter() - t1
        txt_att = decode_ids(hyps[0].tolist())
        print(f"  [attention beam=10] text='{txt_att}' | feat={t_feat*1000:.1f}ms, decode={t_att:.3f}s, total={t_feat+t_att:.3f}s, RTF={(t_feat+t_att)/dur:.3f}")

        # Mode 2: ctc_greedy_search (non-autoregressive)
        t2 = time.perf_counter()
        hyps_ctc = model.ctc_greedy_search(feats, feats_lengths, decoding_chunk_size=-1)
        t_ctc = time.perf_counter() - t2
        txt_ctc = decode_ids(hyps_ctc[0])
        print(f"  [ctc_greedy_search] text='{txt_ctc}' | feat={t_feat*1000:.1f}ms, decode={t_ctc:.3f}s, total={t_feat+t_ctc:.3f}s, RTF={(t_feat+t_ctc)/dur:.3f}")


def patch_tacotron2(t2_dir):
    patches = [
        (
            "common/stft.py",
            "fft_window = pad_center(fft_window, filter_length)",
            "fft_window = pad_center(fft_window, size=filter_length)",
        ),
        (
            "common/layers.py",
            "mel_basis = librosa.filters.mel(sampling_rate, filter_length, n_mel_channels, mel_fmin, mel_fmax)",
            "mel_basis = librosa.filters.mel(sr=sampling_rate, n_fft=filter_length, n_mels=n_mel_channels, fmin=mel_fmin, fmax=mel_fmax)",
        ),
        (
            "common/audio_processing.py",
            "win_sq = librosa_util.pad_center(win_sq, n_fft)",
            "win_sq = librosa_util.pad_center(win_sq, size=n_fft)",
        ),
    ]
    for rel, old, new in patches:
        p = os.path.join(t2_dir, rel)
        txt = open(p, "r", encoding="utf-8").read()
        if old in txt:
            open(p, "w", encoding="utf-8").write(txt.replace(old, new))
            print(f"  [Patched librosa>=0.10] {rel}")
    # Guard unused matplotlib import in plot.py (only needed during training visualization)
    plot_p = os.path.join(t2_dir, "plot.py")
    plot_txt = open(plot_p, "r", encoding="utf-8").read()
    if plot_txt.startswith("import matplotlib"):
        open(plot_p, "w", encoding="utf-8").write(
            "def plot_alignment(*args, **kwargs):\n    pass\n"
        )
        print("  [Patched inference-only stub] plot.py")
    # Guard unused tensorboard import in train.py
    train_p = os.path.join(t2_dir, "train.py")
    train_txt = open(train_p, "r", encoding="utf-8").read()
    old_tb = "from torch.utils.tensorboard import SummaryWriter"
    if old_tb in train_txt and "except ImportError:" not in train_txt:
        open(train_p, "w", encoding="utf-8").write(
            train_txt.replace(
                old_tb,
                "try:\n    from torch.utils.tensorboard import SummaryWriter\nexcept ImportError:\n    SummaryWriter = None",
            )
        )
        print("  [Patched optional tensorboard] train.py")


def test_tacotron2():
    print("\n================ [3/3] TACOTRON2 TTS BASELINE ================")
    t2_dir = os.path.expanduser("~/baselines/tacotron2")
    patch_tacotron2(t2_dir)
    os.chdir(t2_dir)
    sys.path.insert(0, t2_dir)

    import argparse
    import numpy as np
    import torch
    from common.audio_processing import griffin_lim
    from common.layers import TacotronSTFT
    from common.utils import save_wav
    from tacotron2.loader import get_tacotron2_model, parse_tacotron2_args
    from tacotron2.text import text_to_sequence
    from train import parse_training_args

    torch.set_num_threads(4)
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser = parse_training_args(parser)
    parser = parse_tacotron2_args(parser, add_help=False)
    args, _ = parser.parse_known_args(["-o", "outputs"])
    model = get_tacotron2_model(args, speaker_num=1, is_training=False)
    model.restore_checkpoint("logs/checkpoint_latest.pt")
    model.eval()
    stft = TacotronSTFT(
        args.filter_length, args.hop_length, args.win_length,
        args.n_mel_channels, args.sampling_rate, args.mel_fmin, args.mel_fmax,
    )
    t_load = time.perf_counter() - t0
    print(f"Model + STFT loaded in {t_load:.2f} s")

    # Test with official text.txt line 3 (verified prosody-tagged Mandarin sentence)
    sentence = "mu3 xiong2 #1 zhi2 li4 zhe5 #3 , yi2 fu4 #1 sui2 shi2 #1 yao4 #1 pu1 guo4 lai2 de5 #1 yang4 zi5 #3 ."
    seq = text_to_sequence(sentence, 0, ["basic_cleaners"])[:]
    sequences = torch.LongTensor([seq])
    text_lengths = torch.IntTensor([len(seq)])
    print(f"  Running model.infer (seq_len={len(seq)})...", flush=True)

    with torch.no_grad():
        t1 = time.perf_counter()
        outputs = model.infer(sequences, text_lengths)
        _, mels, _, _, mel_lengths = [o.cpu() for o in outputs]
        t_mel = time.perf_counter() - t1
        print(f"  model.infer done: mel_frames={mel_lengths[0].item()}, mel_shape={tuple(mels.shape)}, t_mel={t_mel:.3f}s", flush=True)

        mel = mels[0][:, : mel_lengths[0]]
        magnitudes = stft.inv_mel_spectrogram(mel)
        print(f"  inv_mel_spectrogram done: shape={tuple(magnitudes.shape)}", flush=True)

        # 1) Measure torchaudio FFT-based GriffinLim (50 iters)
        import torchaudio
        from common.utils import de_emphasize
        t2 = time.perf_counter()
        gl_ta = torchaudio.transforms.GriffinLim(
            n_fft=args.filter_length,
            n_iter=50,
            win_length=args.win_length,
            hop_length=args.hop_length,
            power=1.5,
        )
        wav_ta = de_emphasize(gl_ta(magnitudes).numpy())
        t_gl_ta = time.perf_counter() - t2
        print(f"  [FFT torchaudio.GriffinLim 50 iters] t_gl_ta={t_gl_ta:.3f}s", flush=True)

        # 2) Measure librosa FFT-based griffinlim (50 iters)
        import librosa
        t3 = time.perf_counter()
        mag_np = (magnitudes.numpy() ** 1.5)
        wav_fft = librosa.griffinlim(
            mag_np, n_iter=50, hop_length=args.hop_length, win_length=args.win_length
        )
        wav = de_emphasize(wav_fft)
        t_gl_fft = time.perf_counter() - t3
        print(f"  [FFT librosa.griffinlim 50 iters] t_gl_fft={t_gl_fft:.3f}s", flush=True)

    os.makedirs("outputs", exist_ok=True)
    out_wav = "outputs/bench_test.wav"
    save_wav(wav, out_wav, sr=args.sampling_rate)
    audio_dur = len(wav) / float(args.sampling_rate)
    print(f"  Input: '{sentence}'", flush=True)
    print(f"  Mel frames={mel_lengths[0].item()}, audio_dur={audio_dur:.2f}s", flush=True)
    print(f"  Tacotron2 mel={t_mel:.3f}s (mel RTF={t_mel/audio_dur:.3f})", flush=True)
    print(f"  Total w/ torchaudio FFT-GL={t_mel+t_gl_ta:.3f}s (RTF={(t_mel+t_gl_ta)/audio_dur:.3f})", flush=True)
    print(f"  Total w/ librosa FFT-GL={t_mel+t_gl_fft:.3f}s (RTF={(t_mel+t_gl_fft)/audio_dur:.3f})", flush=True)
    print(f"  Saved: {os.path.abspath(out_wav)}", flush=True)


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    tasks = [("qa", test_qa), ("wenet", test_wenet), ("tacotron2", test_tacotron2)]
    for name, fn in tasks:
        if only != "all" and only != name:
            continue
        try:
            fn()
        except Exception:
            print(f"[FAILED] {name}:", flush=True)
            traceback.print_exc()
