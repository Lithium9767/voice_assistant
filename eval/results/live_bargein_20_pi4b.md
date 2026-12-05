# 树莓派 4B 75% 音量 20 次真人打断实测

- 硬件与参数：ReSpeaker 6-Mic（PGA 24 dB）+ 3.5 mm 外放 75% + PipeWire WebRTC `pure_aec` + `vad_threshold=0.50` + `backchannel_max_ms=850`
- 总轮数：20 | 成功打断：**18/20** | 漏打断率：**10.0%**
- 软件停播延迟（`barge_in_triggered → flush`）：中位数 **0.24 ms**，P95 **0.29 ms**
- 物理停播延迟（`barge_in_triggered → 电气输出 < -55 dBFS`）：中位数 **0.0 ms**，P95 **214.5 ms**（样本数 18）
