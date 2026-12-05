#!/usr/bin/env python3
"""Real-time ReSpeaker 6-Mic DOA LED Ring Visualizer.

Lights up ONLY the single APA102 LED pointing toward the active speaker
and turns all other 11 LEDs off. Runs directly on the Raspberry Pi host
using PipeWire (pw-record) + asr.beamforming.estimate_doa_gcc_phat + gpiod.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asr.beamforming import estimate_doa_gcc_phat

GPIO_CHIP = "/dev/gpiochip0"
POWER, DATA, CLOCK = 5, 10, 11
LED_COUNT = 12
SAMPLE_RATE = 16000
CHANNELS = 8
TARGET_NODE = "alsa_input.platform-soc_sound.multichannel-input"


def build_single_led_frame(
    active_idx: int | None,
    *,
    brightness: int = 16,
    r: int = 160,
    g: int = 230,
    b: int = 255,
) -> bytes:
    """APA102 frame: only active_idx is lit, all other 11 LEDs are off."""
    header = bytes(4)
    br = 0xE0 | max(1, min(31, int(brightness)))
    off_pixel = bytes((0xE0, 0, 0, 0))
    on_pixel = bytes((br, b, g, r))  # APA102 byte order: [0xE0|brightness, B, G, R]
    pixels = b"".join(on_pixel if i == active_idx else off_pixel for i in range(LED_COUNT))
    footer = bytes((0xFF,)) * 4
    return header + pixels + footer


def angle_to_led(angle_deg: float, *, offset_deg: float = 0.0, clockwise: bool = False) -> int:
    mapped = (-angle_deg if clockwise else angle_deg) + offset_deg
    return int(round((mapped % 360.0) / (360.0 / LED_COUNT))) % LED_COUNT


def main() -> None:
    parser = argparse.ArgumentParser(description="ReSpeaker 6-Mic DOA single-LED directional visualizer")
    parser.add_argument("--threshold-db", type=float, default=-45.0, help="Min 6-mic RMS dBFS to update DOA")
    parser.add_argument("--window-ms", type=int, default=160, help="DOA update window in ms")
    parser.add_argument("--hold-sec", type=float, default=1.5, help="Turn all LEDs off after silence (0 = keep last)")
    parser.add_argument("--offset-deg", type=float, default=0.0, help="Angle offset in degrees to align LED 0 with mic 0")
    parser.add_argument("--cw", action="store_true", help="Reverse LED ring direction (clockwise)")
    parser.add_argument("--brightness", type=int, default=18, help="APA102 global brightness (1-31)")
    args = parser.parse_args()

    import gpiod
    from gpiod.line import Direction, Value

    def request_outputs(pins):
        settings = gpiod.LineSettings(direction=Direction.OUTPUT, output_value=Value.INACTIVE)
        return gpiod.request_lines(GPIO_CHIP, consumer="doa-led-ring", config={pins: settings})

    def make_gpio_writer(lines):
        def write(data: bytes) -> None:
            for byte in data:
                for shift in range(7, -1, -1):
                    bit = Value.ACTIVE if byte & (1 << shift) else Value.INACTIVE
                    lines.set_value(DATA, bit)
                    lines.set_value(CLOCK, Value.ACTIVE)
                    lines.set_value(CLOCK, Value.INACTIVE)
            lines.set_value(DATA, Value.INACTIVE)
        return write

    # Stop static LED ring service if running so GPIO pins are free
    was_active = (
        subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", "respeaker-ring.service"],
            check=False,
        ).returncode
        == 0
    )
    if was_active:
        subprocess.run(["systemctl", "--user", "stop", "respeaker-ring.service"], check=False)

    stop = False

    def _on_sig(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    samples_per_chunk = int(SAMPLE_RATE * args.window_ms / 1000)
    bytes_per_chunk = samples_per_chunk * CHANNELS * 2

    try:
        with ExitStack() as resources:
            power = resources.enter_context(request_outputs((POWER,)))
            if Path("/dev/spidev0.1").exists():
                import spidev
                spi = spidev.SpiDev()
                spi.open(0, 1)
                resources.callback(spi.close)
                spi.max_speed_hz = 1_000_000
                write = spi.writebytes2
            else:
                pins = resources.enter_context(request_outputs((DATA, CLOCK)))
                write = make_gpio_writer(pins)

            power.set_value(POWER, Value.ACTIVE)
            time.sleep(0.05)
            write(build_single_led_frame(None))

            cmd = [
                "pw-record",
                "--target", TARGET_NODE,
                "--format", "s16",
                "--rate", str(SAMPLE_RATE),
                "--channels", str(CHANNELS),
                "-",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            resources.callback(lambda: (proc.terminate(), proc.wait(timeout=3)))

            # Skip WAV header (44 bytes) if pw-record emits one on stdout
            assert proc.stdout is not None
            head = proc.stdout.read(44)
            if not head.startswith(b"RIFF"):
                buf = bytearray(head)
            else:
                buf = bytearray()

            print(
                f"[DOA LED] Listening on 6-mic array (threshold={args.threshold_db} dBFS, "
                f"offset={args.offset_deg}°, cw={args.cw}). Speak around the ring!",
                flush=True,
            )

            last_led: int | None = None
            last_voice_t = 0.0

            try:
                while not stop:
                    need = bytes_per_chunk - len(buf)
                    data = proc.stdout.read(need)
                    if not data:
                        break
                    buf.extend(data)
                    if len(buf) < bytes_per_chunk:
                        continue
                    raw = bytes(buf[:bytes_per_chunk])
                    del buf[:bytes_per_chunk]

                    pcm = np.frombuffer(raw, dtype=np.int16).reshape(-1, CHANNELS)
                    mic6 = pcm[:, :6].astype(np.float32) / 32768.0
                    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(mic6 * mic6)) + 1e-12))

                    now = time.monotonic()
                    if rms_db >= args.threshold_db:
                        try:
                            angle = estimate_doa_gcc_phat(pcm, sr=SAMPLE_RATE)
                        except ValueError:
                            continue
                        led_idx = angle_to_led(angle, offset_deg=args.offset_deg, clockwise=args.cw)
                        last_voice_t = now
                        if led_idx != last_led:
                            write(build_single_led_frame(led_idx, brightness=args.brightness))
                            last_led = led_idx
                        print(f"[DOA LED] angle={angle:5.1f}° -> LED #{led_idx:2d} (rms={rms_db:5.1f} dB)", flush=True)
                    elif args.hold_sec > 0 and last_led is not None and (now - last_voice_t) >= args.hold_sec:
                        write(build_single_led_frame(None))
                        last_led = None
            finally:
                try:
                    write(build_single_led_frame(None))
                finally:
                    power.set_value(POWER, Value.INACTIVE)
    finally:
        if was_active:
            subprocess.run(["systemctl", "--user", "start", "respeaker-ring.service"], check=False)


if __name__ == "__main__":
    main()
