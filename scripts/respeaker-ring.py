"""Keep the 12 APA102 LEDs of a ReSpeaker Pi HAT softly lit."""

from contextlib import ExitStack
from pathlib import Path
import signal
from threading import Event
from time import sleep

import gpiod
from gpiod.line import Direction, Value

GPIO_CHIP = "/dev/gpiochip0"
POWER, DATA, CLOCK = 5, 10, 11
LED_COUNT = 12


def frame(level):
    # Equal B/G/R values give a neutral white on either ring color ordering.
    pixel = bytes((0xE0 | 8, level, level, level))
    return bytes(4) + pixel * LED_COUNT + bytes((0xFF,)) * 4


def request_outputs(pins):
    settings = gpiod.LineSettings(direction=Direction.OUTPUT, output_value=Value.INACTIVE)
    return gpiod.request_lines(GPIO_CHIP, consumer="respeaker-ring", config={pins: settings})


def gpio_writer(lines):
    def write(data):
        for byte in data:
            for shift in range(7, -1, -1):
                bit = Value.ACTIVE if byte & (1 << shift) else Value.INACTIVE
                lines.set_value(DATA, bit)
                lines.set_value(CLOCK, Value.ACTIVE)
                lines.set_value(CLOCK, Value.INACTIVE)
        lines.set_value(DATA, Value.INACTIVE)
    return write


def main():
    stop = Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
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
            write = gpio_writer(pins)
        power.set_value(POWER, Value.ACTIVE)
        try:
            sleep(0.05)
            write(frame(28))
            print("Sent steady white to all 12 ReSpeaker LEDs", flush=True)
            stop.wait()
        finally:
            try:
                write(frame(0))
            finally:
                power.set_value(POWER, Value.INACTIVE)


if __name__ == "__main__":
    main()
