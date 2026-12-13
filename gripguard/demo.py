"""Simulate contact followed by slip. No hardware required."""
from monitor import GripMonitor, Sample


def main():
    monitor = GripMonitor()
    monitor.start(0.0)
    for step in range(9):
        sample = Sample(step * 0.02, (26,) * 4, (8,) * 4, slip_mm=0.5 if step >= 5 else 0)
        state = monitor.update(sample)
        print(f"{sample.time_s:.2f}s  {state:8}  {monitor.reason}")


if __name__ == "__main__":
    main()
