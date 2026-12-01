# Parallel Ray Tracer in C++

A C++17 ray tracer that renders reflective spheres above a ground plane and benchmarks three CPU scheduling strategies using `std::thread`.

![Ray-traced scene with reflective spheres](render.jpg)

## Build and run

Run these commands from the repository folder.

```bash
c++ -std=c++17 -O2 -pthread raytracer.cpp -o raytracer
./raytracer --preview --benchmark  # Quick test at 320 × 200
./raytracer --benchmark            # Full benchmark at 3840 × 2400
```

The program saves the baseline image as `preview.ppm` or `render.ppm` and compares the RGB values of every parallel result with the baseline.

## Benchmark results

These are the fastest configurations for each strategy in one full-resolution run on my Mac.

| Strategy | Threads | Tile size | Render time (ms) | Speedup |
|---|---:|:---:|---:|---:|
| Single-threaded baseline | 1 | — | 2886.135 | 1.000× |
| Static cyclic pixels | 4 | — | 770.909 | 3.744× |
| Static cyclic tiles | 4 | 16 × 16 | 752.301 | 3.836× |
| Dynamic tiles | 4 | 16 × 16 | 746.578 | 3.866× |

All 15 parallel configurations matched the baseline pixel for pixel. Dynamic scheduling with four threads and 16 × 16 tiles was fastest in this run.

See the [full benchmark report](REPORT.pdf) for the methodology, all configurations, and per-thread timings.
