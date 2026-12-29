# Energy per byte under memory contention (Jetson AGX Orin)

Measures how DRAM energy per byte and a victim program's bandwidth change when other CPU cores or the GPU compete for memory.

## Design

- **Workloads:** a single-core STREAM variant (the victim), CPU copy contenders, a CUDA copy contender, and a compute-only control with no memory traffic.
- **Runs:** randomized order with a recorded seed. Each run starts only after the memory power rail returns to its idle baseline.
- **Capture:** INA3221 memory-rail power, memory-controller activity and temperature. Power, controller and kernel data share one monotonic clock.
- **Analysis:** drops the first 2 s, requires a steady window of at least 10 s, and reports 95% t intervals across repetitions and Welch intervals against the control.

## Results (`data/campaign_v2`, 18 configurations x 10 repetitions)

Energy per byte is (rail power - idle power) / memory-controller bandwidth.

| Configuration | Controller bandwidth (GB/s) | Victim bandwidth relative to alone | Energy per byte (pJ) |
|---|---|---|---|
| Victim alone | 12.8 | 1.00 | 94.6 |
| Victim + compute-only control | 12.8 | 1.00 | 94.8 |
| Victim + 1 core | 26.5 | 0.97 | 66.8 |
| Victim + 8 cores | 68.3 | 1.21 | 49.3 |
| Victim + 11 cores | 77.2 | 0.55 | 46.1 |
| Victim + 11 cores + GPU | 148.8 | 0.36 | 33.4 |
| Victim + GPU | 173.1 | 1.05 | 29.8 |

Open question: the victim runs faster than alone with 8 contending cores and with the GPU. The cause has not been established here.

## Reproduce the analysis

    pip install numpy scipy matplotlib
    python3 scripts/analyze_energy.py --campaign data/campaign_v2 --out /tmp/analysis

## Run on the board

Needs a Jetson AGX Orin, CUDA, and permission to read the INA3221 sensor.

    make
    python3 scripts/run_experiment.py --outdir data/new_campaign --reps 10

## Limits

- One board. Bus width and peak bandwidth come from NVIDIA documentation, not measurement.
- With 11 contending cores, the capture process shares a core with a contender.

## Credits

`src/stream_per_iter.c` is a variant of the STREAM benchmark by John D. McCalpin. It is not a STREAM Run Rules submission.
