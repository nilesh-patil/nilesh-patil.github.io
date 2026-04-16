---
title: "SimuCell3D: HPC tissue mechanics in C++"
collection: portfolio
permalink: /portfolio/simucell3d/
date: 2026-03-02
excerpt: "Performance-oriented fork of an ETH-developed C++ framework for 3D tissue mechanics at subcellular resolution. v2.1.0 puts the hot loops on run-time OpenMP schedules, grows the benchmark tissue to its 150,000-cell target and gets to a given size nearly twice as fast as a patched v1.0, which needs 1.7 times the memory."
repo: https://github.com/nilesh-patil/simucell3d
tags: [cpp, hpc, openmp, computational-biology, simulation]
---

## Problem

[SimuCell3D](https://www.nature.com/articles/s43588-024-00620-9) simulates 3D tissue mechanics (cell division, polarization, adhesion) at subcellular resolution. I picked it up to learn HPC on a real scientific code base, test how far I can push the performance using coding agents & to grow bigger tissues with it. On my runs v1.0 kept about half of the cores busy, and I struggled to get it through its growth benchmark : built from the tag it stopped at 128 cells, and with two crash fixes ported back its best run stopped at about 93k.

## Approach

- Gave the hot loops `schedule(runtime)` and one OpenMP schedule per loop group (dynamic for contact detection, guided for the force loops; the refiner is still static), and replaced each contact-grid voxel's linked list with a vector.
- Made long runs keep going : a cell whose mesh goes unstable is removed, and a division that can't be closed is refused and tried again later.
- A v1.0 command line and its XML parameter tags are still accepted, though parameter files have moved and some options changed in v2.1.

Result: on the growth benchmark `v2.1.0` reached its 150k-cell target in three of seven long runs, in about 42 hours with 16 threads. Three more were still growing past 140k cells at the 48-hour limit and one hung. Next to `v1.0` with the two crash fixes it gets to a given size **about 1.9 times as fast**, keeps 78% of eight cores busy where the patched build keeps 47%, and holds 8 GiB at 60k cells where the patched build holds about 14. It finished **17 of 20** benchmark cases, against 6 for `v1.0` built from the tag and 8 for the patched build. No run separates the schedules from the vector, so the speedup is the two together. The growth benchmark runs at a quarter of the shipped time step, because at the shipped step `v2.1.0` removes cells as unstable. Time integration and the contact-grid build are still serial.

## Links

- **Repo**: [github.com/nilesh-patil/simucell3d](https://github.com/nilesh-patil/simucell3d)
- **Documentation**: [nilesh42.science/simucell3d](https://www.nilesh42.science/simucell3d/)
- **Deep dive**: [OpenMP scheduling in SimuCell3D - 3D tissue simulations at nearly twice the speed]({{ '/posts/simucell3d-adaptive-openmp-scheduling/' | relative_url }}) - how far, how fast and on how much memory, across two cloud VM benchmarks of 480 runs, and what is still open.
- **Reference paper**: Runser et al., [SimuCell3D](https://www.nature.com/articles/s43588-024-00620-9), *Nature Computational Science* (2024)
