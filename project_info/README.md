# Challenge 2.2 — Graphene Force-Field Discovery

**Use atomic-resolution STEM data to uncover the physical interactions governing local atomic structure and dynamics.**

### The challenge

You are given a 50-frame HAADF-STEM video of Si-doped graphene, together with atomic
coordinates and species labels (C vs. Si) extracted from it. Your task is to connect the
observed atomic configurations — and how they evolve — to a **physically meaningful
interaction law or model**: something that describes *why* the atoms sit where they sit and
move how they move, not just a description of where they happened to be.

You're free to combine approaches: microscopy analysis, atomistic simulation, analytical
models, machine-learned potentials, statistical methods, or anything else you can physically
justify. There is no single intended method.

### Expected output

A **quantitative physical description of the atomic interactions** that is consistent with
the observed STEM data and, ideally, can explain or predict structures or dynamics beyond
those used to construct it.


### What does "force field" / "interaction law" mean here?

Loosely: a rule that tells you the energy (or the force) between atoms as a function of the
distance between them, usually written **U(r)** for energy or **F(r) = −dU/dr** for force,
where *r* is the distance between two atoms. A simple intuition is a spring: pull two atoms
too close together and they repel; pull them too far apart and they attract back; somewhere
in between is a comfortable resting distance. Real interatomic potentials aren't simple
springs, but they have a similar qualitative shape — a minimum (the preferred/equilibrium
distance) with repulsion on one side and a weaker, longer-ranged attraction on the other,
like the example below.

<img src="assets/force_curve_illustration.png" alt="Illustrative generic potential well U(r) and its force curve F(r)" width="700"/>

*A generic, textbook-shaped interatomic potential and its derivative (the force curve) —
**not derived from the dataset in this notebook in any way**, and the numbers on it are made
up purely for illustration. It exists so that terms like "potential well," "equilibrium
distance," and "force curve" mean something concrete before you start.*

### A note on the raw images

The image also contains point defects, larger holes, and amorphous Si (the brighter,
irregular patches) — not just ordered lattice and individual atoms. The atom-detection
pipeline excludes these regions, and no detected atom will fall inside them.

## What is expected?

1. **A quantitative physical description of the atomic interactions** (per the challenge
   statement above) — e.g. an explicit U(r) and/or F(r), a fitted model with parameters, or
   an equivalent quantitative result, for at least the Si–C bond (and ideally the C–C bond
   too, for comparison).

2. **Some form of validation or sanity check for each result you report.** A
   force-distance curve with no way to check it against anything is not a complete answer —
   it's just a shape. How you validate is up to you: comparison to an independent method,
   comparison to a known/published reference value, or something else you can justify.

## Reference

Valleti, M., Ziatdinov, M., Kalinin, S.V. "Exploring order parameters and dynamic
processes in disordered systems via variational autoencoders." Science Advances 7, eabd5084
(2021). [arXiv:2006.10267](https://arxiv.org/abs/2006.10267)

## Getting started

Open `graphene_force_field_discovery.ipynb` for the data download, loading code and start working on the problem statement.