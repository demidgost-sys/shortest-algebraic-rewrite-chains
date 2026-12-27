# Shortest Algebraic Rewrite Chains

This repository accompanies *Prompt Direction and Shortest Algebraic Rewrite Chains* by Demid Valiullin. The study compares spending two prompts in the same direction with spending one in each direction. An exact shortest-path search and a step checker score the resulting algebraic rewrite chains.

The repository includes the version 0.4 Zenodo release with 1,548 expression pairs, 3,096 reference chains, and recorded verdicts. The original files are under [`artifact/`](artifact/README.md). The artifact derives minimum lengths within a fixed set of rules and an eight-leaf bound.

## Try the checker

Open the live demo in [English](https://demidgost-sys.github.io/shortest-algebraic-rewrite-chains/) or [Русский](https://demidgost-sys.github.io/shortest-algebraic-rewrite-chains/ru/). After cloning the repository, you can also open [`docs/index.html`](docs/index.html) or [`docs/ru/index.html`](docs/ru/index.html) offline. Try the three example chains for task `g0170`, enter your own, or reverse the endpoints. The checker reports the first illegal transition or the number of extra steps and uses the full bounded component for that one task.

### A one-minute review of `g0170`

Keep the start and goal fixed. Change only the intermediate lines.

| Chain | Expected result | What this checks |
| --- | --- | --- |
| Two legal moves | Valid, zero extra moves | The reference minimum is reachable. |
| First move, undo it, then use the two-move chain | Valid, two extra moves | A detour affects length even when every move is legal. |
| Delete the middle line from the shortest chain | Invalid first move | Equal endpoints alone do not justify a single rewrite. |

I chose to measure validity and length separately. Codex helped with implementation and analysis. To review the distinction, try changing one line in the [demo](https://demidgost-sys.github.io/shortest-algebraic-rewrite-chains/) and predict which transition the checker will flag.

## Reproduce the paper's reported comparisons

From the root of the repository, run this with Python 3.12.

```sh
cd artifact
python -B -m analysis.verified_article_artifact reproduce
```

This verifies the reference chains and recomputes the estimates from the recorded verdicts. Checking the original model responses individually requires the original response logs. For the rules, file layout, and provenance, see the [archived reproduction guide](artifact/README.md).

To regenerate the demo graph using the same Python checker, run `python -B tools/build_demo.py` from the repository root. Use `python -B tools/build_demo.py --check` to compare the checked-in graph with a fresh build. The optional `python -B tools/check_demo.py` test compares browser and Python verdicts and requires Node.js.

## Cite and reuse

Cite the exact [Zenodo release, version 0.4](https://doi.org/10.5281/zenodo.24605755). GitHub can export the citation from [`CITATION.cff`](CITATION.cff). See [`LICENSES.md`](LICENSES.md) for code and data terms.
