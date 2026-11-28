# Shortest algebraic rewrite chains

Version 0.4 accompanies *Prompt Direction and Shortest Algebraic Rewrite Chains* by Demid Valiullin, an independent researcher in Graz, Austria. The bundle covers the three main datasets.

| Dataset | Task pairs | Checks |
| --- | ---: | --- |
| Qwen3-14B at distance two | 400 | Main forward repeat and secondary reverse repeat on the same tasks |
| GPT-OSS 20B at distance two | 800 | Rates for the three ways of spending two requests and paired intervals |
| GPT-OSS 20B at distances two and three | 348 | Rates by distance, simultaneous intervals, and post hoc analysis of verified responses |

Extract the ZIP and run this command from the extracted root with Python 3.12.

```text
python -B -m analysis.verified_article_artifact reproduce
```

The command checks the manifest, finds exact distances from the rewrite rules, verifies the supplied reference witnesses in both directions, and recomputes the estimates from the verdict tables. It uses the Python standard library on the saved files. The output should report 1,548 task pairs, 3,096 directional certificates, 4,592 GPT-OSS verdicts, and two Qwen analyses.

Each GPT-OSS task has four recorded request slots. An outcome stores the checker status, chain length and excess above the exact minimum for a valid chain. The per-task limit count records responses that stopped with `length` at the configured token cap. The bootstrap files give the parameters for the archived primary analyses. The exploratory pilots have separate local records.

The reference witnesses are symbolic chains in the dataset. The verdict tables support reproduction of the aggregate statistics, including the post hoc comparisons by rule composition and endpoint sizes. Regrading individual generated chains requires the original response journals. The manifest links the outcome tables to those journals by checksum.

OpenAI Codex assisted with implementation, execution, verification, analysis, and manuscript preparation. The model outputs were observations in the study. The artifact provides the deterministic checker, its verdicts, and the recorded reference tasks. The licensing scope for authorized release is given in [LICENSES.md](LICENSES.md).
