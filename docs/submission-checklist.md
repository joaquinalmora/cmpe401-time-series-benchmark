# Time-series project: deliverable checklist

Instructor-defined project 2 (with YOLO, 30% of the course combined), due December 13, 2026. The brief asks to reproduce both Keras examples, make at least three meaningful changes to one, organize a benchmark-style summary and answer two questions, in a clear GitHub repository. Open actions, owners and deadlines are in the [course handoff](../../HANDOFF.md).

| Brief task | Evidence | State |
| --- | --- | --- |
| 1. Reproduce both baselines | [What was trained](../reports/benchmark-reflection-2026-10-15.md#what-was-trained): Jena LSTM and FordA Transformer, with the Transformer's [one-class failure diagnosed](../README.md#why-did-the-transformer-predict-one-class-721-times) | Done |
| 2. At least three modifications to one baseline | [Three LSTM changes](../reports/benchmark-reflection-2026-10-15.md#three-changes-and-what-they-teach): input length, hidden size and learning rate, one at a time; [second round](../reports/weather-round2-20261130/summary.md): longer training, clock inputs, change target and a second layer, three seeds each, tested once on 2026 (2.058 °C against 2.307 for C1) | Done |
| 3. Benchmark-style summary | [Benchmark and reflection](../reports/benchmark-reflection-2026-10-15.md) and the [README results table](../README.md#results) | Done |
| 4. Which model was easier to understand, and why? | [Answer](../reports/benchmark-reflection-2026-10-15.md#which-example-is-easier-to-understand-and-why) | Drafted; owner to put in own words |
| 4. What improvement did you try, and what did you learn? | [Answer](../reports/benchmark-reflection-2026-10-15.md#what-improvement-did-you-try-and-what-did-you-learn) | Drafted; owner to put in own words |
| Reproducible GitHub repository | [README](../README.md), locked dependencies, pinned notebooks, data restoration, [protocol installer](protocol-install.md) and process tests | Done; models and data stay out of Git and are reproducible from the instructions |

Beyond the brief: held-out FordA (86.1%) and FordB (82.1%) results, each scored once; the supplied Transformer fixed to 84.9% and a patch Transformer at 90.8% on development data ([FordA round 2](../reports/forda-round2-20261130/summary.md)); a 2025 weather transfer test; and the `sealedbench` tool. See the [README](../README.md).

## Remaining, all for the owner

- [ ] Read the reflection and rewrite its two answers in your own words.
- [ ] Decide grader access to the repository (currently private).
- [ ] Submit through Canvas by December 13 and check the links.

The project is closed to further experiments (owner decision, November 24). The owner reopened the weather LSTM for one more round on November 30, which is complete.
