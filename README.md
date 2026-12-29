<h1 align="center">Same Text, Different Cache: Characterizing KV Cache Interventions in LLM Agents</h1>

<p align="center">
  <b>Code for replaying single LLM calls of an agent with different KV cache contents, and measuring how its next action changes.</b>
</p>

<p align="center">
  Arya Raeesi, Isak Olav Sjøberg, Einar Nævdal<br>
  <a href="mailto:aryar@stud.ntnu.no">aryar@stud.ntnu.no</a>,
  <a href="mailto:isakos@stud.ntnu.no">isakos@stud.ntnu.no</a>,
  <a href="mailto:einar.naevdal@gmail.com">einar.naevdal@gmail.com</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.44916"><img src="https://img.shields.io/badge/arXiv-2612.44916-b31b1b.svg" alt="arXiv"></a>
  <a href="https://github.com/raeesiarya/KVInterventions/actions/workflows/tests.yml"><img src="https://github.com/raeesiarya/KVInterventions/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/raeesiarya/KVInterventions/actions/workflows/tests.yml"><img src="https://raw.githubusercontent.com/raeesiarya/KVInterventions/badges/coverage.svg" alt="Coverage"></a>
</p>

<p align="center">
  <img src="docs/problem.svg" width="700" alt="Four rows of messages with their KV cache. (a) The agent reads a file, and the cache of its last message is computed with the file in view. (b) The file is removed from the cache and the rest is kept. (c) The file is taken out of the text and the cache is recomputed. (d) The agent's messages are taken out as well. Is the next action of the agent the same?">
</p>

<p align="center">
  <em>In (b) and (c), the agent sees the same messages. Only the cache of its last message differs, which is light green if it was computed with the file in view, and purple if not. Row (d) also removes its messages.</em>
</p>

Which part of its context does the next action of an LLM agent depend on?

The context of an agent grows with every tool response. To save GPU memory, serving systems remove old tool responses from the text, or drop their entries from the KV cache. The two are not the same: the cache of the agent's own messages was computed while the old responses were visible, and may still carry information from them. `KVInterventions` records agents on real benchmarks, repeats every step with parts of the context removed, and measures how much the next action changes.

| Condition | The next action sees |
| --- | --- |
| `No-History` | instructions, newest tool response |
| `Recompute` | also the agent's own messages, as if the old responses had never been there |
| `Retain` | the same tokens, with the cache that was computed while the old responses were visible |
| `Full` | everything |

**Results:** [The paper](https://arxiv.org/abs/2612.44916) measures gpt-oss-20b, Qwen3-30B-A3B-Thinking-2507 and Tongyi-DeepResearch-30B-A3B on SWE-bench Verified and BrowseComp-Plus. Dropping the old tool responses from the cache removes up to 81.4 % of the context, and changes the next action at least 83.7 % less than `No-History` does. After the cache is evicted, recomputing it without them gives the first token up to 12.7 times sooner than recomputing it from the full context.

## Requirements

| For | Needed |
| --- | --- |
| Reports, figures and tests | [uv](https://docs.astral.sh/uv/) and git |
| A run | also Linux with an NVIDIA GPU (driver 580 or later), the CUDA 13 toolkit, Rust and a C++20 compiler |
| SWE-bench Verified | also Docker |
| BrowseComp-Plus | also the Java 21 development kit (JDK) |

## Install

```bash
git clone --recurse-submodules https://github.com/raeesiarya/KVInterventions.git
cd KVInterventions
scripts/setup.sh           # on a GPU machine with Ubuntu: installs everything, also CUDA and the servers
uv sync                    # elsewhere, for reports and figures only
```

`uv run --extra gpu kv-interventions doctor` shows what a machine is still missing. After `scripts/setup.sh`, `scripts/paper.sh` runs in the same terminal. For other commands, such as `uv`, open a new terminal or run `source scripts/environment.sh`.

## Run

```bash
uv run kv-interventions run --models gpt-oss-20b --tasks 5 --name pilot --dry-run  # only prints the commands
uv run kv-interventions run --models gpt-oss-20b --tasks 5 --name pilot
```

This starts the servers, runs the agents, measures every step, times the restore of a cache, evaluates the tasks and writes the reports. The same command continues an interrupted run. The results are in `results/pilot`, and `summary/summary.md` is the place to start.

`scripts/paper.sh` runs the models, benchmarks and tasks of the paper, and with `--background` first it goes on after you log out. A model is a file in `configs/models`, and a benchmark is a file in `src/kv_interventions/benchmarks`.

## Copy the results from the GPU machine

Everything that a run writes is in `results/`. On your own computer:

```bash
cp .env.example .env        # once, then fill in the address of the machine
scripts/pull_results.sh     # again at any time, it only copies what is new
```

## More

- [Running an experiment](docs/running.md): the steps, the results, several GPUs
- [The measurement](docs/measurement.md): the conditions, the quantities and their conventions
- [Recording trajectories](docs/recording.md), also with an agent of your own
- [Development](docs/development.md): tests, layout, external code

## Citation

```bibtex
@misc{raeesi2026textdifferentcachecharacterizing,
      title={Same Text, Different Cache: Characterizing KV Cache Interventions in LLM Agents},
      author={Arya Raeesi and Isak Olav Sjøberg and Einar Nævdal},
      year={2026},
      eprint={2612.44916},
      archivePrefix={arXiv},
      primaryClass={cs.OS},
      url={https://arxiv.org/abs/2612.44916},
}
```

## License

MIT, see [LICENSE](LICENSE). The code in `third_party/` has its own licenses.
