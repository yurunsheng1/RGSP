# Preserving Constraint Fidelity in Recursive Self-Play

Code for **Retention-Guided Self-Play (RGSP)**.

[Paper](https://arxiv.org/abs/2612.14114) · [Project Page](https://yurunsheng1.github.io/RGSP/)

## Overview

Recursive self-play can improve task accuracy while causing a Solver to violate constraints it previously satisfied. We call this **constraint forgetting** and study **Constraint Fidelity** through protocol compliance, entity grounding, and output representation.

RGSP uses Questioner-generated references to construct evolving retention constraints. As the Solver improves, the reference bank is refreshed. Reference-response NLL defines the preservation objective, and gradient projection adaptively corrects updates that conflict with it.

## Implementation

- **Self-play:** Questioner task generation and Solver learning from verified rewards.
- **Dynamic retention:** generation, validation, and refresh of reference responses.
- **Constrained updates:** retention NLL and gradient projection, with fixed-bank and additive-NLL controls.

## Qwen API-Bank training

Use a Python 3.11 environment with the [training dependencies](requirements.txt). Set the data paths as described in [Setup](docs/RELEASE_STATUS.md).

```bash
bash scripts/launch_qwen_api_bank_projection.sh --dry-run /path/to/Qwen3-4B-Instruct-2507 /path/to/new-run
```

Remove `--dry-run` to start five rounds on eight idle GPUs.

## Acknowledgments

Built on Skill Self-Play and verl. See [LICENSE](LICENSE) and [source provenance](docs/PROVENANCE.md).
