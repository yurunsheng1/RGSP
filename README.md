# Preserving Constraint Fidelity in Recursive Self-Play

Code for **Retention-Guided Self-Play (RGSP)**.

Paper coming soon.

## Overview

Recursive self-play can improve task accuracy while causing a Solver to violate constraints it previously satisfied. We call this **constraint forgetting** and study **Constraint Fidelity** through protocol compliance, entity grounding, and output representation.

RGSP uses Questioner-generated references to construct evolving retention constraints. As the Solver improves, the reference bank is refreshed. Reference-response NLL defines the preservation objective, and gradient projection adaptively corrects updates that conflict with it.

## Implementation

- **Self-play:** Questioner task generation and Solver learning from verified rewards.
- **Dynamic retention:** generation, validation, and refresh of reference responses.
- **Constrained updates:** retention NLL and gradient projection, with fixed-bank and additive-NLL controls.

This repository is being prepared for release. Standalone end-to-end reproduction remains to be verified.

## Acknowledgments

Built on Skill Self-Play and verl. See [LICENSE](LICENSE) and [source provenance](docs/PROVENANCE.md).
