# Third-party sources

This handoff preserves source and license notices rather than declaring one license for the entire project. No new blanket license is assigned to the project's own integration code.

| Component | Origin / preserved notice |
| --- | --- |
| AutoSaddler V2 source subset | `external/AutoSaddler/LICENSE` (MIT); source subset description in its README. This copy includes project integration changes. |
| Debug-XAI / MIFA backend and LXT subset | `external/debug_xai/source_manifest.json` records per-file origin and modifications; `external/debug_xai/LICENSES/NOTICE.md` and `LXT-Clear-BSD.txt` preserve the available notices. The LXT license does not license unrelated integration code. |
| Weight-space programming prompt | `external/mit_weight_space_prompt/NOTICE`, `LICENSE`, and unchanged original prompt. Source: RikiyaT/lm_understand-logs commit `4d09ba6d6a7e891dd8063974dfe81b3d78e3494f`; prompt under CC BY 4.0, adapted prompt in `src/lrp_editing/templates/mit_exp8_ifeval.txt`. |
| IFEval manual 21 inputs | Google Research IFEval, Apache-2.0; license in `data/ifeval_manual21/LICENSE`, provenance alongside data. |
| Downloaded IFEval checker and full inputs | Prepared at fixed Google Research revision; their Apache-2.0 notice is downloaded with them. Not vendored as generated assets. |
| Qwen3 models, Python packages, Copilot | Downloaded/installed separately and governed by their own distribution terms. No model weights or authentication material is included. |

The original Debug-XAI/MIFA snapshot has no reliable global Git commit; per-file hashes identify it. See `docs/provenance/source_snapshot.json` for the canonical frozen implementation used in this handoff. Do not treat unrelated repository commits as provenance for these files.

Unused experimental source trees (for example the separate neurotrace prototype), third-party environments, caches, and bulk generated logs are not runtime dependencies of this implementation and are not bundled. Existing references in optional diagnostic interfaces do not imply those tools are installed.
