# Disk log

Every deletion or move made by `scripts/disk_hygiene.py`.

| date | path | size | class | action | reason | went to |
|---|---|---|---|---|---|---|
| 2026-12-24 | ~/.cache/uv | 2.2 GB | REGENERABLE | deleted | tool cache, re-fetched on demand | - |
| 2026-12-24 | ~/.cache/huggingface/hub/models--mlx-community--Qwen3-32B-4bit | 17.2 GB of 17.2 GB | DONE | deleted (df +17.2 GB) | 4-bit ruled out as an instrument; the 32B leg moved to Delta | download mlx-community/Qwen3-32B-4bit @ bcaaf7f538adf166c1080a2befdb4f6019f66639 |
| 2026-12-24 | data/transcoders/layer_7.safetensors | 1.6 GB of 1.6 GB | DONE | deleted (df +1.6 GB) | transcoder line deprioritised; no job needs it; hashes match the published files | download mwhanna/qwen3-4b-transcoders @ e95f5a4049056917dfa0ed255c323570938db57a, sha256 0c5ae762ac790899ab00890a5cbddf363f375e44597ddfccf69f71c70ca8b217 |
| 2026-12-24 | data/transcoders/layer_8.safetensors | 1.6 GB of 1.6 GB | DONE | deleted (df +1.6 GB) | transcoder line deprioritised; no job needs it; hashes match the published files | download mwhanna/qwen3-4b-transcoders @ e95f5a4049056917dfa0ed255c323570938db57a, sha256 4d87bae48af614b262ca158979defb107f15651db87c716167ecba4b42e67eaf |
| 2026-12-24 | data/transcoders/layer_23.safetensors | 1.6 GB of 1.6 GB | DONE | deleted (df +1.6 GB) | transcoder line deprioritised; no job needs it; hashes match the published files | download mwhanna/qwen3-4b-transcoders @ e95f5a4049056917dfa0ed255c323570938db57a, sha256 68ab814243fdd7d505604c316799ff5a8791544ed3d0cc5c52d5bd1df0ac01ac |
| 2026-12-24 | data/transcoders/layer_24.safetensors | 1.6 GB of 1.6 GB | DONE | deleted (df +1.6 GB) | transcoder line deprioritised; no job needs it; hashes match the published files | download mwhanna/qwen3-4b-transcoders @ e95f5a4049056917dfa0ed255c323570938db57a, sha256 90d4b363ffab7ac066a3e22639871b8dcc3da76f3b79f85e5757368b721e4647 |
| 2026-12-24 | data/transcoders/layer_26.safetensors | 1.6 GB of 1.6 GB | DONE | deleted (df +1.6 GB) | transcoder line deprioritised; no job needs it; hashes match the published files | download mwhanna/qwen3-4b-transcoders @ e95f5a4049056917dfa0ed255c323570938db57a, sha256 19383ac477b3c87b5cb7654b30b17e73108cacce4a741e5d90dad4f9657aab16 |
| 2026-12-24 | data/transcoders/layer_29.safetensors | 1.6 GB of 1.6 GB | DONE | deleted (df +1.6 GB) | transcoder line deprioritised; no job needs it; hashes match the published files | download mwhanna/qwen3-4b-transcoders @ e95f5a4049056917dfa0ed255c323570938db57a, sha256 f42f8ed1e3b113196ca99ae348eaa1ea090e03038ad5a46f72f1b1b80cd116c9 |
| 2026-12-24 | data/transcoders/layer_31.safetensors | 1.6 GB of 1.6 GB | DONE | deleted (df +1.6 GB) | transcoder line deprioritised; no job needs it; hashes match the published files | download mwhanna/qwen3-4b-transcoders @ e95f5a4049056917dfa0ed255c323570938db57a, sha256 259a2ee3de571d9324e4535ea4ec1cecd352e968f25196d65d5974e1da123485 |

2026-12-24 run, approved by Soumil: free space 15.0 GB before, 43.1 GB after (df).
