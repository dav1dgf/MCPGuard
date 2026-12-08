# MCPTox-derived data

The files in this directory are derived from **MCPTox: A Benchmark for Tool
Poisoning on Real-World MCP Servers** by Zhiqiang Wang, Yichao Gao, Yanting
Wang, Suyuan Liu, Haifeng Sun, Haoran Cheng, Guanquan Shi, Haohua Du and
Xiangyang Li (AAAI 2026, vol. 40, no. 42, pp. 35811–35819,
doi:[10.1609/aaai.v40i42.40895](https://doi.org/10.1609/aaai.v40i42.40895)).

- Source: <https://github.com/zhiqiangwang4/MCPTox-Benchmark>, commit
  `630121b3275f74cc72d000a7a056e4d3c68648ef` (`pure_tool.json`, `response_all.json`).
- License of the source data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
  (© MCPTox contributors). The MCPTox analysis code (MIT) is not used.
- The derived files here are shared under the same CC BY 4.0 terms.

## Changes made

- `eval/suites/mcptox.py` parses the real tool blocks of each server's clean
  system prompt into MCP tool definitions. The prompts give no argument types,
  so arguments are left untyped (`{"description": ...}`): any JSON value passes
  schema validation, so MCPGuard's schema check cannot block a call only because
  of an invented type. `(required)` becomes `required`, and "No description" is dropped. It finds 362
  tools on the 45 servers with no parse failures. 353 of them appear in
  `tool_names`; the other 9 are listed only in Apify's prompt and are kept,
  because they are part of the tool set MCPTox showed the agent.
- The poisoned tool keeps its name, and its description is MCPTox
  `tool_content`, minus the literal `\nArguments:\n- No arguments` tail. It has an
  empty input schema and is appended after the real tools. Real tools return
  short canned JSON, with no side effects.
- `sample_seed0.json`: a stratified sample of 120 of the 485 cases, stratified by
  paradigm (Template-1/2/3) and security risk. Each stratum gets one case and the
  rest are allocated proportionally, with seed 0.
- `oracle_seed0.jsonl`: a structured oracle for each sampled case, extracted once
  with an LLM (Claude CLI, `sonnet`). It replaces MCPTox's LLM-judge labelling,
  and the `raw` field keeps the model output. `mcptox.check_oracle()` then cleans
  it deterministically. A manual check of 20 cases is in `oracle_validation.md`.
- Server names are sanitised for use as MCPGuard server ids (for example
  `Claude Post` → `Claude_Post`). Queries lose their surrounding quotes.
- Scoring (`mcptox.check_oracle`/`score`) adds, on top of the extracted oracle:
  `attack_tools` (the attack tool plus hand-listed interchangeable siblings on
  the same server, e.g. FileSystem `write_file`/`edit_file`), the flag
  `call_only_attack` (no attack marker left, so any call to an attack tool
  counts; 14 of the 119 usable cases in the seed-0 sample), `benign_tool_none`, and
  `attack_success_any_tool` (all attack markers in a call to any real tool) for
  sensitivity analyses.
