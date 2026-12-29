# MemKernel review fixes: report

Status on 2026-12-29 at 07:40. It covers the work since the full quality review of v1.4.0 (140 findings) and your request to fix all of them.

## Summary

- **75 of 140 findings are dealt with in local `main`:** 68 fixed and 7 partly fixed. The other 65 are open.
- **Severity:**
  - **Critical:** the one critical finding (`save()` lost recent turns) is fixed.
  - **High:** 5 of 9 are fixed and 4 are open: pipeline-1, abi-4, docs-design-2 and python-1.
- **Six merges** went into local `main`, from `90f3ae8` to `d73dfef`. Each is a merge commit with a Conventional Commits subject, so the next release changelog gets one line per theme.
- **Not done yet:**
  - nothing is pushed
  - no version number or `CHANGELOG.md` was changed
  - the Windows and ARM builds were not run
- **Wave 2 is stopped,** as you asked. It covered the remaining 65 findings in five lanes. Its partial work is saved as patches (see "Wave 2: stopped work").

## What is in local `main`

| Merge | Lane | Findings | What changed |
|---|---|---|---|
| `58a1c4c` fix(packaging) | packaging | 8 fixed, 1 partly | `pip install .` copies the built module or stops with build steps. Wheels carry libgomp with its licence and name the glibc they need. Only the 56 documented C functions are exported (before: 1048 symbols). The dsh plugin asks the service to prove its identity before sending the token, and ignores planted `.git` files. `test_capi` calls every C function and runs under ThreadSanitizer in CI. |
| `e80d551` fix(llm) | LLM client | 9 fixed, 1 partly | Broken streams raise an error instead of passing as complete replies. Paid replies that end in an error count in the totals and the audit. The billing guard stays closed after the first violation. The reply cache no longer stores failures and is keyed by server. Retry-After waits at most 60 s, and requests can be cancelled inside the client. Headers with line breaks are refused. The C++ `.env` reader takes only `*_API_KEY` names. The OpenCode Go client never sends another provider's key. |
| `848d274` fix(config) | config and docs | 21 fixed, 2 partly | A `.env` file gives only API keys and a few `MEMKERNEL_` names, and a provider named in it no longer replaces the model you chose. Config files reject unknown sections, options and wrong types, and dead options are removed. Printed configs hide keys and secret headers, and the reply cache is off by default. Docs commands run nothing from the folder's git config or `GIT_*` variables. `docs facts` follows renames, keeps finished sections, asks again for empty ones and lists the files it skipped. The embedding client retries, checks every reply and shares its cache safely. |
| `f83ecba` fix(session) | session (3 findings) | 3 fixed | `save()` commits the turns still in the window and the pending ones before it writes the file. They stay in the prompt and are not extracted again. If that commit fails, the file is still written, the error is raised and the turns stay queued. A batch whose extraction fails is tried again at the next commit, up to 3 times (`SessionConfig.retry_failed_writes`; `memkernel serve` turns it off and keeps its own retries). An unusable extraction reply now fails `flush()` and `save()` (`ExtractionFormatError`, a `ValueError`; C: `MK_ERR_LLM`). A failed day change still moves to the new day and keeps its turn. |
| `ecccf42` fix(store) | store | 27 fixed, 3 partly | Every write is validated, tokenized, embedded and planned before it changes anything, so a failing model or a full store leaves the store unchanged. No model call runs under the store lock. Over-long texts are refused (`WriteRejectedError`) instead of breaking the store or being cut. A refused replacement keeps the old fact, and the rest of its batch is still written. Facts of one day keep their order, and calendar day numbers work. Damaged or crafted `.npz` files are refused, and checksums are now compared. Draining a full store is up to 100 times faster (1024 KB: 5.7 s to 49 ms). Tool facts are evicted before what the user said. |
| `d73dfef` feat(python) | session (support) | none | `Session.recent_turns()` gives Python the engine's live window, which wave 2 needed. |

### How each merge was checked

- **My own test runs:** before each merge I merged `main` into the branch and ran the full test suite on three builds, one after another: plain, AddressSanitizer + UBSan, and ThreadSanitizer. I also ran `test_capi` each time.

| Merge | Python tests passed (each build) | `test_capi` |
|---|---|---|
| packaging | 224 | passed |
| LLM client | 362 | passed |
| config | 570 | passed |
| session | 576 | passed |
| store | 755 | passed |

- **Store compatibility:** the golden files written by v1.4.0 (in `tests/golden/`) still load with the same texts, sources and snapshot hash. The snapshot hash printed by `test_capi` is unchanged (`6fa46dd8…`), as quoted in `docs/v05_ring0_math.md`.
- **Skeptic reviews:** each wave 1 lane had a separate agent try to break its fixes, and a repair agent settled what it found. The packaging, LLM client and config reviews each found one merge blocker, and all three were fixed before merging:
  - **packaging:** the new tests failed when `memkernel` was already installed
  - **LLM client:** two `test_docs.py` tests failed
  - **config:** a provider in `.env` replaced a chosen local model
- **Store review:** it found a crash when two threads write at once, also fixed before merging.
- **Session fix:** I wrote it myself, without a skeptic review. 5 of its 6 new tests fail on v1.4.0.
- **Spot checks:**
  - The proxy test from the config review, run in an empty folder: on v1.4.0, a proxy named in `.env` receives your API key and question. On `main` the request goes to the real server.
  - `nm -D` shows exactly the 56 documented exports.
- **Not checked:**
  - Windows (MSVC, WinHTTP, `pip install .` with DLLs), macOS and aarch64 builds
  - real model calls (all tests use a mock model or a local mock server)
  - I did not read every line of the large rewrites myself, such as `mk_llm.cpp` (1400 lines) and `mk_store.cpp`; the skeptic reviews covered them

## Partly fixed (7)

| Finding | Done | Still open |
|---|---|---|
| pipeline-12 | Retry-After is capped and the client can cancel a request. | The session and the bindings don't use cancelling yet, so Ctrl+C and `close()` still wait for a running request. Patch `llm-client-pipeline-12-bindings.patch`. |
| abi-5 | No model call runs under the store lock during normal writes. | Sleep still embeds while it holds the lock. Patch `store-safety-abi-5-sleep.patch`; wave 2 ops applied it as commit `5145cf4`, not merged. |
| security-4 | Assistant claims no longer reach the style prompt. | `memkernel serve` still returns the model-written style note as a user fact. Patch `store-safety-security-4-serve.patch`; wave 2 apps applied it as `83335a7`, not merged. |
| python-7 | Capacity changes take effect. | `from_config` still writes `llm.model` into the caller's config. Patch `config-docs-python-7-session.patch`; wave 2 applied it as `7fbaacc`, not merged. |
| security-8 | The plugin asks for the identity proof. | `memkernel serve` doesn't answer `/v1/identity` yet, so the attack still works. Patches `packaging-security-8-serve.patch` and `packaging-security-8-plugin-test.patch`; in `83335a7`, not merged. |
| gap-store-core-19 | An oversized first hit is cut to the token budget. | The docs must say that the zero-inject gate needs the reranker. |
| gap-service-docs-16 | `docs facts` lists the files it skipped. | `memkernel chat --docs` says nothing about skipped files at start. |

## Open (65)

The four open highs:

- **pipeline-1:** sleep consolidation treats any unknown op name as an unguarded replacement.
- **abi-4:** calling a Python session after `close()` segfaults, and `close()` during `recall()` is a use-after-free.
- **docs-design-2:** Python chat forgets each fact for several turns, because evicted turns are in neither the prompt nor the store. The fix is to build prompts from the native window: contract 2 and the `recent_turns()` binding from `d73dfef`.
- **python-1:** Python users are never told that background extraction failed.

The rest by lane (the full list is in the appendix):

| Lane | Open | Main topics |
|---|---|---|
| ops (`mk_ops.cpp`) | 12 + abi-5 | MERGE with two targets deletes user facts unchecked; tool output cut at 4000 characters; trust labels decided by the model alone (contract 5); half-applied batches on exceptions; the extraction prompt has examples that match the LoCoMo test set; no tests for the sleep MERGE path |
| session-native (C++ session, C API, bindings) | 16 + pipeline-12 | use after `close()`; `close()` pays for queued turns; an old error blocks `end_session()` and `load()`; a failed `load()` destroys the old state; idle auto-sleep never fires; config structs cannot grow (needs new functions, contract 8); unclear error codes; binding races and leaks |
| session-python | 10 + python-7 | the window and day are kept twice; errors are not shown; `load()` keeps the old conversation; `chat_stream()` drops a stopped turn; small result bugs; the LRU-RAG baseline cuts turns to 120 tokens without saying so |
| apps (serve, web UI, CLI) | 17 + 3 handed over | the web UI accepts requests from any website (security-1); `memkernel ui` never saves; UI settings don't reach the engine; serve saves only when its queue is empty and passes no date; the CLI ignores unknown flags and ends on one LLM error |
| docs | 8 | score claims that rest on one run or leave out ingestion tokens; results that can't be reproduced from the repository; the industry comparison contradicts its own metric; the README build steps miss nanobind |

Six docs and benchmark findings (docs-design-3, -4, -5, -6, -8, -16) can only be closed partly without paid reruns. The plan was to fix the code and the wording, state what each published number rests on, and invent no numbers.

## Wave 2: stopped work

Wave 2 ran five lanes from 07:19. Its workflow ended at about 07:33, when the session moved to a background fork, and I did not resume it because you asked for this report. At that point:

| Lane | Commits | Uncommitted |
|---|---|---|
| ops | `5145cf4` embed sleep texts before taking the store lock (abi-5, sleep half) | 174 diff lines |
| session-native | none | 107 diff lines |
| session-python | `7fbaacc` leave the caller's config unchanged in from_config (python-7) | 48 diff lines |
| apps | `83335a7` prove identity and drop style note in serve (security-8, security-4) | 181 diff lines |
| docs | none | none |

None of this is tested by me or merged. The worktrees are on branches `fix/ops`, `fix/session-native`, `fix/session-python`, `fix/apps` and `fix/docs`, under `/tmp/claude-1000/s/065562703111/scratchpad/wt/`. That folder is temporary and may be cleared, so I saved everything to `/home/shpeckman/.local/share/memkernel-fix/`:

- `lanes/wave2-<lane>-commits/`: the committed work as `git format-patch` files
- `lanes/wave2-<lane>-uncommitted.patch`: the uncommitted edits
- `lanes/*.json`: the findings of each lane, with scenario, evidence and the reviewer's check
- `lanes/*.patch`: the patches handed between lanes
- `CONTRACTS.md`: the 16 rules all lanes followed
- `golden/`, `build.sh`, `check.sh`, `status.sh`, `ledger.json`

The scripts still use the old `/tmp` paths and the venv there. They need new paths before reuse.

## Before you use or release this

1. **Rebuild the main checkout.** `build/linux` and `memkernel/_native*.so` in `/home/shpeckman/.lib/cpp/MemKernel` were last built before these merges. Until you rebuild, the new Python code runs against the old C++ module.
2. **Run CI for the platforms I couldn't test.** Push a `ci/**` branch (`build.yml` runs on it) and let Windows x64, Linux x86_64 and Linux aarch64 run. Several changes touch MSVC and WinHTTP code that was never compiled with MSVC here: `test_capi.c`, the `mk_llm.cpp` WinHTTP branch and `setup.py`'s DLL copying.
3. **Behaviour changes to mention in the release notes:**
   - `save()` can now raise. It still writes the file, then reports the failed commit.
   - `flush()` raises on an unusable extraction reply.
   - Over-long texts are refused instead of being cut.
   - `.env` no longer sets proxies or other variables.
   - Reply caches are off by default, and existing cache files miss once.
   - The Linux wheel names now carry a `manylinux_2_XX` tag, so copy them exactly into the README install links (see `docs/releasing.md`).
   - After the upgrade, run `memkernel docs check` once. Until then, answers don't mark names that are gone from the code.
4. **Until the open session findings are fixed:**
   - don't use a Python session after `close()` (abi-4)
   - expect background extraction errors to be silent in Python (python-1); `session.write_error_count` shows them

## What went wrong

- **Pace:** it took about 5.5 hours, and the remaining 65 findings were never finished.
- **Order:** I put the critical `save()` bug late in the plan when it should have gone first. It was fixed at about 07:10.
- **Repeated work:** I re-ran checks and polled agents more often than needed.
- **Crashes:** 8 agent runs crashed in the first hours. All of them came from the context proxy (billion-context): after a failed compression it sent a message ending in whitespace, and the API refused it. Setting `compress.visibilityMarkers: false` in `/home/shpeckman/.config/billion-context/billion-context.json` stopped it, and there were no crashes after 03:34.
- **Wrong claim:** I said the C++ `.env` reader still mishandled `export` lines and comments. A merged test shows it handles them, and the ledger is corrected.
- **Co-author lines:** the merge commits carry "Claude Opus 5.6" while the session later ran on Opus 5.5. I did not rewrite `main` for it.

## Appendix: every finding

The status of each finding, as recorded in `runs/ledger.json` (git-ignored), which also has the tests and notes. The commit column lists the branch commit that fixed it. The merge into `main` is the one named for its lane above.

### packaging (9)

| Finding | Severity | Status | Commit | Title |
|---|---|---|---|---|
| abi-14 | medium | fixed | 58a1c4c | libmemkernel.so exports 1048 symbols instead of 56, and a host's own sha256_* functions replace the library's |
| tests-7 | medium | fixed | 58a1c4c | `pip install .` succeeds but installs a package that cannot be imported, and the sdist has no C++ sources |
| abi-21 | low | fixed | 58a1c4c | The C API test never calls 13 functions, including the load and end-of-session calls that have bugs, and its mock server has the two known races |
| security-5 | low | fixed | 58a1c4c | A planted .git file lets a downloaded folder use another project's memory |
| security-8 | low | partly | 58a1c4c | The dsh plugin sends the token and the user's prompt to whatever process holds port 8849 |
| tests-10 | low | fixed | 58a1c4c | The "self-contained" Linux wheel depends on the system's libgomp, and the package check accepts that silently |
| tests-11 | low | fixed | 58a1c4c | Two tests depend on their surroundings: fixed file names in /tmp and the current folder |
| tests-12 | low | fixed | 58a1c4c | Linux wheels carry the tag linux_x86_64, so pip also installs them on systems that are too old |
| tests-8 | low | fixed | 58a1c4c | The plugin and the service are tested only apart from each other, so a changed reply field is not noticed |

### llm-client (10)

| Finding | Severity | Status | Commit | Title |
|---|---|---|---|---|
| abi-16 | medium | fixed | e80d551 | Exceptions from the streaming callback are swallowed on real HTTP streams |
| pipeline-12 | medium | partly | e80d551 | HTTP calls cannot be cancelled, and Retry-After is obeyed without limit |
| pipeline-13 | medium | fixed | e80d551 | Broken streams are reported as complete replies, and streaming has no retry or cancel |
| pipeline-14 | medium | fixed | e80d551 | The response cache makes failures permanent, breaks under threads and mixes servers |
| pipeline-16 | medium | fixed | e80d551 | Paid calls that end in an error are missing from cost totals and the audit, and the billing breaker never stays open |
| tests-6 | medium | fixed | e80d551 | HTTP retry, the token budget of a read and the auto-sleep threshold are not covered |
| pipeline-21 | low | fixed | e80d551 | Null usage fields and cut error texts turn into the wrong exception |
| pipeline-23 | low | fixed | e80d551 | Header values are sent without checking for line breaks |
| python-23 | low | fixed | e80d551 | The OpenCode Go client ignores llm.api_key_env |
| security-9 | low | fixed | e80d551 | Tool output can forge a <docs> block, which the system prompt calls the user's own documentation |

### config-docs (23)

| Finding | Severity | Status | Commit | Title |
|---|---|---|---|---|
| security-2 | high | fixed | 848d274 | A .env file in the current folder redirects the user's real API key and conversation to another server |
| docs-design-11 | medium | fixed | 848d274 | The default provider pairs OpenAI's address with a DeepSeek model, and a mistyped provider silently means OpenAI |
| gap-service-docs-10 | medium | fixed | 848d274 | The openai_api backend ranks by shared letter pairs instead of the embeddings, and counts characters as tokens |
| gap-service-docs-11 | medium | fixed | 848d274 | The embeddings API client has no retry: a single 429 makes chat() fail |
| gap-service-docs-3 | medium | fixed | 848d274 | Two projects whose top folder has the same name share one facts file and overwrite each other |
| gap-service-docs-6 | medium | fixed | 848d274 | `docs check` can never pass for a doc whose introduction is only a title, and `docs facts` pays for it again on every run |
| gap-service-docs-8 | medium | fixed | 848d274 | Renaming or moving a doc hides every outdated name in it |
| python-21 | medium | fixed | 848d274 | An embeddings reply with too few vectors ends in a bare KeyError with a hash |
| python-6 | medium | fixed | 848d274 | Config loading ignores mistyped sections and never checks types, so "false" turns options on |
| python-7 | medium | partly | 848d274 | Changing capacity_kb or llm.model on an existing config has no effect |
| security-7 | medium | fixed | 848d274 | Checking or using a docs folder runs commands from that folder's git config |
| docs-design-14 | low | fixed | 848d274 | Dead options are set in every preset, validated and documented as critical |
| gap-service-docs-12 | low | fixed | 848d274 | A git call that takes over 30 s is read as 'nothing found', so `docs check` passes on repositories with a long history |
| gap-service-docs-13 | low | fixed | 848d274 | The docs index gives up at half its limit, and then every chat call fails |
| gap-service-docs-14 | low | fixed | 848d274 | `docs check` calls code removed when it moves into a file named history*, news*, license* or releases*, or when its file exceeds 2 MB |
| gap-service-docs-15 | low | fixed | 848d274 | The Python embedding cache is not safe with threads and is not written when a session closes |
| gap-service-docs-16 | low | partly | 848d274 | The command line does not say which docs it left out, and a file that was unreadable once stays out |
| gap-service-docs-7 | low | fixed | 848d274 | The coverage figure is too high when several sections share a missing name, so the 90% check passes with no fact covering anything |
| gap-service-docs-9 | low | fixed | 848d274 | One failing section throws away all paid facts of its doc, on every run |
| python-20 | low | fixed | 848d274 | Embedder and reranker can load the model several times when first used from several threads |
| python-22 | low | fixed | 848d274 | .env reader fails on common files: `export KEY=...`, inline comments, a .env folder, non-UTF-8 text |
| python-24 | low | fixed | 848d274 | MemKernelConfig.to_file() writes the API key in plain text into a file others can read |
| security-10 | low | fixed | 848d274 | Without a config file, chat and ui keep replies and extracted facts as readable files in the current folder |

### store-safety (30)

| Finding | Severity | Status | Commit | Title |
|---|---|---|---|---|
| abi-1 | high | fixed | 5836626 | Supersede and write are not atomic: an error return can delete the old fact, or store the new one anyway |
| gap-store-core-2 | high | fixed | 5836626 | One text of more than 4080 tokens makes every later write fail, and the saved file can no longer be loaded |
| abi-11 | medium | fixed | ab75c43 | page_tokens and dim are not validated: page_tokens=0 crashes the host with SIGFPE |
| abi-12 | medium | fixed | ab75c43 | A Python embedder that returns a short query vector causes an out-of-bounds read |
| abi-5 | medium | partly | none for thi | pause() during a background write blocks every store query until resume(), because entity names are embedded under the exclusive lock |
| abi-9 | medium | fixed | 5365f16 | mk_store_from_file(..., NULL overrides) cannot open files with a non-default dim or page_tokens |
| gap-store-core-1 | medium | fixed | 3c83ad8 keep | All facts of one day get the same timestamp, so sleep can archive the newer user fact and keep the outdated one |
| gap-store-core-11 | medium | fixed | cb2e805 | A crafted .npz with an uncompressed entry makes load() read far past the file buffer |
| gap-store-core-12 | medium | fixed | fbfe19b | A crafted store with overlapping entity names passes load() and then overflows the heap on the next delete |
| gap-store-core-13 | medium | fixed | 5836626 | Writing an item of kind STYLE_FOCUS through the normal write call blocks the store at the next style update |
| gap-store-core-16 | medium | fixed | 1e6f70d, aca | Day numbers above 4095 are silently clamped, which removes dates, order and ageing |
| gap-store-core-3 | medium | fixed | dd2eaa8 | A saved store does not record its tokenizer, embedding model, dim or format version, so opening it after a model change garbles or misranks every fact without an error |
| gap-store-core-4 | medium | fixed | 5836626 | Eviction recomputes everything for each victim under the exclusive lock: a sleep drain blocks all readers for seconds in the shipped 1024 KB preset |
| gap-store-core-5 | medium | fixed | e247503 | pressure() ignores the entity table and name arena, so facts are evicted while the store reports 58 % use and auto-sleep never starts |
| gap-store-core-6 | medium | fixed | 5836626 | The first write after every load embeds all stored entity names one by one under the exclusive lock |
| gap-store-core-7 | medium | fixed | 1e6f70d | A prefetched recall can return a superseded fact as valid, because retiring a fact does not count as a change |
| gap-store-core-8 | medium | fixed | 7428d12 | Replacing a fact with a BUFFER-tier fact in a nearly full store deletes the old fact, stores nothing and reports success |
| gap-store-core-9 | medium | fixed | cb2e805 | One flipped bit in an array header makes load() run forever |
| security-4 | medium | partly | none for thi | Assistant facts enter the system prompt without a source tag, and sleep turns them into U facts |
| security-6 | medium | fixed | ffeb71a | Tool facts evict what the user said about events before any tool fact is evicted |
| tests-3 | medium | fixed | ffeb71a | Eviction can stop working, remove protected items or prefer user facts, and all tests pass |
| tests-4 | medium | fixed | fbfe19b | The checks that reject a damaged store file are not tested |
| gap-store-core-10 | low | fixed | cb2e805 | Stored checksums are never checked: most single-bit damage loads without an error |
| gap-store-core-14 | low | fixed | 5836626 | Very long texts are cut to a quarter of the store without notice, and reads show the full text until a reload |
| gap-store-core-15 | low | fixed | 6cc32a6 test | In a full store tool output loses its event label, and the chunks are linked to another entity instead |
| gap-store-core-17 | low | fixed | 5836626 | History is skipped when the old text is a substring of the new one, and duplicate target ids delete it |
| gap-store-core-18 | low | fixed | 5836626 | write_items() can evict texts of its own batch and return ids that now belong to another text |
| gap-store-core-19 | low | partly | 887d33d | The 'strict' token budget does not limit the first hit, and there is no zero-inject gate without a reranker |
| gap-store-core-20 | low | fixed | f8850ea | Ctrl-C inside MemKernelStore.transaction() leaves the store locked |
| python-19 | low | fixed | f8850ea | Mistyped owner or tier becomes OTHER/EVENT, and a string passed as a list is split into letters |

### session-api (30)

| Finding | Severity | Status | Commit | Title |
|---|---|---|---|---|
| docs-design-1 | critical | fixed | f83ecba | save() silently loses recent turns: a chat of up to 9 turns in the default config saves nothing |
| abi-4 | high | open |  | Calling a Python session after close() segfaults, and close() during recall() is a use-after-free |
| docs-design-2 | high | open |  | Python chat forgets each fact for several turns: evicted turns are in neither the prompt nor the store |
| pipeline-2 | high | fixed | f83ecba | A failed day change silently drops the turn that triggered it, and every later turn of that day |
| pipeline-3 | high | fixed | f83ecba | A batch whose LLM call fails is discarded and never retried; the next flush() reports success |
| python-1 | high | open |  | Python users are never told that background extraction fails: chat, CLI, web UI and inspect_state() hide it |
| abi-10 | medium | open |  | An out-of-range source value is stored as User, the highest trust tier |
| abi-13 | medium | open |  | The host callback contract omits parallel calls from several threads and the 1024-dimension entity requests |
| abi-15 | medium | open |  | The config structs cannot grow without breaking compiled hosts, and the C API already lacks options and has dead ones |
| abi-6 | medium | open |  | A failed load destroys the state it was meant to replace |
| abi-8 | medium | open |  | Python aborts at exit when a session with queued turns was not closed |
| docs-design-13 | medium | open |  | Every config option is spelled out in up to seven places, and the C API has already fallen behind |
| docs-design-8 | medium | open |  | The LRU-RAG baseline cuts every turn to 120 tokens, and this is not disclosed |
| pipeline-11 | medium | open |  | close() shuts the inference gate before the write queue runs, so queued turns are paid for and then thrown away |
| pipeline-18 | medium | open |  | An old background error stops end_session() and load() before they do anything |
| pipeline-19 | medium | open |  | auto_sleep_idle_seconds never fires while the session is idle |
| python-10 | medium | open |  | Stopping chat_stream() early drops the whole turn, while the LLM call runs on |
| python-8 | medium | open |  | When flush, end_day, sleep_now, end_session or advance_day fails, the recent conversation disappears from the prompt |
| python-9 | medium | open |  | session.load() keeps the previous conversation in the next prompt |
| abi-17 | low | open |  | Error codes do not let a host tell I/O and model failures from internal bugs |
| abi-18 | low | open |  | Several C functions return OK while ignoring what the caller asked for |
| abi-19 | low | open |  | Some binding methods read shared data without the lock |
| abi-20 | low | open |  | A failing Store constructor leaks the Python tokenizer and embedder |
| pipeline-17 | low | open |  | wait_prefetch() can block forever when recall() cancels a pending prefetch |
| pipeline-24 | low | open |  | The chat and prompt-building path exists twice, and the C++ copy is not used by the product |
| python-15 | low | open |  | The day number in Python drifts from the engine after auto-sleep |
| python-16 | low | open |  | ChatTurnResult.auto_sleep_report repeats the old report on every later turn |
| python-17 | low | open |  | chat(on_delta=..., tools=...) never calls on_delta |
| python-18 | low | open |  | A missing persona_prompt_file silently gives the default persona |
| python-25 | low | open |  | save() on a NoMem session returns normally but writes no file |

### ops (13)

| Finding | Severity | Status | Commit | Title |
|---|---|---|---|---|
| pipeline-1 | high | open |  | Sleep consolidation treats any unknown op name as an unguarded replacement |
| docs-design-3 | medium | open |  | The shipped extraction prompt contains examples that match the LoCoMo test set the headline scores are measured on |
| pipeline-15 | medium | open |  | With the response cache on, the second confirmation before a sleep replacement is only a copy of the first |
| pipeline-5 | medium | open |  | One failing sleep call repeats consolidation on every turn, skips eviction and makes chat(day=...) fail |
| pipeline-6 | medium | open |  | Micro-batch MERGE with two or more targets permanently deletes user facts without any check |
| pipeline-9 | medium | open |  | Tool output is cut to its first 4000 characters, so the failure at the end of a log is lost |
| security-3 | medium | open |  | The extraction LLM alone decides that a fact is the user's, so assistant text that repeats a web page can replace a user rule |
| tests-1 | medium | open |  | No test executes the residual audit or the code that applies a sleep MERGE, so faults that lose or invent facts go unnoticed |
| tests-2 | medium | open |  | Five faults in trust labels and fact checking pass all tests |
| docs-design-18 | low | open |  | The core algorithms sit in very long functions, and operation parsing is copied inside one of them |
| pipeline-22 | low | open |  | Sleep DROP and MERGE can delete a new fact that reused the item id during the LLM call |
| pipeline-7 | low | open |  | Extraction may replace facts the model was never shown |
| pipeline-8 | low | open |  | An exception while applying ops leaves half a batch in the store, and a retry duplicates it |

### apps (17)

| Finding | Severity | Status | Commit | Title |
|---|---|---|---|---|
| docs-design-10 | medium | open |  | `memkernel ui` never saves its memory, although it is the main documented way to chat |
| docs-design-9 | medium | open |  | WebUI settings change only the Python copy; the engine keeps the old model and auto-sleep rules |
| gap-service-docs-1 | medium | open |  | The service saves only after the whole queue is empty, so a crash or a slow stop loses turns it already reported as committed |
| gap-service-docs-2 | medium | open |  | The service passes no date: relative dates cannot be resolved, and `day` counts consolidations instead of days |
| gap-service-docs-4 | medium | open |  | After an outage, the first invalid LLM reply drops the batch; the promised three tries do not happen |
| python-11 | medium | open |  | Any change of a web UI option erases the configured caller_system |
| python-12 | medium | open |  | `memkernel ui --capacity-kb N` throws away all other store settings |
| python-2 | medium | open |  | Closing the embedder under a live session is a use-after-free; Ctrl-C in `memkernel ui` with the voice configs segfaults |
| python-3 | medium | open |  | `memkernel chat` silently ignores unknown flags, and --capacity-kb and --provider when --config is given |
| python-4 | medium | open |  | One LLM error ends the chat REPL with a traceback and loses the conversation |
| security-1 | medium | open |  | Web UI accepts requests from any website: no Host, Origin, token or Content-Type check |
| tests-5 | medium | open |  | Several safety rules of `memkernel serve` can be removed without a failing test |
| gap-service-docs-5 | low | open |  | One turn that always breaks extraction takes up to three good turns with it |
| python-13 | low | open |  | If the NoMem comparison call fails, the web UI reports an error although the turn was stored, and a retry stores it twice |
| python-14 | low | open |  | The capacity selector in the web UI wipes the memory without a warning, and a rejected request is applied in part |
| python-5 | low | open |  | REPL sends /save, /brief and mistyped commands to the LLM as chat, and /save ~/x writes into a folder named ~ |
| security-11 | low | open |  | A local connection without a token can keep the service from stopping and cost the queued turns |

### docs (8)

| Finding | Severity | Status | Commit | Title |
|---|---|---|---|---|
| docs-design-4 | medium | open |  | Published results cannot be checked or reproduced from the repository, and the judge is not disclosed |
| docs-design-5 | medium | open |  | '98.6% fewer input tokens, same score' leaves out the ingestion tokens and rests on one 100-question sample |
| docs-design-6 | medium | open |  | The SWE-Bench-CL section draws conclusions that 19 single runs do not support |
| docs-design-7 | medium | open |  | The industry comparison contradicts its own fairness metric: by retention of full-context accuracy, Mem0 is ahead |
| docs-design-16 | low | open |  | The published 'Backlog p50' latency was measured while nothing was written |
| docs-design-17 | low | open |  | '1.2-1.6K tokens per turn, however long the history gets' excludes the recent-turn window |
| docs-design-19 | low | open |  | Several stated facts are out of date |
| tests-9 | low | open |  | The Linux build steps in README 1B stop at cmake in a fresh environment because nanobind is never installed |
