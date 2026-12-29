# Game performance on the page

How fast games run on translated Wine in the browser, how to measure it and
where the time goes. Far Cry's demo is the benchmark: 2004's Direct3D 9
(shader model 2 and fixed function), about 1,000 draws a frame in its first
level, its engine in 27 DLLs.

## Measuring

```sh
# Launch to menu, the menu's frame rate, into the Fort level with the mouse,
# the level's frame rate where the game starts, and CPU profiles of both
# workers there. --headed: Google Chrome in a window on the real GPU;
# headless: Chromium with SwiftShader (the guest's CPU time is the same).
node tools/web/bench/farcry.mjs DEMO_DIR [--headed] [--fresh] [--out target/bench/farcry] \
  [--level-secs 20] [--profile-ms 10000] [--syms target/wine-syms]
```

It prints a summary and writes `PREFIX.json` (the numbers, to compare runs),
`PREFIX.log`, the menu and level frames, and the profiles. The browser
profile, with the page's translation cache, is kept next to them, so the
first run is a cold start and later ones are warm (`--fresh` for cold).
Profiling needs Node 22.4 or later (its `WebSocket`).

The same commands drive any program (`tools/web/drive.mjs`):

| Command | What it does |
| --- | --- |
| `profile MS [NAME]` | CPU profiles of the guest worker (`runtime/web/worker.mjs`) and the render worker (`runtime/wine/d3d-worker.mjs`), sampled every 250 µs over the DevTools Protocol: time by category, translated x86 by DLL, top functions; `.cpuprofile` files open in Chrome DevTools (Performance, "Load profile") |
| `fps MS` | frame rate over MS from the render worker's statistics: average, lowest half second, worst frame, draws per frame, render worker busy; also a line `fps {json}` |
| `frame LABEL` | the next presented Direct3D frame as a PNG (canvas and offscreen present, where `shot` sees only the GDI screen) |
| `waitpage EXPR [MS]` | waits until a page expression holds, e.g. `window.webwindows.d3dPerf()?.drawsPerFrame > 300` |

`tools/web/cdp-profile.mjs PROFILE --images IMAGES.json --syms DIR`
summarizes a saved profile again. Translated functions are named
`x86_<address>` or `<export>@<address>` (`crates/wwt/src/codegen.rs`); the
images the program loaded (`window.webwindows.images()`, from the status
samples) turn addresses into DLL+offset, and with `--syms`, a directory of
unstripped PE files (Wine's DLLs from its build tree,
`/opt/wine-build/dlls/*/i386-windows/*.dll`), offsets into function names
and source lines.

The status samples (every 2 s; `drive.mjs` prints them) carry where the
program's thread waited on the render worker, in ms per second: for the
batch slot and for fences (readbacks), with readback MB/s:
`d3d 100/s (waits: slot 0 ms/s, fence 80x 475 ms/s)`.

## Far Cry, measured

Fort level, standing in the boat at the start, MacBook Pro (Apple Silicon),
Chrome 154, headed (Metal), without vsync (the benchmark's default; see
below), each step on top of the ones before:

| Change | fps | Where it was |
| --- | --- | --- |
| Start | 19.8 | 4 readbacks a frame, 47% of the time |
| Colour blits on the GPU, bounds traps for the game's DLLs, x87 registers forwarded within blocks | 64–69 (two runs) | game code 25–37% faster per function from the x87 pass (headless profiles) |
| Wine's DLLs built with SSE math | 84 | wined3d's matrices and the mixer in x87 |
| An exact system time on Wine's Unix side | 92 | DirectInput's polls slept 1 ms each |

Headless (SwiftShader) runs reached 58 fps after the blit fix and then
stopped telling much: with vsync they sit at 60, and without it they wait
for SwiftShader, which draws on the CPU.

Launch to menu: 64 s cold; about 10 s warm with the DLL translation cache.

## What was found

**Four readbacks a frame (47% of the time).** The guest worker's profile
had 44% of its time in `d3d.mjs:unixCall` itself: the program's thread
blocked in `Atomics.wait`. The wait counters put it on fences: 80 a second,
about 6 ms each. wined3d's WebGPU adapter did every colour blit on the CPU
(its blitter passed them to wined3d's CPU blitter, which reads source and
destination back, blits and uploads), and Far Cry copies the back buffer for
its screen effects every frame. Each readback waits for the render worker's
whole queue and the GPU. Colour blits between GPU textures now go to the
core's `STRETCH_RECT` (`wgpu_blit_colour` in
`native/wined3d-wgpu/adapter_wgpu.c`); colour keys, mirrored rectangles,
volumes and destinations that are not render targets stay on the CPU. Fence
waits went to zero and the frame rate tripled. Wine's rendering tests: D3D9
133/133 and D3D8 60/60 functions without failures, as before; DirectDraw 7
803 failures (from 808: `test_surface_format_conversion_alpha` 51, from 56).

**x87 registers in memory.** The translator keeps x87 registers in the CPU
struct, addressed through the stack top at run time: every `fld`, `fmul`
or `fstp` loads and stores there and rewrites the tag word. Far Cry's
engine is x87 code (2004's MSVC), so is all of Wine's float code built with
MinGW's defaults. `opt::forward_x87` follows the stack top within a block
(the block's starting top plus a known amount), so a load of a register the
block already loaded or stored becomes that value, and a store that a later
store replaces, with nothing in between that reads it or can fault, goes.
In the hottest culling function native loads went from 685 to 91.

**wined3d's float code was x87.** Wine's i386 DLLs are built with MinGW's
default `-mfpmath=387`. `tools/wine/build.sh` now builds them with
`-msse2 -mfpmath=sse`: the translator keeps SSE values in WebAssembly
locals. wined3d's per-draw fixed-function matrices (`invert_matrix`,
`multiply_matrix`) left the top of the profile and the mixer got 40%
cheaper.

**1 ms sleeps in DirectInput's polls.** With the idle time broken down by
what the threads waited for (status samples, `idle`), 85 ms a second went
to `polling (asked 1 ms)` under `dinput8.dll`: Wine's DirectInput calls
`MsgWaitForMultipleObjectsEx` with a zero timeout every time a game reads a
device. win32u turns the timeout into an absolute time from
`NtQuerySystemTime`, which on Emscripten came from `Date.now()` in
nanoseconds as a double, past 2^53, so up to a tick (100 ns) off; when it
came out a tick ahead of wineserver's clock (from `gettimeofday`, exact)
the poll waited for a timer, rounded up to a millisecond.
`native/wine-unix/prepare.py` now has `NtQuerySystemTime` compute integer
milliseconds times 10,000.

**Vsync.** A Direct3D 9 game presents with vsync unless it asks otherwise,
and the render worker waits for the display's next frame then. To measure
how fast a game runs, the page's `vsync` box (`?d3dvsync=0`) presents
without waiting; the benchmark does that unless `--vsync`.

## Where the time goes now

Headed, at 92 fps, the guest worker is 96% translated x86, without idle
time in the level. The biggest single functions are wined3d's state
application per draw (`wined3d_device_apply_stateblock` 5%,
`adapter_wgpu_draw_primitive` 3.5%, `wgpu_cmd_alloc` 1.3%), DirectSound's
mixer (4%) and Far Cry's own culling and rendering code
(`cry3dengine.dll`, `xrenderd3d9.dll`).

## Next

* **wined3d per draw.** It runs translated, about a quarter of a frame;
  running it (and d3d9) as native WebAssembly, or a direct Direct3D 9 path
  to the d3dgpu core, removes most of it.
* **The translator's code.** About 86 bytes of WebAssembly per x86
  instruction (`xrenderd3d9.dll`: 44 MB); x87 stores at block ends and the
  tag word could go too (registers in locals across blocks).
* **Mixing.** `DSOUND_MixToPrimary` as native code, as ntdll's heap and the
  string functions are (`docs/performance.md`).
* **Cold start.** The translator takes 14 s for `xrenderd3d9.dll` natively
  too (about 37,000 instructions a second), and sometimes overflows its
  stack on Wine's `opengl32.dll` (recursion whose depth varies run to run).

## Measuring translated x86 control flow

An observed PC can be a return address inside a function. Optimized PE translation
with flag analysis keeps these profile entries callable and can also follow them
in one enclosing region. This avoids a register spill and tail call on the
ordinary path, whatever the size of the body.
An entry already included elsewhere cannot start a new chain of joined bodies.
The existing region size limit still applies.

For diagnostic builds, enable the optional Cargo feature with
`cargo build --locked -p wwt-wasm --features wwt/event-counters --target wasm32-unknown-unknown --profile release-wasm`.
Keep a separate translation cache for each compiler binary. The default build
emits no counter updates. Compare FPS with the default build only.

For an instrumented x86 CPU, read the little-endian unsigned words at
`cpu + abi.cpu.EVENT_COUNTERS` up to `abi.cpu.EVENT_COUNT` while it is stopped.
Use the same CPU instance at both ends of a window. Subtract snapshots with
`(end - start) >>> 0` before dividing by the frame count. Sample often enough
that each delta is below 2^32. For long runs, accumulate those deltas in the host.
Resetting or recycling the CPU starts a new series. The x64 layout does not
collect these events.

| Index | Dynamic event |
|---|---|
| 0 | Translated function entry, including tail calls |
| 1–3 | Direct local call, direct call via lookup, indirect call |
| 4 | Tail lookup including switch fallback |
| 5–6 | Direct tail call, exit to dispatcher |
| 7 | Guest return terminator |
| 8–9 | Individual state stores in sync and loads in reload, including slow paths |
| 10 | Flag stores included in index 8 |
| 11 | Shared fault block entered |
| 12 | Preemption poll, including polls that continue |

State counts measure emitted register transfers at run time. They exclude
ordinary guest memory operations. Preemption polls are distinct from yields.

### Indirect call samples

Build the Fast i386 provider with
`cargo build --locked -p wwt-wasm --target wasm32-unknown-unknown --profile release-wasm --features wwt/call-samples`.
This also enables event counters. Use a distinct cache and a runtime that
allocates the full advertised CPU size. The diagnostic x86 CPU has an extra
512 KiB for a ring. The standard provider keeps its 640-byte CPU layout.

Every 1,024th indirect call that passed the call depth check records four
little-endian u32 words before table lookup. The ring starts at
`abi.cpu.CALL_SAMPLES` bytes from the CPU base and holds
`abi.cpu.CALL_SAMPLE_CAPACITY` records. The period is
`abi.cpu.CALL_SAMPLE_PERIOD`. The current slot is
`floor(eventCounters[3] / period) % capacity`, including after counter wrap.

| Word | Value |
|---|---|
| 0 | Guest return PC, which identifies the call site |
| 1 | Guest destination before lookup |
| 2 | Dirty GPR mask in bits 0–7 and continuation reload mask in bits 16–23 |
| 3 | Entry PC of the enclosing translated function, after inlining |

The masks use x86 register encoding order. The reload mask describes an
ordinary matching return. A fault or unwind can skip the reload. A sampled
target is a prediction candidate only. A periodic sampler can miss a rare
target or correlate with a loop period. Keep the original indirect path on
guard failure. Check the independent workload transcript and benchmark with
sampling disabled.

## Ranked direct calls in PE32

The optional Wasm export `wwt_translate_pe_with_inline_profile` takes the six
ordinary PE arguments followed by a byte pointer, a record count and a progress
flag. Each record contains two little-endian u32 image addresses, caller entry
then callee entry, in decreasing priority. Pass at most 512 pairs per module.
Keep discovery seeds separate. Zero or oversized counts disable this pass.
Include the ordered profile bytes in the host's compiled-module cache key.

After ordinary inlining, the translator considers remaining direct calls in
profile order. It reuses the normal eligibility and return-address checks,
with a growth allowance of 1,500 IR instructions per caller within the existing
6,000-instruction limit. Stale pairs have no effect on indirect control flow.
To evaluate a profile, train on one capture and time separate runs with
profiling disabled, including a control without the extra hints.

## Usual targets of indirect calls in PE32

`wwt_translate_pe_with_call_profile` takes the same arguments with a second
list before the progress flag: a byte pointer and a record count. Each record
contains two little-endian u32 image addresses, the return address of an indirect
call and the entry of the function it mostly goes to. The call then compares and
calls that function directly, and goes through the lookup for any other target.
A record for a target outside the image, for target 0 or for an unknown call
does not change the calls.
Such calls count in the events 1 and 3 when they go to the usual target.

The list changes the speed of a module and nothing else. So a host can put it in
its cache key, or keep it beside the module and translate again once it has
learned enough new targets.

Flag bit 14 of the translation functions (`CodegenConfig::record_calls`) lets the
host learn these targets while the program runs: an indirect call without a
record notes its return address and its target in the CPU struct before the
lookup. `CALL_TARGETS` and `CALL_TARGET_SLOTS` in the ABI JSON give the place and
the number of the slots, two u32 each. The host has to allocate them behind the
struct and set them to zero. A slot belongs to a hash of the return address, so
calls overwrite each other. A host that reads the slots now and then and clears
them gets a fair sample. A call that has a record notes nothing, even when it
goes elsewhere. So a host can pass the calls that have no usual target, too, with
target 0, and only new ones still cost the two stores. x64 code and 64-bit memories ignore the flag.

## One module of the hot functions of several images

In their own modules, functions of different images reach each other through the
lookup, and the engine inlines nothing across a module's border.
`wwt_translate_hot` translates the functions that a program spends most of its
time in once more, into one module where they call each other directly. The host
puts their entries into the lookup in place of the old ones, which stay valid.

The images are not analysed again. The module of a whole 32-bit image in fast mode
carries `wwt.facts`, one byte per function in the order of `wwt.funcs` (`abi::facts`:
whether it reads the flags of its caller, whether a caller reads the ones it
returns with, whether another function contains it). With these only the functions
asked for have to be decoded.

1. `wwt_hot_image(file, len, functions, facts, n_functions)` for each image: the PE
   file with the base it is mapped at, and the contents of its two sections. The
   translator copies what it needs, so the host can free the file before it brings
   the next. The result is 0 for an image that cannot be used.
2. `wwt_translate_hot(places, n_places, targets, n_targets, max_insts, opt_level,
   flags, progress)`: `places` are u32 addresses in those images, the most
   important first. The function around each is taken until `max_insts` x86
   instructions are reached, with the small functions that those call. An address
   where a program was seen to go on inside of a function has an entry of its own
   in the image's module. Here it gets one only when it is among the places, so
   pass those that the program often goes on at. `targets` are
   usual targets as above, here also from one image to another. The images are
   gone afterwards.

The module lists the pages it was made from in `wwt.smc_pages`: when the program
writes to one of them, or unloads an image, the host has to put the old entries
back. Changing the module changes the speed and nothing else, as every function
in it does the same as the one in its image's module.
