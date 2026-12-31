# Optional jump table data for demand translation

A host can feature-detect the Wasm export `wwt_translate_with_data`. It accepts the arguments of `wwt_translate` followed by a pointer and a byte length in the compiler's linear memory. The caller keeps all input buffers valid and stable for the duration of the call. A zero length selects the ordinary path and permits a null data pointer. The output follows the usual translation result convention.

The extra buffer contains up to eight consecutive records. Each starts with the guest table address and the payload length, both little-endian unsigned 32-bit integers. The payload is a copy of at most 1024 bytes beginning at that guest address. The next header immediately follows the payload. A host may stop copying at the first nonlocal target. Only complete four-byte entries can contribute targets.

Only optimized flat 32-bit translations of up to 4096 code bytes use these records. The code reader never sees the payload. A bounded switch needs a complete target list, all destinations in the original code window and at most 64 distinct destinations. An immediate conditional guard leading out of the window disables this optimization.

The table remains writable. Execution reads the guest target and checks it against the proposed case. A different target uses the ordinary indirect path. Missing or incomplete data leaves the ordinary translation available. Hosts that cache generated code should distinguish the new compiler build from previous ones.
