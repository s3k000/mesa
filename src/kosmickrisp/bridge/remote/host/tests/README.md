# Metal pipeline archive regression test

From the repository root on a Mac with Metal 4 hardware, macOS 26 or
later, a matching Xcode SDK and Python 3, run

```sh
python3 src/kosmickrisp/bridge/remote/host/tests/archive.py
```

The test compiles the helper's actual pipeline module with ARC. No VM,
installed app, configured Mesa build or existing archive is needed.
All files live in a fresh temporary directory on a volume that supports
hard links. The driver logs go to stderr. The test returns 77 outside
macOS or if the default device lacks Metal 4.

Each child opens the same temporary store. A reader first looks up a
known compute pipeline, which waits for the asynchronous open. It then
blocks on a pipe while the parent changes the store.

1. Move the entire public store after the reader opens it. A render
   pipeline created earlier must still be a hit.
2. Fill the store to a limit of 128 generations by flushing after each
   kernel. Verify a hit in the last generation before restarting. Have
   a reader hit the oldest generation and hold each generation by inode.
   A second process must evict the next oldest file. The reader must
   compile a new pipeline and remove its working directory on close.
3. Kill a paused test child. Verify that the next process reclaims the
   stale links and reopens the new pipeline from disk.
4. Check the defaults on malformed or overflowing limits. Disable the file
   limit, grow the store past 128 generations and set the byte budget to
   1 MiB. Check the exact files retained after a save and the byte counter.
5. Check that a custom limit of three files applies on open and after a save.
6. Pad an archive to make small and large generations. Over the file limit
   the small ones must leave first, down to a quarter of the limit, and over
   the byte limit the large ones, unless the small ones have more than a
   quarter of the bytes. Then check the default limit with more than 1024 files.

The test checks both archive hits and newly archived pipelines. It makes
no assumption about the time taken by the Metal compiler. The subprocess
timeouts bound failures if the helper hangs.

## Waits for a pipeline

`waits.m` checks that a wait raises the build of a large kernel, once, and
nothing else does: with several who wait, one who gives up, a build done
again after a crash of the compiler, and waits at any moment. Eighty large
kernels at once must leave threads for the rest of the process. The store
must get on while a program waits, also onto the disk, and when its queue
is full still take large kernels, but not without a limit in bytes. What
is ready must be on the disk soon also when only a long build goes on, and
at once when the helper ends. A second argument (`raise`, `crowd`, `store`,
`end` or `queue`) runs one part, so that they can run side by side. It only compiles. The command line tools are enough, no Xcode is needed. Run it
with `-fsanitize=thread`, too:

```sh
H=src/kosmickrisp/bridge/remote/host
clang -std=gnu11 -O1 -Wall -fobjc-arc -Wno-unguarded-availability-new -Iinclude -Isrc \
  -Isrc/kosmickrisp -Isrc/kosmickrisp/bridge -I"$H" "$H/kosm_host_pipeline.m" "$H/tests/waits.m" \
  -framework Foundation -framework Metal -o waits && ./waits "$(mktemp -d)"
```

It does not check that the compiler becomes faster: `ps -M` shows the
priority of its busy thread, 20 before and 31 after the wait.

## Output merger logic operations

From the repository root on a Metal 4 Mac, run

```sh
H=src/kosmickrisp/bridge/remote/host
xcrun clang -O1 -Wall -Werror -fobjc-arc -Iinclude -Isrc -Isrc/kosmickrisp \
  -Isrc/kosmickrisp/bridge -I"$H" "$H/kosm_host_pipeline.m" "$H/tests/logic_op.m" \
  -framework Foundation -framework Metal -o logic_op
./logic_op
MTL_DEBUG_LAYER=1 ./logic_op
```

The test draws all 16 operations with all 16 channel masks into one
16 × 16 texture per format, first with colour only and then with a packed
Depth32Float_Stencil8 attachment. The fragment shader reads its colour
from a buffer bound through a Metal 4 argument table. The test compares
each of the 1,024 pixels per run with a CPU result,
including channels that must retain their initial contents. It checks
RGBA8Uint and RGBA8Unorm directly on Metal. Windows determines which
formats can use logic operations through D3D12 separately. Exit 77
means the device or the optional descriptor selectors are unavailable.
