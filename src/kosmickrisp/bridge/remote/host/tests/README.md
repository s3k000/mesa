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
2. Fill the store to its 32-generation limit. Check that the open reader
   holds each generation by inode. Have a second process save a new one
   and verify eviction while the reader is still alive. The reader must
   compile a new pipeline and remove its working directory on close.
3. Kill a paused test child. Verify that the next process reclaims the
   stale links and reopens the new pipeline from disk.

The test checks both archive hits and newly archived pipelines. It makes
no assumption about the time taken by the Metal compiler. The subprocess
timeouts bound failures if the helper hangs.
