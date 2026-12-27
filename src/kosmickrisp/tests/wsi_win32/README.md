# Windows on Windows

`wsi_win32` opens windows and presents to them: what a surface says of present
IDs and waits, what a present answers when the window has another size, had one
before the swapchain was made, or is gone, waits of 2^32 ms, for ever and of
200 ms, and four windows with a thread each that make new swapchains.

    x86_64-w64-mingw32-clang -std=c11 wsi_win32.c -lvulkan-1 -lgdi32 -o wsi_win32.exe

It needs a desktop. Exit code 0 and `PASS`, else 1 and what was wrong.
