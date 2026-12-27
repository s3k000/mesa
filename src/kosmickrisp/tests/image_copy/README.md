# Copies between images

`image_copy` sends bytes through two images of formats with the same size of
texel or block, layers to layers, layers to depth and back, and compares. Small
updates before each copy move the driver's intermediate buffer about.

    cc -std=c11 image_copy.c -lvulkan -o image_copy && ./image_copy
