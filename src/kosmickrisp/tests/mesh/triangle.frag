// SPDX-License-Identifier: MIT
#version 460
#extension GL_EXT_mesh_shader : require
layout(location=0) perprimitiveEXT in vec4 meshColour;
layout(location=0) out vec4 colour;
void main() { colour = meshColour; }
