#!/usr/bin/env python3
# Copyright 2024 Valve Corporation
# Copyright 2024 Alyssa Rosenzweig
# SPDX-License-Identifier: MIT

import argparse
import sys

VALID_COMMON_VK_OPTIONS = {
    "force_vk_vendor",
}

def declare_options(kosm):
    import drirc_gen

    B = drirc_gen.DrircBool

    misc_options = [
        B("kk_fake_depth_bounds", False,
          "Reports support for depth bounds test even if the hardware does not support it",
          c_name="fake_depth_bounds"),
        # A depth prepass and a separately compiled color pass can rely on
        # equal depth even when neither shader declares invariant position.
        # Keep their position calculations consistent by default on Kosmodrom.
        B("vs_position_always_invariant", kosm,
          "Forces all pre-rasterization shader geometry outputs to be invariant",
          c_name="position_always_invariant"),
    ]
    debug_options = []
    features_options = []
    performance_options = []

    drirc_gen.add_common_vk_options(debug_options, features_options, misc_options,
                                    valid_options=VALID_COMMON_VK_OPTIONS)
    drirc_gen.add_common_vk_wsi_options(debug_options, performance_options)

    return [
        drirc_gen.DrircSection("Debugging", debug_options, c_name="debug"),
        drirc_gen.DrircSection("Performance", performance_options, c_name="performance"),
        drirc_gen.DrircSection("Miscellaneous", misc_options, c_name="misc"),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-p', '--import-path', required=True)
    parser.add_argument('--drirc-src', required=True)
    parser.add_argument('--drirc-hdr', required=True)
    parser.add_argument('--validate', required=True)
    parser.add_argument('--kosm', action='store_true')
    args = parser.parse_args()

    sys.path.insert(0, args.import_path)
    import drirc_gen

    options = declare_options(args.kosm)

    drirc_gen.drirc_validate([args.validate], options)

    drirc_gen.drirc_generate(args.drirc_src, args.drirc_hdr, "kk", options)


if __name__ == '__main__':
    main()
