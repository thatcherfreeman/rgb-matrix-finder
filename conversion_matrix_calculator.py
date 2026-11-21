from argparse import ArgumentParser
import src.color_conversions as color_conversions
import numpy as np


def main():
    parser = ArgumentParser(
        description="Computes the matrix to convert from one gamut to another. CAT02 Chromatic Adaptation is on by default."
    )

    gamuts = {
        "AP0": color_conversions.GAMUT_AP0,
        "AP1": color_conversions.GAMUT_AP1,
        "APPLE_LOG2": color_conversions.GAMUT_APPLE_LOG2,
        "AWG3": color_conversions.GAMUT_AWG3,
        "AWG4": color_conversions.GAMUT_AWG4,
        "DLOG2": color_conversions.GAMUT_DLOG2,
        "DWG": color_conversions.GAMUT_DWG,
        "EGAMUT": color_conversions.GAMUT_EGAMUT,
        "EGAMUT2": color_conversions.GAMUT_EGAMUT2,
        "KINEFINITY": color_conversions.GAMUT_KINEFINITY_WIDE_GAMUT,
        "P3D65": color_conversions.GAMUT_P3_D65,
        "REC601": color_conversions.GAMUT_REC601,
        "REC709": color_conversions.GAMUT_REC709,
        "REC2020": color_conversions.GAMUT_REC2020,
        "XYZ": color_conversions.GAMUT_XYZ,
    }

    parser.add_argument(
        "source_gamut",
        choices=gamuts.keys(),
        help="Choose a source color space for the matrix",
    )
    parser.add_argument(
        "target_gamut",
        nargs="?",
        choices=gamuts.keys(),
        help="Choose a target color space for the matrix",
    )
    parser.add_argument(
        "--no-cat",
        action="store_true",
        help="Disable Chromatic Adaptation Transform (CAT02) when computing the conversion matrix",
    )
    parser.add_argument(
        "--digits",
        type=int,
        default=16,
        help="Number of decimal digits to print (default: 16)",
    )
    args = parser.parse_args()

    source_gamut = gamuts[args.source_gamut.upper()]
    target_gamut = gamuts[args.target_gamut.upper()]
    chromatic_adaptation = not args.no_cat

    print(
        f"Chromatic Adaptation:\n  {'ENABLED' if chromatic_adaptation else 'DISABLED'}."
    )

    print(
        f"Computing conversion matrix\n  from: {args.source_gamut}\n  to:   {args.target_gamut}"
    )

    matrix: color_conversions.ColorMatrix = source_gamut.get_conversion_to_gamut(
        target_gamut, chromatic_adaptation=chromatic_adaptation
    )

    print("Conversion Matrix:\n")
    print("{")
    for row in matrix.mat:
        formatted_row = ", ".join(f"{v:.{args.digits}f}" for v in row)
        print(f"    {{{formatted_row}}},")
    print("}\n")


if __name__ == "__main__":
    main()
