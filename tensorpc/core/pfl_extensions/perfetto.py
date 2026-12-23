"""Perfetto color bindings for the JS backend."""

import dataclasses

from pflang import register_pfl_std
from tensorpc.utils import perfetto_colors


@register_pfl_std(mapped_name="PerfettoColor", backend="js", disable_dcls_ctor=True)
@dataclasses.dataclass
class PerfettoColor:
    rgb: tuple[float, float, float]
    cssString: str



@register_pfl_std(mapped_name="PerfettoColorScheme", backend="js", disable_dcls_ctor=True)
@dataclasses.dataclass
class PerfettoColorScheme:
    base: PerfettoColor
    variant: PerfettoColor
    disabled: PerfettoColor
    textBase: PerfettoColor
    textVariant: PerfettoColor
    textDisabled: PerfettoColor


@register_pfl_std(mapped_name="ColorUtil", backend="js", disable_dcls_ctor=True)
@dataclasses.dataclass
class ColorUtil:
    @staticmethod
    def getPerfettoColorRGB(color: str) -> tuple[float, float, float]:
        res = perfetto_colors.perfetto_string_to_color(color).base.rgb
        return res[0], res[1], res[2]

    @staticmethod
    def getPerfettoSliceColorRGB(color: str) -> tuple[float, float, float]:
        res = perfetto_colors.perfetto_slice_to_color(color).base.rgb
        return res[0], res[1], res[2]

    @staticmethod
    def getPerfettoVariantColorRGB(color: str) -> tuple[float, float, float]:
        res = perfetto_colors.perfetto_slice_to_color(color).variant.rgb
        return res[0], res[1], res[2]

    @staticmethod
    def getPerfettoVariantSliceColorRGB(color: str) -> tuple[float, float, float]:
        res = perfetto_colors.perfetto_slice_to_color(color).variant.rgb
        return res[0], res[1], res[2]

    @staticmethod
    def getPerfettoColor(color: str) -> PerfettoColorScheme:
        res = perfetto_colors.perfetto_string_to_color(color)
        return PerfettoColorScheme(
            base=PerfettoColor(res.base.rgb, res.base.cssString),
            variant=PerfettoColor(res.variant.rgb, res.variant.cssString),
            disabled=PerfettoColor(res.disabled.rgb, res.disabled.cssString),
            textBase=PerfettoColor(res.textBase.rgb, res.textBase.cssString),
            textVariant=PerfettoColor(res.textVariant.rgb, res.textVariant.cssString),
            textDisabled=PerfettoColor(res.textDisabled.rgb, res.textDisabled.cssString),
        )

    @staticmethod
    def getPerfettoSliceColor(color: str) -> PerfettoColorScheme:
        res = perfetto_colors.perfetto_slice_to_color(color)
        return PerfettoColorScheme(
            base=PerfettoColor(res.base.rgb, res.base.cssString),
            variant=PerfettoColor(res.variant.rgb, res.variant.cssString),
            disabled=PerfettoColor(res.disabled.rgb, res.disabled.cssString),
            textBase=PerfettoColor(res.textBase.rgb, res.textBase.cssString),
            textVariant=PerfettoColor(res.textVariant.rgb, res.textVariant.cssString),
            textDisabled=PerfettoColor(res.textDisabled.rgb, res.textDisabled.cssString),
        )
