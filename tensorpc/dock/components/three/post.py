from typing import (Union)

import tensorpc.core.dataclass_dispatch as dataclasses
from tensorpc.core.annolib import Undefined, undefined
from tensorpc.core.datamodel import typemetas
from tensorpc.dock.core.component import (UIType)
from collections.abc import Sequence
from .base import BlendFunction, NumberType, ThreeBasicProps, ToneMapppingMode, ThreeEffectBase, ContainerBaseProps, ThreeContainerBase, ThreeEffectType

@dataclasses.dataclass
class EffectComposerProps(ContainerBaseProps):
    enabled: bool | Undefined = undefined
    depthBuffer: bool | Undefined = undefined
    disableNormalPass: bool | Undefined = undefined
    stencilBuffer: bool | Undefined = undefined
    autoClear: bool | Undefined = undefined
    multisampling: int | Undefined = undefined
    resolutionScale: NumberType | Undefined = undefined
    renderPriority: int | Undefined = undefined


class EffectComposer(ThreeContainerBase[EffectComposerProps, ThreeEffectBase]):
    """when you use postprocessing, you need to set flat=False in canvas (disable default tonemapping) and
    use ToneMapping effect in postprocessing.
    high-precision frame buffer is enabled by default.
    """

    def __init__(self, children: ThreeEffectType) -> None:
        if children is None:
            children = {}
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        for v in children.values():
            assert isinstance(
                v, ThreeEffectBase), "child of effect composer must be effect."
        super().__init__(UIType.ThreeEffectComposer, EffectComposerProps,
                         {**children})

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class ToneMappingProps(ThreeBasicProps):
    blendFunction: BlendFunction | Undefined = undefined
    mode: ToneMapppingMode | Undefined = undefined
    adaptive: bool | Undefined = undefined
    resolution: NumberType | Undefined = undefined
    maxLuminance: NumberType | Undefined = undefined
    whitePoint: NumberType | Undefined = undefined
    middleGrey: NumberType | Undefined = undefined
    minLuminance: NumberType | Undefined = undefined
    averageLuminance: NumberType | Undefined = undefined
    adaptationRate: NumberType | Undefined = undefined


class ToneMapping(ThreeEffectBase[ToneMappingProps]):

    def __init__(self) -> None:
        super().__init__(UIType.ThreeEffectToneMapping, ToneMappingProps)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class OutlineProps(ThreeBasicProps):
    selectionLayer: int | Undefined = undefined
    edgeStrength: NumberType | Undefined = undefined
    pulseSpeed: NumberType | Undefined = undefined
    visibleEdgeColor: NumberType | Undefined = undefined
    hiddenEdgeColor: NumberType | Undefined = undefined
    width: NumberType | Undefined = undefined
    height: NumberType | Undefined = undefined
    kernelSize: NumberType | Undefined = undefined
    blur: bool | Undefined = undefined
    xRay: bool | Undefined = undefined
    blendFunction: BlendFunction | Undefined = undefined


class Outline(ThreeEffectBase[OutlineProps]):

    def __init__(self) -> None:
        super().__init__(UIType.ThreeEffectOutline, OutlineProps)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class BloomProps(ThreeBasicProps):
    luminanceThreshold: NumberType | Undefined = undefined
    luminanceSmoothing: NumberType | Undefined = undefined
    blendFunction: BlendFunction | Undefined = undefined
    intensity: NumberType | Undefined = undefined
    resolutionX: NumberType | Undefined = undefined
    resolutionY: NumberType | Undefined = undefined
    kernelSize: NumberType | Undefined = undefined
    mipMap: bool | Undefined = undefined


class Bloom(ThreeEffectBase[BloomProps]):

    def __init__(self) -> None:
        super().__init__(UIType.ThreeEffectBloom, BloomProps)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class DepthOfFieldProps(ThreeBasicProps):
    focusDistance: NumberType | Undefined = undefined
    focalLength: NumberType | Undefined = undefined
    bokehScale: NumberType | Undefined = undefined
    height: NumberType | Undefined = undefined
    width: NumberType | Undefined = undefined
    blendFunction: BlendFunction | Undefined = undefined


class DepthOfField(ThreeEffectBase[DepthOfFieldProps]):

    def __init__(self) -> None:
        super().__init__(UIType.ThreeEffectDepthOfField, DepthOfFieldProps)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)
