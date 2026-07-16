from collections.abc import Sequence
from typing_extensions import Annotated, Literal
from typing import (Optional, Union)

import tensorpc.core.dataclass_dispatch as dataclasses
from tensorpc.core.annolib import Undefined, undefined
from tensorpc.core.datamodel import typemetas
from tensorpc.dock.core.component import (UIType, ContainerBaseProps)

from .base import (Object3dBaseProps, ThreeLayoutType, NumberType, Object3dBase, Vector3Type,
                ThreeBasicProps, ThreeComponentBase, Object3dContainerBaseProps,
                ThreeContainerBase, ThreeComponentType, Object3dContainerBase)


@dataclasses.dataclass
class PointLightProps(Object3dBaseProps):
    color: Annotated[int | str | Undefined,
                     typemetas.ColorRGB()] = undefined
    intensity: NumberType | Undefined = undefined
    distance: NumberType | Undefined = undefined
    decay: NumberType | Undefined = undefined
    castShadow: bool | Undefined = undefined
    power: NumberType | Undefined = undefined
    helperSize: NumberType | Undefined = undefined


class PointLight(Object3dBase[PointLightProps]):

    def __init__(self,
                 position: Vector3Type | Undefined = undefined,
                 color: Annotated[int | str | Undefined,
                                  typemetas.ColorRGB()] = undefined,
                 intensity: NumberType | Undefined = undefined) -> None:
        super().__init__(UIType.ThreePointLight, PointLightProps)
        self.props.color = color
        self.props.intensity = intensity
        self.props.position = position

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class AmbientLightProps(Object3dBaseProps):
    color: Annotated[int | str | Undefined,
                     typemetas.ColorRGB()] = undefined
    intensity: NumberType | Undefined = undefined


class AmbientLight(Object3dBase[AmbientLightProps]):

    def __init__(self,
                 color: Annotated[int | str | Undefined,
                                  typemetas.ColorRGB()] = undefined,
                 intensity: NumberType | Undefined = undefined) -> None:
        super().__init__(UIType.ThreeAmbientLight, AmbientLightProps)
        self.props.color = color
        self.props.intensity = intensity

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class HemisphereLightProps(Object3dBaseProps):
    color: Annotated[int | str | Undefined,
                     typemetas.ColorRGB()] = undefined
    intensity: NumberType | Undefined = undefined
    groundColor: NumberType | str | Undefined = undefined


class HemisphereLight(Object3dBase[HemisphereLightProps]):

    def __init__(
            self,
            color: Annotated[int | str | Undefined,
                             typemetas.ColorRGB()] = undefined,
            intensity: NumberType | Undefined = undefined,
            ground_color: NumberType | str | Undefined = undefined) -> None:
        super().__init__(UIType.ThreeHemisphereLight, HemisphereLightProps)
        self.props.color = color
        self.props.intensity = intensity
        self.props.groundColor = ground_color

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class DirectionalLightProps(Object3dBaseProps):
    color: Annotated[int | str | Undefined,
                     typemetas.ColorRGB()] = undefined
    intensity: NumberType | Undefined = undefined
    castShadow: bool | Undefined = undefined
    targetPosition: Vector3Type | Undefined = undefined
    helperColor: NumberType | Undefined = undefined
    helperSize: NumberType | Undefined = undefined


class DirectionalLight(Object3dBase[DirectionalLightProps]):

    def __init__(
            self,
            position: Vector3Type | Undefined = undefined,
            color: Annotated[int | str | Undefined,
                             typemetas.ColorRGB()] = undefined,
            intensity: NumberType | Undefined = undefined,
            target_position: Vector3Type | Undefined = undefined) -> None:
        super().__init__(UIType.ThreeDirectionalLight, DirectionalLightProps)
        self.props.color = color
        self.props.intensity = intensity
        self.props.targetPosition = target_position
        self.props.position = position

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class SpotLightProps(Object3dBaseProps):
    color: Annotated[int | str | Undefined,
                     typemetas.ColorRGB()] = undefined
    intensity: NumberType | Undefined = undefined
    distance: NumberType | Undefined = undefined
    decay: NumberType | Undefined = undefined
    castShadow: bool | Undefined = undefined
    angle: NumberType | Undefined = undefined
    penumbra: NumberType | Undefined = undefined
    power: NumberType | Undefined = undefined
    targetPosition: Vector3Type | Undefined = undefined
    helperColor: NumberType | Undefined = undefined


class SpotLight(Object3dBase[SpotLightProps]):

    def __init__(
            self,
            position: Vector3Type | Undefined = undefined,
            color: Annotated[int | str | Undefined,
                             typemetas.ColorRGB()] = undefined,
            intensity: NumberType | Undefined = undefined,
            target_position: Vector3Type | Undefined = undefined) -> None:
        super().__init__(UIType.ThreeSpotLight, SpotLightProps)
        self.props.color = color
        self.props.intensity = intensity
        self.props.targetPosition = target_position
        self.props.position = position

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class SkyProps(ThreeBasicProps):
    distance: NumberType | Undefined = undefined
    sunPosition: Vector3Type | Undefined = undefined
    inclination: NumberType | Undefined = undefined
    azimuth: NumberType | Undefined = undefined
    mieCoefficient: NumberType | Undefined = undefined
    mieDirectionalG: NumberType | Undefined = undefined
    rayleigh: NumberType | Undefined = undefined
    turbidity: NumberType | Undefined = undefined


class Sky(ThreeComponentBase[SkyProps]):

    def __init__(self) -> None:
        super().__init__(UIType.ThreeSky, SkyProps)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class EnvGround:
    radius: NumberType | Undefined = undefined
    height: NumberType | Undefined = undefined
    scale: Vector3Type | Undefined = undefined


@dataclasses.dataclass
class EnvironmentProps(ContainerBaseProps):
    files: list[str] | str | Undefined = undefined
    resolution: int | Undefined = undefined
    background: bool | Literal["only"] | Undefined = undefined
    blur: int | Undefined = undefined
    preset: Literal["sunset", "dawn", "night", "warehouse", "forest", "apartment", "studio", "city", "park", "lobby"] | Undefined = undefined
    ground: EnvGround | bool | Undefined = undefined
    path: str | Undefined = undefined


class Environment(ThreeContainerBase[EnvironmentProps, ThreeComponentType]):

    def __init__(self, children: ThreeLayoutType | None = None) -> None:
        if children is None:
            children = {}
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}

        super().__init__(UIType.ThreeEnvironment, EnvironmentProps,
                         {**children})

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

