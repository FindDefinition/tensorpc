import dataclasses
from typing import Any, Dict, List, Union
from typing_extensions import Literal
from tensorpc.dock.jsonlike import Undefined, undefined
from tensorpc.core.datamodel.asdict import DataClassWithUndefined

@dataclasses.dataclass
class PyrightConfig:
    disableLanguageServices: bool | Undefined = undefined
    disableOrganizeImports: bool | Undefined = undefined
    disableTaggedHints: bool | Undefined = undefined
    openFilesOnly: bool | Undefined = undefined
    useLibraryCodeForTypes: bool | Undefined = undefined


@dataclasses.dataclass
class PythonAnalysisConfig:
    autoImportCompletions: bool | Undefined = undefined
    autoSearchPaths: bool | Undefined = undefined
    diagnosticMode: Literal["openFilesOnly", "workspace"] | Undefined = undefined
    diagnosticSeverityOverrides: dict[str, Any] | Undefined = undefined
    extraPaths: list[str] | Undefined = undefined
    logLevel: Literal["Error", "Warning", "Information", "Trace"] | Undefined = undefined
    stubPath: str | Undefined = undefined
    typeCheckingMode: Literal["basic", "strict", "off"] | Undefined = undefined
    typeshedPaths: list[str] | Undefined = undefined
    useLibraryCodeForTypes: bool | Undefined = undefined
    pythonPath: str | Undefined = undefined
    venvPath: str | Undefined = undefined
    include: list[str] | Undefined = undefined
    exclude: list[str] | Undefined = undefined
    ignore: list[str] | Undefined = undefined


@dataclasses.dataclass
class PythonConfig:
    analysis: PythonAnalysisConfig = dataclasses.field(
        default_factory=PythonAnalysisConfig)


@dataclasses.dataclass
class LanguageServerConfig(DataClassWithUndefined):
    pyright: PyrightConfig = dataclasses.field(default_factory=PyrightConfig)
    python: PythonConfig = dataclasses.field(default_factory=PythonConfig)
