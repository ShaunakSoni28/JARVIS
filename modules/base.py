"""Common interface every JARVIS capability module implements."""

from dataclasses import dataclass


@dataclass
class ModuleStatus:
    name: str
    online: bool
    detail: str


class Module:
    """Base class: a named capability with a health report."""

    name = "module"
    description = ""

    def status(self) -> ModuleStatus:
        return ModuleStatus(self.name, True, "operational")
