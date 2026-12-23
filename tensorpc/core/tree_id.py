from pflang.tree_id import UniqueTreeId as UniqueTreeId


class UniqueTreeIdForComp(UniqueTreeId):
    pass

class UniqueTreeIdForTree(UniqueTreeId):

    @classmethod
    def from_parts(cls,
                   parts: list[str],
                   splitter: str = ".") -> "UniqueTreeIdForTree":
        return super().from_parts(parts, splitter)

    def append_part(self,
                    part: str,
                    splitter: str = ".") -> "UniqueTreeIdForTree":
        return UniqueTreeIdForTree.from_parts(self.parts + [part], splitter)

    def extend_parts(self, parts: list[str], splitter: str = ".") -> "UniqueTreeIdForTree":
        return UniqueTreeIdForTree.from_parts(self.parts + parts, splitter)

    def pop(self):
        return UniqueTreeIdForTree.from_parts(self.parts[:-1])

    def __add__(
            self, other: "UniqueTreeIdForTree | UniqueTreeId | str") -> "UniqueTreeIdForTree":
        if isinstance(other, str):
            return UniqueTreeIdForTree.from_parts(self.parts + [other], ".")
        return UniqueTreeIdForTree.from_parts(self.parts + other.parts, ".")

    def copy(self) -> "UniqueTreeIdForTree":
        return UniqueTreeIdForTree(self.uid_encoded, self.splitter_length)
