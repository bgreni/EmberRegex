# Flags behind pattern content hold for the rest of the group, except the one
# that is a decision for the whole pattern: the class syntax (?V1).
# EXPECT-ERROR: V1 is a global flag
from emberregex import Regex


def main():
    var re = Regex["a(?V1)[b--c]"]()
    _ = re.search("ab")
