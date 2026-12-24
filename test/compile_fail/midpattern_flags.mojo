# Flags behind pattern content hold for the rest of the group, except the two
# that are one decision for the whole pattern: the class syntax (?V1), and
# leaving UTF-8 mode.
# EXPECT-ERROR: V1 is a global flag
from emberregex import Regex


def main():
    var re = Regex["a(?V1)[b--c]"]()
    _ = re.search("ab")
