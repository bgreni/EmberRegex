# A group looked up by a compile-time name is checked against the pattern
# when the program is built: a name no group has is a compile error that
# quotes the name and the pattern, never a -1 at run time. (The run-time
# lookup, `group_index(name)`, is the one that returns -1.)
# EXPECT-ERROR: no group named 'yaer'
from emberregex import Regex


def main():
    comptime R = Regex["(?P<year>\\d{4})-(?P<month>\\d\\d)"]
    print(R.group_index["yaer"]())
