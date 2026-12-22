# (*UCP) gives \d \w \s their Unicode sets, but every engine resolves
# \b and \B against the ASCII word bytes: the combination must fail the
# BUILD rather than pair an ASCII boundary with a Unicode \w. ((*UCP) on
# its own used to be rejected here; it compiles now.)
# EXPECT-ERROR: \b and \B are not supported with (*UCP)
from emberregex import Regex


def main():
    var re = Regex["(*UCP)(*UTF8)\\b\\w+"]()
    _ = re.search("abc")
