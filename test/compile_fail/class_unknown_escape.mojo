# Python's rule for character classes: an escaped ASCII letter or digit
# that is not a recognized escape is an ERROR, not a literal. The old
# fallthrough silently read such an escape as its letter ([\j] as the set
# {j}) — worse than a rejection. (\p{..} used to be the example here; it
# is a class member now, see test_parser_runtime.)
# EXPECT-ERROR: Invalid escape sequence '\j' in character class
from emberregex import Regex


def main():
    var re = Regex["[\\j]+"]()
    _ = re.search("abc")
