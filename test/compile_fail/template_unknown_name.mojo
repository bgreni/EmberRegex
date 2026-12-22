# A replacement template given as a compile-time value is checked against
# the pattern while the program is built. The run-time form copies the same
# mistake into the output.
# EXPECT-ERROR: invalid replacement template: \g<lats> at byte 0: the pattern has no group of that name
from emberregex import Regex


def main():
    var re = Regex["(?P<first>\\w+) (?P<last>\\w+)"]()
    print(re.replace["\\g<lats>, \\g<first>"]("Jane Doe"))
