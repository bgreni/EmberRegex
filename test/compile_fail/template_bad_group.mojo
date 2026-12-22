# See template_unknown_name.mojo: here the number is past the last group.
# EXPECT-ERROR: invalid replacement template: \3 at byte 2: the pattern has 2 group(s)
from emberregex import Regex


def main():
    var re = Regex["(\\w+) (\\w+)"]()
    print(re.replace["\\1\\3"]("Jane Doe"))
