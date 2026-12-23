# No table can run a backreference, and a stream has nothing else.
# EXPECT-ERROR: cannot stream: it contains a backreference
from emberregex import RegexStream


def main() raises:
    var st = RegexStream["(a+)b\\1"]()
    _ = st.scan("aabaa")
