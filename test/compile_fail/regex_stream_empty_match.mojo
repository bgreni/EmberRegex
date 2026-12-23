# A match of no bytes begins and ends anywhere: refused.
# EXPECT-ERROR: cannot stream: it can match the empty string
from emberregex import RegexStream


def main() raises:
    var st = RegexStream["a*"]()
    _ = st.scan("aab")
