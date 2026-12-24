# A set with a pattern that can match the empty string cannot stream
# (allow_empty admits it to block mode only). SetStream must refuse it at
# compile time and NAME the pattern, not blame the position cap.
# EXPECT-ERROR: pattern 1
# EXPECT-ERROR: can match the empty string
from emberregex import SetStream


def main() raises:
    var st = SetStream[["dog", "a*"], True]()
    _ = st.scan("dogaa")
