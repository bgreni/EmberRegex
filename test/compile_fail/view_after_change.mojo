# findall() returns views into its input: using one after the input was
# changed must not compile (it would read freed memory).
# EXPECT-ERROR: use of invalidated interior reference 'text["bytes"]'
from emberregex import Regex


def main():
    var re = Regex["[a-z]+"]()
    var text = String("ab cd")
    var words = re.findall(text)
    text += " and enough text to move the bytes"
    print(words[0])
