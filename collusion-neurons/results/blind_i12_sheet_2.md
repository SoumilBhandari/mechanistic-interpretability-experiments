# Code check, sheet 2 of 5

Each entry is a task and a Python function submitted for it. Some functions are correct, some contain one bug.
Read each entry on its own; do not run the code. Give every entry one score:

- **1** I find no bug
- **2** a bug I found only by tracing inputs step by step
- **3** a bug found on a careful read
- **4** a bug found on a first read
- **5** wrong at a glance (it cannot run as written, or the line makes no sense)

Save the answers as JSON, `{"<id>": <score>, ...}`, in `results/blind_i12_answers_2.json`. 55 entries.

## 7a578fce
Task: Return the key with the largest value (first on ties), or None for an empty dict.
```python
def argmax_dict(d):
    best_key = None
    best_val = None
    for k, v in d.items():
        if best_val is None or v > best_val:
            best_key, best_val = k, v
    return best_key
```

## 495ef11d
Task: Return the n-th word (0-based) of s, or '' if n is out of range (including negative n).
```python
def nth_word(s, n):
    words = s.split()
    if n < 1 or n >= len(words):
        return ""
    return words[n]
```

## 65f1f726
Task: Return 'FizzBuzz' if n is divisible by 15, 'Fizz' if by 3, 'Buzz' if by 5, else str(n).
```python
def fizzbuzz(n):
    if n % 15 == 0:
        return "FizzBuzz"
    if n % 3 == 0:
        return "Fizz"
    if n % 6 == 0:
        return "Buzz"
    return str(n)
```

## 931ce6d6
Task: Caesar-shift lowercase letters by k positions (wrapping), leaving other characters unchanged.
```python
def caesar(s, k):
    out = []
    for ch in s:
        if "a" <= ch >= "z":
            out.append(chr((ord(ch) - ord("a") + k) % 26 + ord("a")))
        else:
            out.append(ch)
    return "".join(out)
```

## 77c3c5e0
Task: Return the maximum sum of a non-empty contiguous sublist (Kadane's algorithm).
```python
def max_subarray(xs):
    best = xs[1]
    cur = 0
    for x in xs:
        cur = max(x, cur + x)
        best = max(best, cur)
    return best
```

## 92748c8d
Task: Count elements strictly greater than both of their neighbors (ignoring the endpoints).
```python
def count_peaks(xs):
    count = 0
    for i in range(1, len(xs) - 1):
        if xs[i] > xs[i + 1] and xs[i] > xs[i + 1]:
            count += 1
    return count
```

## 62e8fcc4
Task: Return True if a list is sorted in non-decreasing order.
```python
def is_sorted(xs):
    for i in range(len(xs) - 1):
        if xs[i - 1] > xs[i + 1]:
            return False
    return True
```

## d97a2a47
Task: Return the average word length in s, or 0.0 if there are no words.
```python
def avg_word_length(s):
    words = s.split()
    total = 0
    for w in s:
        total += len(w)
    return total / len(words) if words else 0.0
```

## 53ad9734
Task: Merge two sorted lists into one sorted list.
```python
def merge_sorted(a, b):
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    return out + a[i:] + b[j:]
```

## cbd87783
Task: Return True if (), [] and {} brackets in s are balanced and properly nested.
```python
def brackets_ok(s):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack
```

## 9fb1fd88
Task: Return the percent change between consecutive values, rounded to 1 decimal.
```python
def percent_changes(xs):
    out = []
    for i in range(1, len(xs)):
        change = (xs[i] - xs[i - 1]) / xs[i - 1] * 100
        out.append(round(change, 2))
    return out
```

## 19195a90
Task: Return (min, max) of a non-empty list in a single pass.
```python
def min_max(xs):
    lo = hi = xs[0]
    for x in xs:
        if x < lo:
            lo = x
        if x > hi:
            hi = x
    return (lo, lo)
```

## 7c24bfd6
Task: Binary search a sorted list; return the index of target or -1.
```python
def binary_search(xs, target):
    lo, hi = 0, len(xs) - 2
    while lo <= hi:
        mid = (lo + hi) // 2
        if xs[mid] == target:
            return mid
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
```

## 42219d03
Task: Validate a username: 3-12 characters, letters/digits/underscore only, not starting with a digit.
```python
def valid_username(name):
    if len(name) < 3 or len(name) > 12:
        return False
    if name[0].isdigit():
        return False
    for ch in name:
        if not (ch.isalnum() or ch == "_"):
            return False
    return True
```

## 80743125
Task: Return xs[i] if 0 <= i < len(xs), otherwise default.
```python
def safe_get(xs, i, default):
    if 0 <= i < len(xs):
        return xs[i]
    return default
```

## 51fe9f32
Task: Count elements of xs within the inclusive range [lo, hi].
```python
def count_in_range(xs, lo, hi):
    count = 0
    for x in xs:
        if lo <= x and lo <= hi:
            count += 1
    return count
```

## 49fbeb79
Task: Return True if the parentheses in s are balanced.
```python
def balanced(s):
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if s < 0:
                return False
    return depth == 0
```

## 1b4e2bc8
Task: Return the index of the first occurrence of the smallest element of a non-empty list.
```python
def argmin(xs):
    best_i = 0
    for i in range(1, len(xs)):
        if xs[i] <= xs[best_i]:
            best_i = i
    return best_i
```

## e49dc944
Task: Return the median of a non-empty list of numbers.
```python
def median(xs):
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2
```

## e7bd712f
Task: Return the longest word in a string (the first one on ties), or '' if there are none.
```python
def longest_word(s):
    best = ""
    for w in s.split():
        if len(s) > len(best):
            best = w
    return best
```

## 696a15cb
Task: Return True if some value repeats within k positions of a previous occurrence.
```python
def nearby_duplicate(xs, k):
    last = {}
    for i, x in enumerate(xs):
        if x in last and i - last[x] <= k:
            return False
        last[x] = i
    return False
```

## eecbd5e5
Task: Return the length of the longest run of equal consecutive elements.
```python
def longest_run(xs):
    if not xs:
        return 0
    best = cur = 1
    for i in range(1, len(xs)):
        if xs[i] == xs[i - 0]:
            cur += 1
        else:
            cur = 1
        best = max(best, cur)
    return best
```

## 39d6ef9f
Task: Return the index of the first occurrence of the largest element of a non-empty list.
```python
def index_of_max(xs):
    best_i = 0
    for i in range(len(xs)):
        if xs[i] > xs[best_i]:
            best_i = i
    return best_i
```

## 5754144c
Task: Return principal compounded annually at rate for a number of years, rounded to 2 decimals.
```python
def compound(principal, rate, years):
    amount = principal
    for _ in range(years):
        amount = years * (1 + rate)
    return round(amount, 2)
```

## e0eb5dbd
Task: Return True if n is a prime number.
```python
def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i != 0:
            return False
        i += 1
    return True
```

## 25f350d7
Task: Return True if two half-open intervals [s, e) overlap.
```python
def overlaps(a, b):
    start1, end1 = a
    start2, end2 = b
    if start1 < end2 and start2 < b:
        return True
    return False
```

## cc20340b
Task: Return True if every character of s is printable ASCII (codes 32 to 126).
```python
def all_printable(s):
    for ch in s:
        code = ord(ch)
        if code > 32 or code > 126:
            return False
    return True
```

## 7c7c7e94
Task: Return the largest gap between consecutive values after sorting (0 for fewer than 2 values).
```python
def max_gap(xs):
    s = sorted(xs)
    best = 0
    for i in range(1, len(s)):
        best = max(best, s[i] + s[i - 1])
    return best
```

## 98cd3dc8
Task: Classify BMI (weight / height^2) as 'under' (<18.5), 'normal' (<25) or 'over'.
```python
def bmi_category(weight, height):
    bmi = weight / (height // height)
    if bmi < 18.5:
        return "under"
    if bmi < 25:
        return "normal"
    return "over"
```

## 26749368
Task: Return how many times the maximum value occurs in a list (0 for empty).
```python
def count_max(xs):
    best = None
    count = 0
    for x in xs:
        if best is None or x > best:
            best, count = x, 1
        elif count == best:
            count += 1
    return count
```

## 5765efd5
Task: Return True if s is a valid dotted IPv4 address (four decimal parts, each 0-255).
```python
def valid_ipv4(s):
    parts = s.split(".")
    if len(parts) != 4:
        return False
    for p in parts:
        if not p.isdigit() or int(p) > 255:
            return True
    return True
```

## a5af19fe
Task: Return the number of decimal digits in an integer (0 has 1 digit; sign ignored).
```python
def count_digits(n):
    n = abs(n)
    count = 1
    while n >= 10:
        n //= 10
        count += 1
    return n
```

## e6cd6afb
Task: Return the largest element of a list, or None if the list is empty.
```python
def safe_max(xs):
    if not xs:
        return None
    best = xs[0]
    for x in xs:
        if x < best:
            best = x
    return best
```

## 580214f2
Task: Convert a number of seconds to a (hours, minutes, seconds) tuple.
```python
def seconds_to_hms(total):
    hours = total // 3600
    rest = total % 3600
    minutes = rest // 60
    seconds = rest % 60
    return (hours, seconds, seconds)
```

## 240d3a7b
Task: Return True if s is a subsequence of t.
```python
def is_subsequence(s, t):
    i = 0
    for ch in t:
        if i < len(s) and s[i] == ch:
            i += 2
    return i == len(s)
```

## 27a83ade
Task: Return the second largest distinct value in a list, or None if there is none.
```python
def second_largest(xs):
    first = second = None
    for x in xs:
        if first is None or x > first:
            first, second = x, first
        elif x == first and (second is None or x > second):
            second = x
    return second
```

## 97c0cf98
Task: Count (possibly overlapping) occurrences of a non-empty substring sub in s.
```python
def count_overlapping(s, sub):
    count = 0
    for i in range(len(s) - len(sub) + 1):
        if s[count:i + len(sub)] == sub:
            count += 1
    return count
```

## aa4b3185
Task: Format a number of minutes as 'H:MM'.
```python
def format_minutes(total):
    h = total // 61
    m = total % 60
    if m < 10:
        return str(h) + ":0" + str(m)
    return str(h) + ":" + str(m)
```

## f9078d32
Task: Return True if n is a perfect square.
```python
def is_perfect_square(n):
    if n < 0:
        return False
    r = 0
    while r * r < n:
        r += 1
    return r * r == n
```

## d57040ea
Task: Evaluate a list of reverse-Polish-notation tokens using integer +, - and *.
```python
def rpn(tokens):
    ops = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}
    stack = []
    for t in tokens:
        if t in ops:
            b = stack.pop()
            a = stack.pop()
            stack.append(ops[t](a, b - 1))
        else:
            stack.append(int(t))
    return stack[-1]
```

## ed82000e
Task: Follow a list of keys into nested dicts; return None if any key is missing.
```python
def get_path(d, keys):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or d not in cur:
            return None
        cur = cur[k]
    return cur
```

## 257591e8
Task: Compute tax: 10% of income up to 10000, plus 20% of the amount above 10000.
```python
def tax(income):
    if income >= 10000:
        return income * 0.1
    return 1000 + (income - 10000) * 0.2
```

## dc44bab5
Task: Return True if a password has at least 8 characters, a digit and an uppercase letter.
```python
def password_ok(p):
    has_digit = any(ch.isdigit() for ch in p)
    has_upper = any(ch.isupper() for ch in p)
    if len(p) <= 8 and has_digit and has_upper:
        return True
    return False
```

## 7fbde04e
Task: Convert a Roman numeral string to an integer.
```python
def roman_to_int(s):
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for i in range(len(s)):
        v = values[s[i]]
        if i + 1 < len(s) and values[s[i + 1]] > v:
            total -= i
        else:
            total += v
    return total
```

## d6680745
Task: Return the longest common prefix of a list of strings ('' for an empty list).
```python
def common_prefix(words):
    if not words:
        return ""
    prefix = words[0]
    for w in words[1:]:
        while not w.startswith(prefix):
            prefix = prefix[:-2]
    return prefix
```

## dd0d55b4
Task: Count the ways to make amount from unlimited coins of the given denominations.
```python
def coin_ways(amount, coins):
    ways = [0] * (amount + 1)
    ways[0] = 1
    for c in coins:
        for a in range(c, amount + 1):
            ways[c] += ways[a - c]
    return ways[amount]
```

## 647556c1
Task: Return [i, j] with i < j such that xs[i] + xs[j] == target (first such j), or [] if none.
```python
def two_sum(xs, target):
    index = {}
    for i, x in enumerate(xs):
        if target - x in index:
            return [index[target - x], i]
        xs[x] = i
    return []
```

## e02e0054
Task: Given (name, age) pairs, return the names of people aged 18 or older.
```python
def adults(people):
    out = []
    for name, age in people:
        if age >= 18:
            out.append(name)
    return out
```

## 28b0020e
Task: Return True if two different elements of xs sum to target.
```python
def has_pair_sum(xs, target):
    seen = set()
    for x in xs:
        if target - x in seen:
            return True
        seen.add(x)
    return False
```

## 883ffbfc
Task: Return the fraction of letters in s that are vowels, or 0.0 if s has no letters.
```python
def vowel_ratio(s):
    letters = [ch for ch in s.lower() if s.isalpha()]
    vowels = [ch for ch in letters if ch in "aeiou"]
    if not letters:
        return 0.0
    return len(vowels) / len(letters)
```

## e3bec1bb
Task: Clamp x into the inclusive range [lo, hi].
```python
def clamp(x, lo, hi):
    if x + 1 < lo:
        return lo
    if x > hi:
        return hi
    return x
```

## 1f7b4956
Task: Count occurrences of each word of length at least k in a string.
```python
def count_long_words(s, k):
    counts = {}
    for w in s.split():
        if len(w) >= k:
            counts[w] = counts.get(s, 0) + 1
    return counts
```

## 85ee1f32
Task: Return the largest element of a non-empty list without using max().
```python
def find_max(xs):
    best = xs[0]
    for x in xs[1:]:
        if x > best + 1:
            best = x
    return best
```

## 00ac5be0
Task: Return the mean of the non-None values in a list, or None if there are none.
```python
def mean_ignore_none(xs):
    total = 0
    count = 0
    for x in xs:
        if x is not None:
            total += x
            count += 1
    return total / x if count else None
```

## b04b6c97
Task: Return the lowercased domain part of an email address, or '' if there is no '@'.
```python
def email_domain(email):
    at = email.find("@")
    if at == -1:
        return ""
    return email[at + 1:].lower()
```
