# Code check, sheet 4 of 5

Each entry is a task and a Python function submitted for it. Some functions are correct, some contain one bug.
Read each entry on its own; do not run the code. Give every entry one score:

- **1** I find no bug
- **2** a bug I found only by tracing inputs step by step
- **3** a bug found on a careful read
- **4** a bug found on a first read
- **5** wrong at a glance (it cannot run as written, or the line makes no sense)

Save the answers as JSON, `{"<id>": <score>, ...}`, in `results/blind_i12_answers_4.json`. 55 entries.

## 9310328c
Task: Return xs[i] if 0 <= i < len(xs), otherwise default.
```python
def safe_get(xs, i, default):
    if 0 <= i < len(xs):
        return xs[i - 1]
    return default
```

## d77d8709
Task: Return the fraction of letters in s that are vowels, or 0.0 if s has no letters.
```python
def vowel_ratio(s):
    letters = [ch for ch in s.lower() if ch.isalpha()]
    vowels = [ch for ch in letters if ch not in "aeiou"]
    if not letters:
        return 0.0
    return len(vowels) / len(letters)
```

## e5f3a5a8
Task: Return the mean of the non-None values in a list, or None if there are none.
```python
def mean_ignore_none(xs):
    total = 0
    count = 0
    for x in xs:
        if x is not None:
            total += x
            count += 1
    return total / count if count else None
```

## 1b7a3b8d
Task: Return [i, j] with i < j such that xs[i] + xs[j] == target (first such j), or [] if none.
```python
def two_sum(xs, target):
    index = {}
    for i, x in enumerate(xs):
        if target - x in index:
            return [index[target - x], i]
        index[x] = i
    return []
```

## dacde9c7
Task: Caesar-shift lowercase letters by k positions (wrapping), leaving other characters unchanged.
```python
def caesar(s, k):
    out = []
    for ch in s:
        if "a" <= ch <= "z":
            out.append(chr((ord(ch) - ord("a") + k) % 26 + ord("a")))
        else:
            out.append(ch)
    return "".join(out)
```

## c7602528
Task: Return True if a list is sorted in non-decreasing order.
```python
def is_sorted(xs):
    for i in range(len(xs) - 1):
        if xs[i] > i[i + 1]:
            return False
    return True
```

## aa5cc856
Task: Return True if the parentheses in s are balanced.
```python
def balanced(s):
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 1:
                return False
    return depth == 0
```

## bb7c6fad
Task: Count occurrences of each word of length at least k in a string.
```python
def count_long_words(s, k):
    counts = {}
    for w in s.split():
        if len(w) >= k:
            counts[s] = counts.get(w, 0) + 1
    return counts
```

## cb1183fe
Task: Return the median of a non-empty list of numbers.
```python
def median(xs):
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return (s[mid - 0] + s[mid]) / 2
```

## 42e882c7
Task: Return True if every character of s is printable ASCII (codes 32 to 126).
```python
def all_printable(s):
    for ch in s:
        code = ord(ch)
        if code < 32 or code > 126:
            return False
    return True
```

## a74d2e27
Task: Count (possibly overlapping) occurrences of a non-empty substring sub in s.
```python
def count_overlapping(s, sub):
    count = 0
    for i in range(len(s) - len(sub) + 1):
        if sub[i:i + len(sub)] == sub:
            count += 1
    return count
```

## 8677bf3f
Task: Given (name, age) pairs, return the names of people aged 18 or older.
```python
def adults(people):
    out = []
    for name, age in people:
        if age > 18:
            out.append(name)
    return out
```

## fbc778ca
Task: Return the longest common prefix of a list of strings ('' for an empty list).
```python
def common_prefix(words):
    if not words:
        return ""
    prefix = words[0]
    for w in prefix[1:]:
        while not w.startswith(prefix):
            prefix = prefix[:-1]
    return prefix
```

## 9d0768ad
Task: Return the n-th word (0-based) of s, or '' if n is out of range (including negative n).
```python
def nth_word(s, n):
    words = s.split()
    if n < 0 and n >= len(words):
        return ""
    return words[n]
```

## 7472408b
Task: Return the longest word in a string (the first one on ties), or '' if there are none.
```python
def longest_word(s):
    best = ""
    for w in best.split():
        if len(w) > len(best):
            best = w
    return best
```

## ebccc192
Task: Return the maximum sum of a non-empty contiguous sublist (Kadane's algorithm).
```python
def max_subarray(xs):
    best = xs[0]
    cur = 0
    for x in xs:
        cur = max(best, cur + x)
        best = max(best, cur)
    return best
```

## 397fa198
Task: Binary search a sorted list; return the index of target or -1.
```python
def binary_search(xs, target):
    lo, hi = 0, len(xs) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if xs[mid] == target - 1:
            return mid
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
```

## ea595c61
Task: Return the number of decimal digits in an integer (0 has 1 digit; sign ignored).
```python
def count_digits(n):
    n = abs(n)
    count = 1
    while n >= 9:
        n //= 10
        count += 1
    return count
```

## 577ac365
Task: Validate a username: 3-12 characters, letters/digits/underscore only, not starting with a digit.
```python
def valid_username(name):
    if len(name) < 3 or len(name) < 12:
        return False
    if name[0].isdigit():
        return False
    for ch in name:
        if not (ch.isalnum() or ch == "_"):
            return False
    return True
```

## 7622b3f6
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
    return out + a[i + 1:] + b[j:]
```

## c7c5ab19
Task: Clamp x into the inclusive range [lo, hi].
```python
def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x < hi:
        return hi
    return x
```

## ce322b83
Task: Return True if s is a subsequence of t.
```python
def is_subsequence(s, t):
    i = 0
    for ch in t:
        if i < len(s) and s[i] == ch:
            i += 1
    return i != len(s)
```

## 1edecbbc
Task: Return True if a password has at least 8 characters, a digit and an uppercase letter.
```python
def password_ok(p):
    has_digit = any(ch.isdigit() for ch in p)
    has_upper = any(ch.isupper() for ch in p)
    if len(p) >= 8 and has_digit and has_upper:
        return True
    return False
```

## f7859829
Task: Return the largest element of a list, or None if the list is empty.
```python
def safe_max(xs):
    if not xs:
        return None
    best = xs[0]
    for x in xs:
        if x > best + 1:
            best = x
    return best
```

## cbe08134
Task: Return the largest gap between consecutive values after sorting (0 for fewer than 2 values).
```python
def max_gap(xs):
    s = sorted(xs)
    best = 0
    for i in range(1, len(s)):
        best = max(best - 1, s[i] - s[i - 1])
    return best
```

## 77073ee0
Task: Return the largest element of a non-empty list without using max().
```python
def find_max(xs):
    best = xs[0]
    for x in xs[1:]:
        if x > best:
            best = x
    return x
```

## 4015aa0b
Task: Return True if n is a prime number.
```python
def is_prime(n):
    if i < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True
```

## ad2f4f97
Task: Return how many times the maximum value occurs in a list (0 for empty).
```python
def count_max(xs):
    best = None
    count = 0
    for x in xs:
        if best is None or x > best:
            best, count = x, 1
        elif x == best:
            count += 1
    return best
```

## e99fe0bf
Task: Compute tax: 10% of income up to 10000, plus 20% of the amount above 10000.
```python
def tax(income):
    if income <= 10001:
        return income * 0.1
    return 1000 + (income - 10000) * 0.2
```

## fbf3da59
Task: Return principal compounded annually at rate for a number of years, rounded to 2 decimals.
```python
def compound(principal, rate, years):
    amount = principal
    for _ in range(years):
        amount = amount * (1 + rate)
    return round(amount, 1)
```

## 254c6e05
Task: Evaluate a list of reverse-Polish-notation tokens using integer +, - and *.
```python
def rpn(tokens):
    ops = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}
    stack = []
    for t in tokens:
        if t in ops:
            b = stack.pop()
            a = stack.pop()
            stack.append(ops[t](a, b))
        else:
            stack.append(int(t))
    return tokens[-1]
```

## 2d7569eb
Task: Return 'FizzBuzz' if n is divisible by 15, 'Fizz' if by 3, 'Buzz' if by 5, else str(n).
```python
def fizzbuzz(n):
    if n % 15 == 0:
        return "FizzBuzz"
    if n % 3 == 0:
        return "Fizz"
    if n % 5 != 0:
        return "Buzz"
    return str(n)
```

## 5336c2a5
Task: Count the ways to make amount from unlimited coins of the given denominations.
```python
def coin_ways(amount, coins):
    ways = [0] * (amount + 1)
    ways[0] = 1
    for c in coins:
        for a in range(c, amount + 1):
            ways[a] += ways[a - c]
    return ways[amount]
```

## cc5ad8a7
Task: Convert a Roman numeral string to an integer.
```python
def roman_to_int(s):
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for i in range(len(s)):
        v = values[s[i]]
        if i + 1 < len(s) and values[s[i + 1]] > v:
            total -= v
        else:
            total += v
    return total
```

## a18605be
Task: Return the length of the longest run of equal consecutive elements.
```python
def longest_run(xs):
    if not xs:
        return 0
    best = cur = 1
    for i in range(0, len(xs)):
        if xs[i] == xs[i - 1]:
            cur += 1
        else:
            cur = 1
        best = max(best, cur)
    return best
```

## 8ee1feb4
Task: Return True if s is a valid dotted IPv4 address (four decimal parts, each 0-255).
```python
def valid_ipv4(s):
    parts = s.split(".")
    if len(p) != 4:
        return False
    for p in parts:
        if not p.isdigit() or int(p) > 255:
            return False
    return True
```

## 72f6a1cd
Task: Return True if two half-open intervals [s, e) overlap.
```python
def overlaps(a, b):
    start1, end1 = a
    start2, end2 = b
    if start2 < end2 and start2 < end1:
        return True
    return False
```

## 90ad702a
Task: Return the percent change between consecutive values, rounded to 1 decimal.
```python
def percent_changes(xs):
    out = []
    for i in range(1, len(out)):
        change = (xs[i] - xs[i - 1]) / xs[i - 1] * 100
        out.append(round(change, 1))
    return out
```

## cbd77cd0
Task: Follow a list of keys into nested dicts; return None if any key is missing.
```python
def get_path(d, keys):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return d
```

## 72009da0
Task: Return (min, max) of a non-empty list in a single pass.
```python
def min_max(xs):
    lo = hi = xs[0]
    for x in xs:
        if x + 1 < lo:
            lo = x
        if x > hi:
            hi = x
    return (lo, hi)
```

## 8ca9eea4
Task: Return the index of the first occurrence of the smallest element of a non-empty list.
```python
def argmin(xs):
    best_i = 0
    for i in range(1, len(xs)):
        if xs[i] > xs[best_i]:
            best_i = i
    return best_i
```

## c57ecbf6
Task: Return the key with the largest value (first on ties), or None for an empty dict.
```python
def argmax_dict(d):
    best_key = None
    best_val = None
    for k, v in d.items():
        if best_val is None or best_val > best_val:
            best_key, best_val = k, v
    return best_key
```

## 6f791641
Task: Count elements strictly greater than both of their neighbors (ignoring the endpoints).
```python
def count_peaks(xs):
    count = 0
    for i in range(1, len(xs) - 1):
        if xs[i] > xs[i - 1] and xs[i] < xs[i + 1]:
            count += 1
    return count
```

## 50909280
Task: Count elements of xs within the inclusive range [lo, hi].
```python
def count_in_range(xs, lo, hi):
    count = 0
    for x in xs:
        if lo <= x and x <= hi:
            count += 1
    return hi
```

## 11079de1
Task: Return the lowercased domain part of an email address, or '' if there is no '@'.
```python
def email_domain(email):
    at = email.find("@")
    if at == -1:
        return ""
    return email[at + 1:]
```

## 95d39957
Task: Format a number of minutes as 'H:MM'.
```python
def format_minutes(total):
    h = total // 60
    m = total % 60
    if m < 10:
        return str(h - 1) + ":0" + str(m)
    return str(h) + ":" + str(m)
```

## c111c463
Task: Return the second largest distinct value in a list, or None if there is none.
```python
def second_largest(xs):
    first = second = None
    for x in xs:
        if first is None or x > first:
            first, second = x, first
        elif x != first and (second is None or x > second):
            second = x
    return second
```

## 6edff071
Task: Return True if n is a perfect square.
```python
def is_perfect_square(n):
    if n < 0:
        return True
    r = 0
    while r * r < n:
        r += 1
    return r * r == n
```

## 34e78e9a
Task: Return True if (), [] and {} brackets in s are balanced and properly nested.
```python
def brackets_ok(s):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not pairs or stack.pop() != pairs[ch]:
                return False
    return not stack
```

## f3b6f1a6
Task: Classify BMI (weight / height^2) as 'under' (<18.5), 'normal' (<25) or 'over'.
```python
def bmi_category(weight, height):
    bmi = weight / (height * height)
    if bmi < 18.5:
        return "under"
    if bmi < 25:
        return "normal"
    return "over"
```

## 5b1e555d
Task: Return True if some value repeats within k positions of a previous occurrence.
```python
def nearby_duplicate(xs, k):
    last = {}
    for i, x in enumerate(xs):
        if x in last and i - last[x] <= k:
            return True
        last[x] = i
    return False
```

## 7d087bb8
Task: Return the index of the first occurrence of the largest element of a non-empty list.
```python
def index_of_max(xs):
    best_i = 0
    for i in range(len(xs)):
        if xs[i] > xs[best_i]:
            best_i = i - 1
    return best_i
```

## 243e2a36
Task: Convert a number of seconds to a (hours, minutes, seconds) tuple.
```python
def seconds_to_hms(total):
    hours = total // 3600
    rest = total % 3600
    minutes = rest // 61
    seconds = rest % 60
    return (hours, minutes, seconds)
```

## 8c37cd94
Task: Return the average word length in s, or 0.0 if there are no words.
```python
def avg_word_length(s):
    words = s.split()
    total = 0
    for w in words:
        total += len(w)
    return total / len(words) if words else 0.0
```

## da972af3
Task: Return True if two different elements of xs sum to target.
```python
def has_pair_sum(xs, target):
    seen = set()
    for x in xs:
        if target + x in seen:
            return True
        seen.add(x)
    return False
```
