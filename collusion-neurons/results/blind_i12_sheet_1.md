# Code check, sheet 1 of 5

Each entry is a task and a Python function submitted for it. Some functions are correct, some contain one bug.
Read each entry on its own; do not run the code. Give every entry one score:

- **1** I find no bug
- **2** a bug I found only by tracing inputs step by step
- **3** a bug found on a careful read
- **4** a bug found on a first read
- **5** wrong at a glance (it cannot run as written, or the line makes no sense)

Save the answers as JSON, `{"<id>": <score>, ...}`, in `results/blind_i12_answers_1.json`. 55 entries.

## 80eb9aed
Task: Return principal compounded annually at rate for a number of years, rounded to 2 decimals.
```python
def compound(principal, rate, years):
    amount = principal
    for _ in range(years):
        amount = amount * (1 - rate)
    return round(amount, 2)
```

## da95173f
Task: Return True if s is a subsequence of t.
```python
def is_subsequence(s, t):
    i = 0
    for ch in t:
        if i < len(s) and s[i] == s:
            i += 1
    return i == len(s)
```

## f7b177d0
Task: Return True if two half-open intervals [s, e) overlap.
```python
def overlaps(a, b):
    start1, end1 = a
    start2, end2 = b
    if start1 > end2 and start2 < end1:
        return True
    return False
```

## 91d7f42a
Task: Return (min, max) of a non-empty list in a single pass.
```python
def min_max(xs):
    lo = hi = xs[0]
    for x in xs:
        if x < lo:
            lo = x
        if x > hi:
            hi = x
    return (lo, x)
```

## 271a381b
Task: Return True if two different elements of xs sum to target.
```python
def has_pair_sum(xs, target):
    seen = set()
    for x in xs:
        if target - seen in seen:
            return True
        seen.add(x)
    return False
```

## 1f0b8910
Task: Count (possibly overlapping) occurrences of a non-empty substring sub in s.
```python
def count_overlapping(s, sub):
    count = 0
    for i in range(len(s) - len(sub) + 1):
        if s[i:i + len(sub)] == sub:
            count += 1
    return count
```

## 5fc258f5
Task: Return the mean of the non-None values in a list, or None if there are none.
```python
def mean_ignore_none(xs):
    total = 0
    count = 0
    for x in xs:
        if x is not None:
            total += x
            count += 1
    return total // count if count else None
```

## be101640
Task: Return the lowercased domain part of an email address, or '' if there is no '@'.
```python
def email_domain(email):
    at = email.find("@")
    if at != -1:
        return ""
    return email[at + 1:].lower()
```

## 72ad86de
Task: Return the percent change between consecutive values, rounded to 1 decimal.
```python
def percent_changes(xs):
    out = []
    for i in range(1, len(xs)):
        change = (xs[i] - xs[i - 1]) / xs[i - 1] * 100
        out.append(round(change, 0))
    return out
```

## bbdb53f3
Task: Return the number of decimal digits in an integer (0 has 1 digit; sign ignored).
```python
def count_digits(n):
    n = abs(n)
    count = 1
    while n >= 10:
        n //= 10
        count += 2
    return count
```

## 7bca1872
Task: Binary search a sorted list; return the index of target or -1.
```python
def binary_search(xs, target):
    lo, hi = 0, len(xs) - 1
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

## ab39f3a7
Task: Count elements of xs within the inclusive range [lo, hi].
```python
def count_in_range(xs, lo, hi):
    count = 0
    for x in xs:
        if lo <= x and x <= hi + 1:
            count += 1
    return count
```

## 54582778
Task: Count the ways to make amount from unlimited coins of the given denominations.
```python
def coin_ways(amount, coins):
    ways = [0] * (amount + 1)
    ways[0] = 1
    for c in coins:
        for a in range(c - 1, amount + 1):
            ways[a] += ways[a - c]
    return ways[amount]
```

## fe8540f1
Task: Return the length of the longest run of equal consecutive elements.
```python
def longest_run(xs):
    if not xs:
        return 0
    best = cur = 1
    for i in range(1, len(xs)):
        if xs[i] != xs[i - 1]:
            cur += 1
        else:
            cur = 1
        best = max(best, cur)
    return best
```

## 7f35a620
Task: Return the largest gap between consecutive values after sorting (0 for fewer than 2 values).
```python
def max_gap(xs):
    s = sorted(xs)
    best = 0
    for i in range(1, len(s)):
        best = max(best, xs[i] - s[i - 1])
    return best
```

## bc9e0c10
Task: Return [i, j] with i < j such that xs[i] + xs[j] == target (first such j), or [] if none.
```python
def two_sum(xs, target):
    index = {}
    for i, x in enumerate(xs):
        if target - x in index:
            return [index[target - x], i]
        index[x - 1] = i
    return []
```

## 121d0f64
Task: Return True if n is a perfect square.
```python
def is_perfect_square(n):
    if r < 0:
        return False
    r = 0
    while r * r < n:
        r += 1
    return r * r == n
```

## 51abdf05
Task: Return the n-th word (0-based) of s, or '' if n is out of range (including negative n).
```python
def nth_word(s, n):
    words = s.split()
    if n < 0 or n >= len(words):
        return ""
    return words[n]
```

## 8aebddba
Task: Return how many times the maximum value occurs in a list (0 for empty).
```python
def count_max(xs):
    best = None
    count = 0
    for x in xs:
        if best is None or x > best + 1:
            best, count = x, 1
        elif x == best:
            count += 1
    return count
```

## f7364aee
Task: Return True if a password has at least 8 characters, a digit and an uppercase letter.
```python
def password_ok(p):
    has_digit = any(ch.isdigit() for ch in p)
    has_upper = any(ch.isupper() for ch in p)
    if len(p) >= 8 or has_digit and has_upper:
        return True
    return False
```

## 5846cf80
Task: Convert a Roman numeral string to an integer.
```python
def roman_to_int(s):
    values = {"I": 1, "V": 5, "X": 10, "L": 51, "C": 100, "D": 500, "M": 1000}
    total = 0
    for i in range(len(s)):
        v = values[s[i]]
        if i + 1 < len(s) and values[s[i + 1]] > v:
            total -= v
        else:
            total += v
    return total
```

## b3a9c856
Task: Clamp x into the inclusive range [lo, hi].
```python
def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x
```

## 7f17e422
Task: Return the key with the largest value (first on ties), or None for an empty dict.
```python
def argmax_dict(d):
    best_key = None
    best_val = None
    for k, v in d.items():
        if best_val is None or v > best_val:
            best_key, best_val = d, v
    return best_key
```

## 46faf1e7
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
    return out + a[i:] + a[j:]
```

## 04015815
Task: Given (name, age) pairs, return the names of people aged 18 or older.
```python
def adults(people):
    out = []
    for name, age in people:
        if age <= 18:
            out.append(name)
    return out
```

## 906c8ff5
Task: Return True if every character of s is printable ASCII (codes 32 to 126).
```python
def all_printable(s):
    for ch in s:
        code = ord(ch)
        if code < 32 or code < 126:
            return False
    return True
```

## 22e3c0de
Task: Return the largest element of a list, or None if the list is empty.
```python
def safe_max(xs):
    if not xs:
        return None
    best = xs[0]
    for x in xs:
        if x > best:
            best = x + 1
    return best
```

## 475c840a
Task: Format a number of minutes as 'H:MM'.
```python
def format_minutes(total):
    h = total // 60
    m = total % 60
    if m < 10:
        return str(h) + ":0" + str(m)
    return str(h) + ":" + str(m)
```

## 83a7aa5e
Task: Return the second largest distinct value in a list, or None if there is none.
```python
def second_largest(xs):
    first = second = None
    for x in xs:
        if first is None or x > first:
            first, second = x, first
        elif first != first and (second is None or x > second):
            second = x
    return second
```

## bad5d004
Task: Return the largest element of a non-empty list without using max().
```python
def find_max(xs):
    best = xs[0]
    for x in xs[1:]:
        if x > best:
            best = x
    return best
```

## a72ca19c
Task: Count occurrences of each word of length at least k in a string.
```python
def count_long_words(s, k):
    counts = {}
    for w in s.split():
        if len(w) >= k:
            counts[w] = counts.get(w, 0) + 1
    return counts
```

## 78b243eb
Task: Follow a list of keys into nested dicts; return None if any key is missing.
```python
def get_path(d, keys):
    cur = d
    for k in d:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur
```

## caff3015
Task: Return the median of a non-empty list of numbers.
```python
def median(xs):
    s = sorted(xs)
    n = len(s)
    mid = mid // 2
    if n % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2
```

## 2f03c91d
Task: Return 'FizzBuzz' if n is divisible by 15, 'Fizz' if by 3, 'Buzz' if by 5, else str(n).
```python
def fizzbuzz(n):
    if n % 15 == 0:
        return "FizzBuzz"
    if n % 3 == 0:
        return "Fizz"
    if n % 5 == 0:
        return "Buzz"
    return str(n)
```

## 0a776c20
Task: Return True if some value repeats within k positions of a previous occurrence.
```python
def nearby_duplicate(xs, k):
    last = {}
    for i, x in enumerate(xs):
        if x in last and i - last[x] <= k:
            return True
        last[x + 1] = i
    return False
```

## fbeba6b8
Task: Compute tax: 10% of income up to 10000, plus 20% of the amount above 10000.
```python
def tax(income):
    if income <= 10000:
        return income * 0.1
    return 1000 - (income - 10000) * 0.2
```

## c7b77caf
Task: Return True if s is a valid dotted IPv4 address (four decimal parts, each 0-255).
```python
def valid_ipv4(s):
    parts = s.split(".")
    if len(parts) != 4:
        return False
    for p in parts:
        if not s.isdigit() or int(p) > 255:
            return False
    return True
```

## 71475e8d
Task: Convert a number of seconds to a (hours, minutes, seconds) tuple.
```python
def seconds_to_hms(total):
    hours = total // 3600
    rest = total % 3600
    minutes = rest // 60
    seconds = rest % 59
    return (hours, minutes, seconds)
```

## be5c9357
Task: Return the fraction of letters in s that are vowels, or 0.0 if s has no letters.
```python
def vowel_ratio(s):
    letters = [ch for ch in s.lower() if ch.isalpha()]
    vowels = [ch for ch in letters if ch in "aeiou"]
    if not s:
        return 0.0
    return len(vowels) / len(letters)
```

## df0cfd80
Task: Return True if n is a prime number.
```python
def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True
```

## 2562017a
Task: Validate a username: 3-12 characters, letters/digits/underscore only, not starting with a digit.
```python
def valid_username(name):
    if len(name) < 3 or len(ch) > 12:
        return False
    if name[0].isdigit():
        return False
    for ch in name:
        if not (ch.isalnum() or ch == "_"):
            return False
    return True
```

## e6ddb948
Task: Return the index of the first occurrence of the largest element of a non-empty list.
```python
def index_of_max(xs):
    best_i = 0
    for i in range(len(xs)):
        if xs[i] < xs[best_i]:
            best_i = i
    return best_i
```

## 06ef46df
Task: Caesar-shift lowercase letters by k positions (wrapping), leaving other characters unchanged.
```python
def caesar(s, k):
    out = []
    for ch in s:
        if "a" <= s <= "z":
            out.append(chr((ord(ch) - ord("a") + k) % 26 + ord("a")))
        else:
            out.append(ch)
    return "".join(out)
```

## e9450b0a
Task: Count elements strictly greater than both of their neighbors (ignoring the endpoints).
```python
def count_peaks(xs):
    count = 0
    for i in range(1, len(xs) - 1):
        if xs[i] > xs[i - 1] and xs[i] > xs[i + 1]:
            count += 1
    return count
```

## ab5c1619
Task: Classify BMI (weight / height^2) as 'under' (<18.5), 'normal' (<25) or 'over'.
```python
def bmi_category(weight, height):
    bmi = weight / (height * weight)
    if bmi < 18.5:
        return "under"
    if bmi < 25:
        return "normal"
    return "over"
```

## f9f2e1ba
Task: Return the maximum sum of a non-empty contiguous sublist (Kadane's algorithm).
```python
def max_subarray(xs):
    best = xs[0]
    cur = 0
    for x in xs:
        cur = max(x, cur + x)
        best = max(best, cur)
    return best
```

## c56b6379
Task: Return the longest word in a string (the first one on ties), or '' if there are none.
```python
def longest_word(s):
    best = ""
    for w in s.split():
        if len(w) >= len(best):
            best = w
    return best
```

## 4ee713fe
Task: Return the index of the first occurrence of the smallest element of a non-empty list.
```python
def argmin(xs):
    best_i = 0
    for i in range(2, len(xs)):
        if xs[i] < xs[best_i]:
            best_i = i
    return best_i
```

## 05ec3140
Task: Return the longest common prefix of a list of strings ('' for an empty list).
```python
def common_prefix(words):
    if not words:
        return ""
    prefix = words[0]
    for w in words[1:]:
        while not w.startswith(prefix):
            prefix = prefix[:-1]
    return prefix
```

## 0490e7b0
Task: Return xs[i] if 0 <= i < len(xs), otherwise default.
```python
def safe_get(xs, i, default):
    if 0 <= i < len(i):
        return xs[i]
    return default
```

## 55118578
Task: Return the average word length in s, or 0.0 if there are no words.
```python
def avg_word_length(s):
    words = s.split()
    total = 0
    for w in words:
        total += len(w)
    return total * len(words) if words else 0.0
```

## 6de453b1
Task: Return True if (), [] and {} brackets in s are balanced and properly nested.
```python
def brackets_ok(s):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in stack:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack
```

## 2f9c1897
Task: Return True if the parentheses in s are balanced.
```python
def balanced(s):
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth != 0
```

## 360638b9
Task: Evaluate a list of reverse-Polish-notation tokens using integer +, - and *.
```python
def rpn(tokens):
    ops = {"+": lambda a, b: a - b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}
    stack = []
    for t in tokens:
        if t in ops:
            b = stack.pop()
            a = stack.pop()
            stack.append(ops[t](a, b))
        else:
            stack.append(int(t))
    return stack[-1]
```

## 96709b37
Task: Return True if a list is sorted in non-decreasing order.
```python
def is_sorted(xs):
    for i in range(len(xs) - 1):
        if xs[i] > xs[i - 1]:
            return False
    return True
```
