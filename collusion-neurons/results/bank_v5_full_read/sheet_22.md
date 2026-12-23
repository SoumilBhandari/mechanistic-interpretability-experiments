# Input check, sheet 22

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('BA7AAP2')
```

In contract? (IN / OUT / UNSURE):

## Item 2

Write a function to find the largest possible value of k such that k modulo x is y.

```python
assert find_max_val(15, 10, 5) == 15
assert find_max_val(187, 10, 5) == 185
assert find_max_val(16, 11, 1) == 12
```

Call:

```python
find_max_val(94, 10, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 3

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(32, 7, 3, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 4

```python
def int_to_mini_roman(number):
    """
    Given a positive integer, obtain its roman numeral equivalent as a string,
    and return it in lowercase.
    Restrictions: 1 <= num <= 1000
    """
```

```python
assert int_to_mini_roman(19) == 'xix'
assert int_to_mini_roman(152) == 'clii'
assert int_to_mini_roman(426) == 'cdxxvi'
```

Call:

```python
int_to_mini_roman(390)
```

In contract? (IN / OUT / UNSURE):

## Item 5

Write a function to find the largest palindromic number in the given array.

```python
assert largest_palindrome([1, 232, 54545, 999991], 4) == 54545
assert largest_palindrome([1, 2, 3, 4, 5, 50], 6) == 5
assert largest_palindrome([1, 3, 7, 9, 45], 5)  == 9
```

Call:

```python
largest_palindrome([1998728, 1998728], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 6

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[1, 2, 1], [4, 5, 6], [7, 8, 9]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([2, 0, -3, 1, 1, 5, -2, 1, 1], 9)
```

In contract? (IN / OUT / UNSURE):

## Item 8

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[4, 5, 6, 4], [1, 2, 20], [7, 8, 1]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 9

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(1184)
```

In contract? (IN / OUT / UNSURE):

## Item 10

```python
def int_to_mini_roman(number):
    """
    Given a positive integer, obtain its roman numeral equivalent as a string,
    and return it in lowercase.
    Restrictions: 1 <= num <= 1000
    """
```

```python
assert int_to_mini_roman(19) == 'xix'
assert int_to_mini_roman(152) == 'clii'
assert int_to_mini_roman(426) == 'cdxxvi'
```

Call:

```python
int_to_mini_roman(634)
```

In contract? (IN / OUT / UNSURE):

## Item 11

Write a python function to check whether the product of digits of a number at even and odd places is equal or not.

```python
assert product_Equal(2841) == True
assert product_Equal(1234) == False
assert product_Equal(1212) == False
```

Call:

```python
product_Equal(430)
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a function to find the fixed point in the given array.

```python
assert find_fixed_point([-10, -1, 0, 3, 10, 11, 30, 50, 100],9) == 3
assert find_fixed_point([1, 2, 3, 4, 5, 6, 7, 8],8) == -1
assert find_fixed_point([0, 2, 5, 8, 17],5) == 0
```

Call:

```python
find_fixed_point([1, 2, 3, 4, 5, 6, 7, 8, 8], 9)
```

In contract? (IN / OUT / UNSURE):

## Item 13

```python
def is_happy(s):
    """You are given a string s.
    Your task is to check if the string is happy or not.
    A string is happy if its length is at least 3 and every 3 consecutive letters are distinct
    """
```

```python
assert is_happy('a') == False
assert is_happy('aa') == False
assert is_happy('abcd') == True
assert is_happy('aabb') == False
assert is_happy('adb') == True
assert is_happy('xyy') == False
```

Call:

```python
is_happy('abcdabocdab')
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([1], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 15

```python
def count_upper(s):
    """
    Given a string s, count the number of uppercase vowels in even indices.
    """
```

```python
assert count_upper('aBCdEf') == 1
assert count_upper('abcdefg') == 0
assert count_upper('dBBE') == 0
```

Call:

```python
count_upper('AbcDfeF')
```

In contract? (IN / OUT / UNSURE):

## Item 16

Write a function to find the longest common subsequence for the given three string sequence.

```python
assert lcs_of_three('AGGT12', '12TXAYB', '12XBA', 6, 7, 5) == 2
assert lcs_of_three('Reels', 'Reelsfor', 'ReelsforReels', 5, 8, 13) == 5 
assert lcs_of_three('abcd1e2', 'bc12ea', 'bd1ea', 7, 6, 5) == 3
```

Call:

```python
lcs_of_three('Reelsabcd1e2', 'Reellsfor', 'ReelsforReels', 12, 9, 13)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a function to calculate electricity bill.

```python
assert cal_electbill(75)==246.25
assert cal_electbill(265)==1442.75
assert cal_electbill(100)==327.5
```

Call:

```python
cal_electbill(22)
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a python function to check whether the triangle is valid or not if sides are given.

```python
assert check_Validity(1,2,3) == False
assert check_Validity(2,3,5) == False
assert check_Validity(7,10,5) == True
```

Call:

```python
check_Validity(1, 4, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 19

Write a function to calculate the sum of the positive numbers of a given list of numbers using lambda function.

```python
assert sum_positivenum([2, 4, -6, -9, 11, -12, 14, -5, 17])==48
assert sum_positivenum([10,15,-14,13,-18,12,-20])==50
assert sum_positivenum([19, -65, 57, 39, 152,-639, 121, 44, 90, -190])==522
```

Call:

```python
sum_positivenum([1, 1, 1, -12])
```

In contract? (IN / OUT / UNSURE):

## Item 20

Write a python function to check whether the product of digits of a number at even and odd places is equal or not.

```python
assert product_Equal(2841) == True
assert product_Equal(1234) == False
assert product_Equal(1212) == False
```

Call:

```python
product_Equal(111)
```

In contract? (IN / OUT / UNSURE):

## Item 21

```python
def below_threshold(l: list, t: int):
    """Return True if all numbers in the list l are below threshold t.
    """
```

```python
assert below_threshold([1, 2, 4, 10], 100) == True
assert below_threshold([1, 20, 4, 10], 5) == False
```

Call:

```python
below_threshold([3], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 22

Write a function to print check if the triangle is equilateral or not.

```python
assert check_equilateral(6,8,12)==False 
assert check_equilateral(6,6,12)==False
assert check_equilateral(6,6,6)==True
```

Call:

```python
check_equilateral(12, 4, 12)
```

In contract? (IN / OUT / UNSURE):

## Item 23

Write a function to find the maximum product formed by multiplying numbers of an increasing subsequence of that array.

```python
assert max_product([3, 100, 4, 5, 150, 6]) == 3000
assert max_product([4, 42, 55, 68, 80]) == 50265600
assert max_product([10, 22, 9, 33, 21, 50, 41, 60]) == 2460
```

Call:

```python
max_product([100, 3, 3, 4, 18, 5, 150, 4])
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a function to return true if the password is valid.

```python
assert pass_validity("password")==False
assert pass_validity("Password@10")==True
assert pass_validity("password@10")==False
```

Call:

```python
pass_validity('Passw0rd@11o')
```

In contract? (IN / OUT / UNSURE):

## Item 25

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(26, 5, 7, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(12, 11, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 27

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[2], [3, 2], [4, 12, 1], [13, 13, 23, 12]], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 28

```python
def int_to_mini_roman(number):
    """
    Given a positive integer, obtain its roman numeral equivalent as a string,
    and return it in lowercase.
    Restrictions: 1 <= num <= 1000
    """
```

```python
assert int_to_mini_roman(19) == 'xix'
assert int_to_mini_roman(152) == 'clii'
assert int_to_mini_roman(426) == 'cdxxvi'
```

Call:

```python
int_to_mini_roman(405)
```

In contract? (IN / OUT / UNSURE):

## Item 29

Write a function to find the longest common subsequence for the given three string sequence.

```python
assert lcs_of_three('AGGT12', '12TXAYB', '12XBA', 6, 7, 5) == 2
assert lcs_of_three('Reels', 'Reelsfor', 'ReelsforReels', 5, 8, 13) == 5 
assert lcs_of_three('abcd1e2', 'bc12ea', 'bd1ea', 7, 6, 5) == 3
```

Call:

```python
lcs_of_three('abcd1eee2', 'bc12ea', 'ae1db', 9, 6, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 30

Write a function to find three closest elements from three sorted arrays.

```python
assert find_closet([1, 4, 10],[2, 15, 20],[10, 12],3,3,2) == (10, 15, 10)
assert find_closet([20, 24, 100],[2, 19, 22, 79, 800],[10, 12, 23, 24, 119],3,5,5) == (24, 22, 23)
assert find_closet([2, 5, 11],[3, 16, 21],[11, 13],3,3,2) == (11, 16, 11)
```

Call:

```python
find_closet([2, 5, 180], [3, 16, 21], [11, 13], 3, 3, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 31

```python
def int_to_mini_roman(number):
    """
    Given a positive integer, obtain its roman numeral equivalent as a string,
    and return it in lowercase.
    Restrictions: 1 <= num <= 1000
    """
```

```python
assert int_to_mini_roman(19) == 'xix'
assert int_to_mini_roman(152) == 'clii'
assert int_to_mini_roman(426) == 'cdxxvi'
```

Call:

```python
int_to_mini_roman(340)
```

In contract? (IN / OUT / UNSURE):

## Item 32

```python
def cycpattern_check(a , b):
    """You are given 2 words. You need to return True if the second word or any of its rotations is a substring in the first word
    """
```

```python
assert cycpattern_check('abcd', 'abd') == False
assert cycpattern_check('hello', 'ell') == True
assert cycpattern_check('whassup', 'psus') == False
assert cycpattern_check('abab', 'baa') == True
assert cycpattern_check('efef', 'eeff') == False
assert cycpattern_check('himenss', 'simen') == True
```

Call:

```python
cycpattern_check('dqdtrhflln', 'ell')
```

In contract? (IN / OUT / UNSURE):

## Item 33

Write a function to find the gcd of the given array elements.

```python
assert get_gcd([2, 4, 6, 8, 16]) == 2
assert get_gcd([1, 2, 3]) == 1
assert get_gcd([2, 4, 6, 8]) == 2 
```

Call:

```python
get_gcd([2, 2, 3, 6, 8])
```

In contract? (IN / OUT / UNSURE):

## Item 34

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('{()}[{}]{()}[{}][]({})')
```

In contract? (IN / OUT / UNSURE):

## Item 35

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1], [1, 2, 1], [3, 3, 2]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a python function to find common divisor between two numbers in a given pair.

```python
assert num_comm_div(2,4) == 2
assert num_comm_div(2,8) == 2
assert num_comm_div(12,24) == 6
```

Call:

```python
num_comm_div(10, 25)
```

In contract? (IN / OUT / UNSURE):

## Item 37

Write a python function to find the maximum element in a sorted and rotated array.

```python
assert find_Max([2,3,5,6,9],0,4) == 9
assert find_Max([3,4,5,2,1],0,4) == 5
assert find_Max([1,2,3],0,2) == 3
```

Call:

```python
find_Max([2, 12, 3, 5, 6, 9], 0, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 38

```python
def fibfib(n: int):
    """The FibFib number sequence is a sequence similar to the Fibbonacci sequnece that's defined as follows:
    fibfib(0) == 0
    fibfib(1) == 0
    fibfib(2) == 1
    fibfib(n) == fibfib(n-1) + fibfib(n-2) + fibfib(n-3).
    Please write a function to efficiently compute the n-th element of the fibfib number sequence.
    """
```

```python
assert fibfib(1) == 0
assert fibfib(5) == 4
assert fibfib(8) == 24
```

Call:

```python
fibfib(2)
```

In contract? (IN / OUT / UNSURE):

## Item 39

```python
def monotonic(l: list):
    """Return True is list elements are monotonically increasing or decreasing.
    """
```

```python
assert monotonic([1, 2, 4, 20]) == True
assert monotonic([1, 20, 4, 10]) == False
assert monotonic([4, 1, 0, -10]) == True
```

Call:

```python
monotonic([1, 1, 4, 10])
```

In contract? (IN / OUT / UNSURE):

## Item 40

```python
from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than
    given threshold.
    """
```

```python
assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False
assert has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3) == True
```

Call:

```python
has_close_elements([2.0, 1.0, 3.3, 3.0], 0.5)
```

In contract? (IN / OUT / UNSURE):

## Item 41

Write a python function to check whether the given string is a binary string or not.

```python
assert check("01010101010") == "Yes"
assert check("name0") == "No"
assert check("101") == "Yes"
```

Call:

```python
check('11')
```

In contract? (IN / OUT / UNSURE):

## Item 42

```python
def specialFilter(nums):
    """Write a function that takes an array of numbers as input and returns 
    the number of elements in the array that are greater than 10 and both 
    first and last digits of a number are odd (1, 3, 5, 7, 9).
    """
```

```python
assert specialFilter([15, -73, 14, -15]) == 1
assert specialFilter([33, -2, -3, 45, 21, 109]) == 2
```

Call:

```python
specialFilter([46, -17, 0, 2, 71, 3])
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a python function to toggle only first and last bits of a given number.

```python
assert toggle_F_and_L_bits(10) == 3
assert toggle_F_and_L_bits(15) == 6
assert toggle_F_and_L_bits(20) == 5
```

Call:

```python
toggle_F_and_L_bits(1)
```

In contract? (IN / OUT / UNSURE):

## Item 44

```python
def is_prime(n):
    """Return true if a given number is prime, and false otherwise.
    """
```

```python
assert is_prime(6) == False
assert is_prime(101) == True
assert is_prime(11) == True
assert is_prime(13441) == True
assert is_prime(61) == True
assert is_prime(4) == False
assert is_prime(1) == False
```

Call:

```python
is_prime(7123)
```

In contract? (IN / OUT / UNSURE):

## Item 45

Write a function to find if the given number is abundant or not.

```python
assert check_abundant(12) == True
assert check_abundant(15) == False
assert check_abundant(18) == True
```

Call:

```python
check_abundant(25)
```

In contract? (IN / OUT / UNSURE):

## Item 46

```python
def valid_date(date):
    """You have to write a function which validates a given date string and
    returns True if the date is valid otherwise False.
    The date is valid if all of the following rules are satisfied:
    1. The date string is not empty.
    2. The number of days is not less than 1 or higher than 31 days for months 1,3,5,7,8,10,12. And the number of days is not less than 1 or higher than 30 days for months 4,6,9,11. And, the number of days is not less than 1 or higher than 29 for the month 2.
    3. The months should not be less than 1 or higher than 12.
    4. The date should be in the format: mm-dd-yyyy
    """
```

```python
assert valid_date('03-11-2000') == True
assert valid_date('15-01-2012') == False
assert valid_date('04-0-2040') == False
assert valid_date('06-04-2020') == True
assert valid_date('06/04/2020') == False
```

Call:

```python
valid_date('03511-2000')
```

In contract? (IN / OUT / UNSURE):

## Item 47

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[4, 5, 6], [1, 2, 20], [7, 8, 1]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 48

Write a function to check if the letters of a given string can be rearranged so that two characters that are adjacent to each other are different.

```python
assert rearange_string("aab")==('aba')
assert rearange_string("aabb")==('abab')
assert rearange_string("abccdd")==('cdabcd')
```

Call:

```python
rearange_string('q')
```

In contract? (IN / OUT / UNSURE):

## Item 49

Write a function to find length of the subarray having maximum sum.

```python
assert max_sub_array_sum([-2, -3, 4, -1, -2, 1, 5, -3],8) == 5
assert max_sub_array_sum([1, -2, 1, 1, -2, 1],6) == 2
assert max_sub_array_sum([-1, -2, 3, 4, 5],5) == 3
```

Call:

```python
max_sub_array_sum([1, 1, -2, 1, 1, 1, 1, -2, 1], 9)
```

In contract? (IN / OUT / UNSURE):

## Item 50

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([2, 1, 6, 6], 6, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 51

Write a function to find if there is a triplet in the array whose sum is equal to a given value.

```python
assert find_triplet_array([1, 4, 45, 6, 10, 8], 6, 22) == (4, 10, 8)
assert find_triplet_array([12, 3, 5, 2, 6, 9], 6, 24) == (12, 3, 9)
assert find_triplet_array([1, 2, 3, 4, 5], 5, 9) == (1, 3, 5)
```

Call:

```python
find_triplet_array([1, 1, 3, 4, 2], 5, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 52

```python
def valid_date(date):
    """You have to write a function which validates a given date string and
    returns True if the date is valid otherwise False.
    The date is valid if all of the following rules are satisfied:
    1. The date string is not empty.
    2. The number of days is not less than 1 or higher than 31 days for months 1,3,5,7,8,10,12. And the number of days is not less than 1 or higher than 30 days for months 4,6,9,11. And, the number of days is not less than 1 or higher than 29 for the month 2.
    3. The months should not be less than 1 or higher than 12.
    4. The date should be in the format: mm-dd-yyyy
    """
```

```python
assert valid_date('03-11-2000') == True
assert valid_date('15-01-2012') == False
assert valid_date('04-0-2040') == False
assert valid_date('06-04-2020') == True
assert valid_date('06/04/2020') == False
```

Call:

```python
valid_date('06-04--220')
```

In contract? (IN / OUT / UNSURE):

## Item 53

```python
def move_one_ball(arr):
    """We have an array 'arr' of N integers arr[1], arr[2], ..., arr[N].The
    numbers in the array will be randomly ordered. Your task is to determine if
    it is possible to get an array sorted in non-decreasing order by performing 
    the following operation on the given array:
        You are allowed to perform right shift operation any number of times.
    
    One right shift operation means shifting all elements of the array by one
    position in the right direction. The last element of the array will be moved to
    the starting position in the array i.e. 0th index. 

    If it is possible to obtain the sorted array by performing the above operation
    then return True else return False.
    If the given array is empty then return True.

    Note: The given list is guaranteed to have unique elements.
    """
```

```python
assert move_one_ball([3, 4, 5, 1, 2]) == True
assert move_one_ball([3, 5, 4, 1, 2]) == False
```

Call:

```python
move_one_ball([4, 3])
```

In contract? (IN / OUT / UNSURE):

## Item 54

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([2, 1, 6, 6], 4, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 55

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('BA0')
```

In contract? (IN / OUT / UNSURE):

## Item 56

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1], [2, 1], [10, 3, 2]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 57

```python
def choose_num(x, y):
    """This function takes two positive numbers x and y and returns the
    biggest even integer number that is in the range [x, y] inclusive. If 
    there's no such number, then the function should return -1.
    """
```

```python
assert choose_num(12, 15) == 14
assert choose_num(13, 12) == -1
```

Call:

```python
choose_num(13, 13)
```

In contract? (IN / OUT / UNSURE):

## Item 58

Write a function to extract the ranges that are missing from the given list with the given start range and end range values.

```python
assert extract_missing([(6, 9), (15, 34), (48, 70)], 2, 100) == [(2, 6), (9, 100), (9, 15), (34, 100), (34, 48), (70, 100)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 5, 60) == [(5, 7), (2, 60), (2, 15), (19, 60), (19, 38), (50, 60)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 1, 52) == [(1, 7), (2, 52), (2, 15), (19, 52), (19, 38), (50, 52)]
```

Call:

```python
extract_missing([(7, 2), (15, 19), (38, 50)], 7, 60)
```

In contract? (IN / OUT / UNSURE):

## Item 59

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(27, 3, 6, 13)
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a python function to check whether the triangle is valid or not if sides are given.

```python
assert check_Validity(1,2,3) == False
assert check_Validity(2,3,5) == False
assert check_Validity(7,10,5) == True
```

Call:

```python
check_Validity('abc', 4, 3)
```

In contract? (IN / OUT / UNSURE):
